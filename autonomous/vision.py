"""Two-camera, calibration-free perception.

Top camera (F450, oblique): OWLv2 text detection of the cube and the tray. Box centres are mapped to table
x, y with a homography that --setup learns by letting the robot place the cube at known spots, so the
mapping already contains the camera pose, the lens and the detector's own bias. No intrinsics needed.

Wrist camera (Ausha): the black cube is the largest dark blob outside the (learned) jaw mask. Its
centroid and edge angle drive the final alignment (image-based servoing with a Jacobian measured
during --setup).
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from pbvs.perception import OwlDetector, largest_blob


def wrap90(a_deg: float) -> float:
    return (a_deg + 45.0) % 90.0 - 45.0


# ============================================================================ top camera
@dataclass
class TopResult:
    t: float = 0.0
    frame_idx: int = 0
    cube_px: np.ndarray | None = None
    cube_box: np.ndarray | None = None
    cube_score: float = 0.0
    cube_xy: np.ndarray | None = None
    cube_in_tray: bool = False
    tray_px: np.ndarray | None = None
    tray_box: np.ndarray | None = None
    tray_xy: np.ndarray | None = None
    cands: list = field(default_factory=list)
    ms: float = 0.0


class TopVision:
    def __init__(self, cfg, setup: dict | None = None):
        self.cfg = cfg
        self.o, self.p = cfg.objects, cfg.perception
        self.owl = OwlDetector(self.p["owlv2_model"], self.p["device"])
        self.set_setup(setup)
        self.last_px = None

    def set_setup(self, setup):
        self.H = None
        self.region = None
        self.ref_px = self.ref_size = None
        if setup and setup.get("H_top"):
            self.H = np.array(setup["H_top"], float)
            pts = np.array(setup["top_px"], float)
            c = pts.mean(0)
            hull = cv2.convexHull(((pts - c) * 1.6 + c).astype(np.float32))  # spots' hull, grown 60 %
            self.region = hull
            self.ref_px = pts
            self.ref_size = np.array(setup["top_box_size"], float)

    def to_xy(self, px) -> np.ndarray | None:
        if self.H is None or px is None:
            return None
        v = self.H @ np.r_[px, 1.0]
        return v[:2] / v[2]

    def to_px(self, xy) -> np.ndarray | None:
        if self.H is None:
            return None
        v = np.linalg.inv(self.H) @ np.r_[xy[0], xy[1], 1.0]
        return v[:2] / v[2]

    def _expected_size(self, px):
        if self.ref_px is None:
            return None
        d = np.linalg.norm(self.ref_px - px, axis=1) + 1.0
        w = 1 / d ** 2
        return float((self.ref_size * w).sum() / w.sum())

    def _cube_ok(self, box, shape):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if w < 10 or h < 10 or not 0.5 < w / h < 2.0:
            return False
        if x1 < 3 or y1 < 3 or x2 > shape[1] - 3 or y2 > shape[0] - 3:
            return False
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        if self.region is not None and cv2.pointPolygonTest(self.region, tuple(map(float, c)), False) < 0:
            return False
        exp = self._expected_size(c)
        if exp is not None and not 0.6 * exp < max(w, h) < 1.6 * exp:
            return False
        return True

    def detect(self, bgr, want_tray=True) -> TopResult:
        t0 = time.perf_counter()
        r = TopResult()
        cands = self.owl.text(bgr, list(self.o["object_text_queries"]), thr=self.p["object_score_min"])
        cands = [c for c in cands if self._cube_ok(c[0], bgr.shape)]
        r.cands = cands
        if want_tray:
            trays = self.owl.text(bgr, list(self.o["tray_text_queries"]), thr=self.p["tray_score_min"])
            trays = [t for t in trays if (t[0][2] - t[0][0]) > 40 and (t[0][3] - t[0][1]) > 25
                     and (self.region is None or cv2.pointPolygonTest(
                         self.region, (float((t[0][0] + t[0][2]) / 2), float((t[0][1] + t[0][3]) / 2)), False) >= 0)]
            if trays:
                box = max(trays, key=lambda t: t[1])[0]
                r.tray_box = np.array(box)
                r.tray_px = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                r.tray_xy = self.to_xy(r.tray_px)
        # drop candidates sitting inside the tray box (already placed cubes) and the tray itself
        best = None
        for box, score, _ in cands:
            c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            inside = r.tray_box is not None and (r.tray_box[0] < c[0] < r.tray_box[2] and r.tray_box[1] < c[1] < r.tray_box[3])
            if inside:
                continue
            # prefer continuity with the last detection
            bonus = 0.15 if self.last_px is not None and np.linalg.norm(c - self.last_px) < 40 else 0.0
            if best is None or score + bonus > best[1]:
                best = (np.array(box), score + bonus, c, score)
        if best is not None:
            r.cube_box, _, r.cube_px, r.cube_score = best
            r.cube_xy = self.to_xy(r.cube_px)
            self.last_px = r.cube_px
        r.ms = (time.perf_counter() - t0) * 1000
        return r


class TopThread:
    """Runs TopVision on the newest top frame continuously (~3-4 Hz)."""

    def __init__(self, vision: TopVision, cam):
        self.v, self.cam = vision, cam
        self.latest = TopResult()
        self.frame = None
        self.tray_xy_hist: list[np.ndarray] = []
        self.tray_xy = None
        self._stop = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        idx = -1
        while not self._stop:
            f = self.cam.wait_new(idx, 1.0)
            if f is None or f.idx == idx:
                continue
            idx = f.idx
            try:
                r = self.v.detect(f.bgr)
                r.t, r.frame_idx = f.t, f.idx
                if r.tray_xy is not None:
                    self.tray_xy_hist = (self.tray_xy_hist + [r.tray_xy])[-5:]
                    self.tray_xy = np.median(self.tray_xy_hist, axis=0)
                self.latest, self.frame = r, f
            except Exception as e:
                print(f"[top] error: {e}")
                time.sleep(0.2)

    def stop(self):
        self._stop = True
        self.th.join(timeout=2)


# ============================================================================ wrist camera
@dataclass
class WristResult:
    t: float = 0.0
    px: np.ndarray | None = None
    angle: float = 0.0  # deg, modulo 90
    area: float = 0.0
    mask: np.ndarray | None = None


class WristVision:
    def __init__(self, wc, setup: dict | None = None):
        self.thr = wc["dark_threshold"]
        self.min_area = wc["min_area_px"]
        self.dil = wc["jaw_dilate_px"]
        self.jaw = None
        if setup and setup.get("jaw_mask_file"):
            m = cv2.imread(setup["jaw_mask_file"], cv2.IMREAD_GRAYSCALE)
            if m is not None:
                self.jaw = (m > 0).astype(np.uint8)

    def dark(self, bgr):
        v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
        m = (cv2.GaussianBlur(v, (5, 5), 0) < self.thr).astype(np.uint8)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    def learn_jaws(self, frames) -> np.ndarray:
        """Dark pixels present in all frames taken over an empty table = jaws / gripper body."""
        m = np.ones(frames[0].shape[:2], np.uint8)
        for f in frames:
            m &= self.dark(f)
        m = cv2.dilate(m, np.ones((self.dil, self.dil), np.uint8))
        self.jaw = m
        return m

    def detect(self, bgr) -> WristResult:
        r = WristResult(t=time.monotonic())
        m = self.dark(bgr)
        if self.jaw is not None:
            m &= (1 - self.jaw)
        blob = largest_blob(m)
        if blob is None or blob.sum() < self.min_area:
            return r
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] <= 0:
            return r
        (_, _), (w, h), ang = cv2.minAreaRect(c)
        r.px = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        r.angle = wrap90(ang)
        r.area = float(M["m00"])
        r.mask = blob
        return r


class WristThread:
    def __init__(self, vision: WristVision, cam):
        self.v, self.cam = vision, cam
        self.latest = WristResult()
        self.frame = None
        self._stop = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        idx = -1
        while not self._stop:
            f = self.cam.wait_new(idx, 1.0)
            if f is None or f.idx == idx:
                continue
            idx = f.idx
            try:
                self.latest, self.frame = self.v.detect(f.bgr), f
            except Exception as e:
                print(f"[wrist] error: {e}")
                time.sleep(0.1)

    def fresh(self, max_age=0.5) -> WristResult | None:
        r = self.latest
        return r if r.px is not None and time.monotonic() - r.t < max_age else None

    def stop(self):
        self._stop = True
        self.th.join(timeout=2)
