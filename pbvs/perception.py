"""Marker-free perception for the cube and tray with one fixed camera.

Detection : OWLv2 (text + image-guided with assets/cube.jpg) -> box; SAM2 (or GrabCut) -> mask.
            Colour fallback (HSV) when OWLv2 is unavailable or finds nothing.
Tracking  : a hue/saturation histogram learned from the first good mask is back-projected in a
            window around the last position every frame (fast); the detector re-runs on loss and
            every `redetect_s` as a cross-check.
Pose      : mask contour -> rays (K, distortion) -> plane z = table_z + cube_height -> minAreaRect
            (x, y, yaw), then the CAD silhouette (projected convex hull) is fitted to the mask,
            which removes the bias from the cube's visible side faces in an oblique view.
            Optional with --use-depth: ICP (Open3D) of CAD points against the masked depth cloud.
Filter    : Kalman (x, y) + circular EMA (yaw mod symmetry); frozen while the gripper occludes.
Tray      : OWLv2 text box -> mask -> centroid -> plane z = table_z + tray_height/2.
"""
from __future__ import annotations

import math
import struct
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import ARM_JOINTS, CameraModel, now, resolve, wrap


# ============================================================================ CAD
def load_stl(path, units="mm") -> np.ndarray:
    """Vertices (N,3) of a binary or ASCII STL, in metres, centred on the bounding-box centre."""
    data = resolve(path).read_bytes()
    pts = None
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + n * 50 == len(data):
            arr = np.frombuffer(data[84:], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n)
            pts = arr["v"].reshape(-1, 3).astype(float)
    if pts is None:
        txt = data.decode(errors="ignore").split()
        pts = np.array([[float(txt[i + 1]), float(txt[i + 2]), float(txt[i + 3])]
                        for i, w in enumerate(txt) if w == "vertex"])
    pts *= 0.001 if units == "mm" else 1.0
    pts -= (pts.min(0) + pts.max(0)) / 2
    return pts


def hull_vertices(pts: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import ConvexHull
        return pts[ConvexHull(pts).vertices]
    except Exception:
        return np.unique(np.round(pts, 6), axis=0)


def sample_surface(pts: np.ndarray, n=3000) -> np.ndarray:
    """Cheap surface sampling: points on random triangles of the STL soup."""
    tris = pts[: len(pts) // 3 * 3].reshape(-1, 3, 3)
    if len(tris) == 0:
        return pts
    a = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    idx = np.random.choice(len(tris), n, p=a / a.sum())
    r1, r2 = np.random.rand(n, 1), np.random.rand(n, 1)
    s = np.sqrt(r1)
    t = tris[idx]
    return (1 - s) * t[:, 0] + s * (1 - r2) * t[:, 1] + s * r2 * t[:, 2]


# ============================================================================ detectors
class OwlDetector:
    def __init__(self, model_name, device="cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.proc = Owlv2Processor.from_pretrained(model_name, use_fast=True)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name, torch_dtype=self.dtype).to(self.device).eval()
        self._query_cache = None

    def _sizes(self, rgb):
        s = max(rgb.shape[:2])  # OWLv2 pads to a square: boxes are relative to the padded image
        return self.torch.tensor([[s, s]])

    def _to(self, inputs):
        return {k: (v.to(self.device, self.dtype) if v.dtype.is_floating_point else v.to(self.device))
                for k, v in inputs.items()}

    def text(self, bgr, queries, thr=0.1):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            inp = self._to(self.proc(text=[queries], images=rgb, return_tensors="pt"))
            out = self.model(**inp)
            out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
            r = self.proc.post_process_grounded_object_detection(out, threshold=thr, target_sizes=self._sizes(rgb))[0]
        return [(b.cpu().numpy(), float(s), queries[int(l)]) for b, s, l in zip(r["boxes"], r["scores"], r["labels"])]

    def image_guided(self, bgr, query_bgr, thr=0.6):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        q = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)
        with self.torch.no_grad():
            inp = self._to(self.proc(images=rgb, query_images=q, return_tensors="pt"))
            out = self.model.image_guided_detection(**inp)
            out.logits, out.target_pred_boxes = out.logits.float(), out.target_pred_boxes.float()
            r = self.proc.post_process_image_guided_detection(out, threshold=thr, nms_threshold=0.3,
                                                              target_sizes=self._sizes(rgb))[0]
        return [(b.cpu().numpy(), float(s), "image") for b, s in zip(r["boxes"], r["scores"])]


class Sam2Segmenter:
    def __init__(self, model_name, device="cuda"):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.proc = Sam2Processor.from_pretrained(model_name)
        self.model = Sam2Model.from_pretrained(model_name).to(self.device).eval()

    def box_mask(self, bgr, box) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, input_boxes=[[[float(v) for v in box]]], return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inp, multimask_output=False)
        m = self.proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]
        return (m.reshape(-1, *m.shape[-2:])[0].numpy() > 0).astype(np.uint8)


def grabcut_mask(bgr, box, iters=3) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        m = np.zeros((h, w), np.uint8)
        m[y1:y2, x1:x2] = 1
        return m
    mask = np.zeros((h, w), np.uint8)
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(bgr, mask, (x1, y1, x2 - x1, y2 - y1), bg, fg, iters, cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)


def largest_blob(mask, near=None, max_dist=None) -> np.ndarray | None:
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    best, best_score = None, -1
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if near is not None:
            d = np.hypot(*(cent[i] - near))
            if max_dist and d > max_dist:
                continue
            score = a / (1 + d / 20)
        else:
            score = a
        if score > best_score:
            best, best_score = i, score
    return None if best is None else (lab == best).astype(np.uint8)


def hsv_mask(bgr, lo, hi) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo, hi = np.array(lo), np.array(hi)
    if lo[0] <= hi[0]:
        m = cv2.inRange(hsv, lo, hi)
    else:  # hue wrap (red)
        m = cv2.inRange(hsv, lo, np.r_[179, hi[1:]]) | cv2.inRange(hsv, np.r_[0, lo[1:]], hi)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return (m > 0).astype(np.uint8)


class HistTracker:
    """Hue/saturation histogram of the object, back-projected in a window (fast per-frame tracking)."""

    def __init__(self, bgr, mask):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        self.hist = cv2.calcHist([hsv], [0, 1], mask.astype(np.uint8), [30, 32], [0, 180, 0, 256])
        cv2.normalize(self.hist, self.hist, 0, 255, cv2.NORM_MINMAX)
        self.area = int(mask.sum())

    def track(self, bgr, center, radius) -> np.ndarray | None:
        h, w = bgr.shape[:2]
        x0, y0 = int(max(0, center[0] - radius)), int(max(0, center[1] - radius))
        x1, y1 = int(min(w, center[0] + radius)), int(min(h, center[1] + radius))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        bp = cv2.calcBackProject([hsv], [0, 1], self.hist, [0, 180, 0, 256], 1)
        _, m = cv2.threshold(cv2.GaussianBlur(bp, (5, 5), 0), 60, 1, cv2.THRESH_BINARY)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        blob = largest_blob(m, near=np.array([center[0] - x0, center[1] - y0]), max_dist=radius)
        if blob is None:
            return None
        full = np.zeros((h, w), np.uint8)
        full[y0:y1, x0:x1] = blob
        return full


# ============================================================================ pose
def touches_border(box, size, margin=3) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= size[0] - margin or y2 >= size[1] - margin


def box_xyz(cam: CameraModel, box, z) -> tuple[np.ndarray, float]:
    """Centre and metric width of an image box back-projected to plane z."""
    x1, y1, x2, y2 = box
    P = cam.backproject_to_z([[x1, (y1 + y2) / 2], [x2, (y1 + y2) / 2], [(x1 + x2) / 2, y1],
                              [(x1 + x2) / 2, y2], [(x1 + x2) / 2, (y1 + y2) / 2]], z)
    return P[4], float(max(np.linalg.norm(P[0] - P[1]), np.linalg.norm(P[2] - P[3])))


class CubePoseFitter:
    def __init__(self, cam: CameraModel, cad_pts: np.ndarray, table_z: float, sym_deg: float):
        self.cam = cam
        self.hull = hull_vertices(cad_pts)
        self.size = cad_pts.max(0) - cad_pts.min(0)
        self.h = float(self.size[2])
        self.table_z = table_z
        self.sym = math.radians(sym_deg) if sym_deg > 0 else 2 * math.pi
        self.surface = sample_surface(cad_pts, 2000)

    @property
    def z_center(self):
        return self.table_z + self.h / 2

    def initial(self, mask) -> tuple[float, float, float] | None:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2)[::2]
        P = self.cam.backproject_to_z(c, self.table_z + self.h)[:, :2]
        (cx, cy), _, ang = cv2.minAreaRect((P * 1e4).astype(np.float32))
        return cx / 1e4, cy / 1e4, math.radians(ang)

    def _poly(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        P = self.hull @ R.T + [x, y, self.z_center]
        uv = self.cam.project(P)
        return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)

    def iou(self, roi_mask, off, x, y, yaw, scale):
        poly = ((self._poly(x, y, yaw) - off) * scale).astype(np.int32)
        m = np.zeros_like(roi_mask)
        cv2.fillPoly(m, [poly], 1)
        inter = np.count_nonzero(m & roi_mask)
        union = np.count_nonzero(m | roi_mask)
        return inter / union if union else 0.0

    def fit(self, mask, init=None, refine=True) -> tuple[np.ndarray, float] | None:
        """Returns ((x, y, z_center, yaw), iou)."""
        init = init or self.initial(mask)
        if init is None:
            return None
        x, y, yaw = init
        if not refine:
            return np.array([x, y, self.z_center, wrap(yaw, self.sym)]), float("nan")
        ys, xs = np.nonzero(mask)
        pad = 25
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(mask.shape[1], xs.max() + pad), min(mask.shape[0], ys.max() + pad)
        roi = mask[y0:y1, x0:x1]
        scale = min(1.0, 120.0 / max(roi.shape))
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) if scale < 1 else roi
        off = np.array([x0, y0], float)
        f = lambda a, b, c: self.iou(roi, off, a, b, c, scale)  # noqa: E731
        # coarse x/y/yaw scan around the initial guess, then coordinate descent from the best few
        # (a single start sometimes locked onto the wrong yaw in oblique views)
        scan = []
        for d in np.radians(np.arange(0, math.degrees(self.sym), 5)):
            for dx in (-0.003, 0.0, 0.003):
                for dy in (-0.003, 0.0, 0.003):
                    scan.append((f(x + dx, y + dy, yaw + d), x + dx, y + dy, yaw + d))
        scan.sort(key=lambda t: -t[0])
        starts, kept = [], []
        for c in scan:  # best starts with distinct yaw
            if all(abs(wrap(c[3] - k, self.sym)) > math.radians(12) for k in kept):
                starts.append(c)
                kept.append(c[3])
            if len(starts) == 3:
                break
        best = None
        for score, x, y, yaw in starts:
            for step, astep in ((0.004, math.radians(5)), (0.002, math.radians(2)), (0.001, math.radians(1)),
                                (0.0005, math.radians(0.5))):
                improved = True
                while improved:
                    improved = False
                    for dx, dy, da in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, astep),
                                       (0, 0, -astep)):
                        s = f(x + dx, y + dy, yaw + da)
                        if s > score + 1e-4:
                            score, x, y, yaw, improved = s, x + dx, y + dy, yaw + da, True
            if best is None or score > best[0]:
                best = (score, x, y, yaw)
        score, x, y, yaw = best
        return np.array([x, y, self.z_center, wrap(yaw, self.sym)]), score

    def icp(self, pose, depth_m, mask) -> np.ndarray:
        """Refine (x, y, yaw) by ICP of CAD surface points against the masked depth cloud (Open3D)."""
        import open3d as o3d

        ys, xs = np.nonzero(mask & (depth_m > 0))
        if len(xs) < 50:
            return pose
        z = depth_m[ys, xs]
        n = cv2.undistortPoints(np.column_stack([xs, ys]).astype(np.float64).reshape(-1, 1, 2),
                                self.cam.K, self.cam.dist).reshape(-1, 2)
        Pc = np.column_stack([n * z[:, None], z])
        T = self.cam.T_base_cam
        Pb = Pc @ T[:3, :3].T + T[:3, 3]
        Pb = Pb[Pb[:, 2] > self.table_z + 0.003]
        if len(Pb) < 50:
            return pose
        c, s = math.cos(pose[3]), math.sin(pose[3])
        T0 = np.eye(4)
        T0[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T0[:3, 3] = pose[:3]
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.surface))
        dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pb))
        r = o3d.pipelines.registration.registration_icp(
            src, dst, 0.01, T0, o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
        Tr = r.transformation
        yaw = math.atan2(Tr[1, 0], Tr[0, 0])  # keep it planar: the cube rests on the table
        return np.array([Tr[0, 3], Tr[1, 3], pose[2], wrap(yaw, self.sym)])


class PoseFilter:
    """Kalman (random walk) on x, y with gating; circular EMA on yaw modulo the symmetry."""

    def __init__(self, q, r, yaw_alpha, sym_rad, jump_m=0.03):
        self.q, self.r, self.a, self.sym, self.jump = q, r, yaw_alpha, sym_rad, jump_m
        self.x = None
        self.P = None
        self.yaw = None
        self._jump_count = 0

    def reset(self):
        self.x = None

    def update(self, meas):
        z = np.asarray(meas[:2], float)
        if self.x is None:
            self.x, self.P, self.yaw = z.copy(), np.eye(2) * self.r, meas[3]
            return self.state(meas[2])
        self.P = self.P + np.eye(2) * self.q
        if np.linalg.norm(z - self.x) > self.jump:
            self._jump_count += 1
            if self._jump_count < 3:  # outlier; the cube really moved only if it persists
                return self.state(meas[2])
            self.x, self.P, self.yaw = z.copy(), np.eye(2) * self.r, meas[3]
        self._jump_count = 0
        K = self.P @ np.linalg.inv(self.P + np.eye(2) * self.r)
        self.x = self.x + K @ (z - self.x)
        self.P = (np.eye(2) - K) @ self.P
        self.yaw = wrap(self.yaw + self.a * wrap(meas[3] - self.yaw, self.sym), self.sym)
        return self.state(meas[2])

    def state(self, z):
        return np.array([self.x[0], self.x[1], z, self.yaw])


# ============================================================================ façade
@dataclass
class PerceptionResult:
    t: float = 0.0
    frame_idx: int = 0
    cube: np.ndarray | None = None  # filtered (x, y, z_center, yaw) in base frame
    cube_raw: np.ndarray | None = None
    cube_px: np.ndarray | None = None
    cube_score: float = 0.0
    cube_mask: np.ndarray | None = None
    cube_source: str = ""
    frozen: bool = False
    lost: int = 0
    tray: np.ndarray | None = None  # drop target (x, y, z)
    tray_box: np.ndarray | None = None
    tray_center: np.ndarray | None = None
    marker_px: np.ndarray | None = None
    boxes: list = field(default_factory=list)
    ms: float = 0.0


class Perception:
    def __init__(self, cfg, cam: CameraModel, table_z: float, kin=None, use_depth=False):
        p, o = cfg.perception, cfg.objects
        self.cfg, self.p, self.o = cfg, p, o
        self.cam, self.kin, self.table_z = cam, kin, table_z
        self.use_depth = use_depth
        from .objectmodel import ObjectModel

        self.obj = ObjectModel(cfg)
        print(f"[perception] {self.obj.describe()}")
        self.fitter = CubePoseFitter(cam, self.obj.pts, table_z, self.obj.sym_deg)
        self.filter = PoseFilter(p["kalman_q"], p["kalman_r"], p["yaw_alpha"], self.obj.sym)
        self.query_img = None
        qi = resolve(o["object_image"])
        if qi.exists():
            self.query_img = cv2.imread(str(qi))
        self.owl = self.sam = None
        if p["detector"] in ("auto", "owlv2"):
            try:
                self.owl = OwlDetector(p["owlv2_model"], p["device"])
                print(f"[perception] OWLv2 on {self.owl.device}")
            except Exception as e:
                if p["detector"] == "owlv2":
                    raise
                print(f"[perception] OWLv2 unavailable ({e}); colour detector only")
        if self.owl is not None and p["use_sam2"]:
            try:
                self.sam = Sam2Segmenter(p["sam2_model"], p["device"])
                print("[perception] SAM2 loaded")
            except Exception as e:
                print(f"[perception] SAM2 unavailable ({e}); GrabCut masks")
        self.tracker: HistTracker | None = None
        self.res = PerceptionResult()
        self._last_detect = 0.0
        self._last_tray = 0.0
        self._tray_hist: list[np.ndarray] = []
        self.q = None  # latest joint angles (for arm mask / occlusion / marker)
        self.allow_redetect = True

    # ------------------------------------------------------------- helpers
    def arm_mask(self, shape) -> np.ndarray | None:
        """Projected silhouette of the arm (thick polyline through the link frames)."""
        if self.kin is None or self.q is None or self.cam.T_base_cam is None:
            return None
        self.kin.fk_flange(self.q[:5])
        r = self.kin.robot
        pts = [r.get_T_world_frame(f)[:3, 3] for f in
               ("base_link", "shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link",
                "gripper_frame_link")]
        uv = self.cam.project(np.array(pts))
        m = np.zeros(shape[:2], np.uint8)
        thick = max(12, int(0.045 * self.cam.K[0, 0] / max(0.2, np.linalg.norm(self.cam.T_base_cam[:3, 3] - pts[3]))))
        cv2.polylines(m, [uv.astype(np.int32)], False, 1, thick)
        cv2.circle(m, tuple(uv[-1].astype(int)), thick, 1, -1)
        return m

    def tool_px_and_z(self):
        if self.kin is None or self.q is None or self.cam.T_base_cam is None:
            return None, None
        T = self.kin.fk(self.q[:5])
        return self.cam.project(T[:3, 3])[0], T[2, 3]

    def _mask_from_box(self, bgr, box):
        if self.sam is not None:
            try:
                return self.sam.box_mask(bgr, box)
            except Exception as e:
                print(f"[perception] SAM2 failed ({e}); GrabCut")
                self.sam = None
        return grabcut_mask(bgr, box)

    def _valid_cube_box(self, box, arm) -> bool:
        if touches_border(box, self.cam.size):
            return False
        c, width = box_xyz(self.cam, box, self.table_z + self.fitter.h)
        s = self.cfg.safety
        inside = (s["x_range"][0] - 0.05 <= c[0] <= s["x_range"][1] + 0.05 and
                  s["y_range"][0] - 0.05 <= c[1] <= s["y_range"][1] + 0.05)
        ok_size = 0.5 * self.obj.width <= width <= 2.5 * max(self.obj.length, self.obj.height)
        if arm is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            sub = arm[max(0, y1):y2, max(0, x1):x2]
            if sub.size and sub.mean() > 0.5:
                return False
        return inside and ok_size

    # ------------------------------------------------------------- detection
    def detect_cube(self, bgr) -> tuple[np.ndarray | None, str, list]:
        arm = self.arm_mask(bgr.shape)
        cands = []
        if self.owl is not None:
            if self.query_img is not None and self.p["image_guided"]:
                cands += self.owl.image_guided(bgr, self.query_img, thr=0.5)
            cands += [c for c in self.owl.text(bgr, list(self.o["object_text_queries"]), thr=self.p["object_score_min"])]
        cands = [c for c in cands if self._valid_cube_box(c[0], arm)]
        cands.sort(key=lambda c: -c[1])
        if cands:
            box, score, label = cands[0]
            mask = largest_blob(self._mask_from_box(bgr, box))
            if mask is not None and mask.sum() >= self.p["min_mask_px"]:
                return mask, f"owlv2:{label}:{score:.2f}", cands
        # colour fallback
        m = hsv_mask(bgr, self.p["object_hsv_lo"], self.p["object_hsv_hi"])
        if arm is not None:
            m &= (1 - arm)
        blob = largest_blob(m)
        if blob is not None and blob.sum() >= self.p["min_mask_px"]:
            return blob, "color", cands
        return None, "", cands

    def detect_tray(self, bgr):
        if self.owl is None:
            return None, None, None
        arm = self.arm_mask(bgr.shape)
        z_mid = self.table_z + self.o["tray_height_m"] / 2
        best = None
        for box, score, label in self.owl.text(bgr, list(self.o["tray_text_queries"]), thr=self.p["tray_score_min"]):
            if touches_border(box, self.cam.size):
                continue  # objects must be fully visible (this also drops the arm's base at the edge)
            c, width = box_xyz(self.cam, box, z_mid)
            s = self.cfg.safety
            if not 0.04 <= width <= 0.40:
                continue
            if not (s["x_range"][0] - 0.08 <= c[0] <= s["x_range"][1] + 0.08 and
                    s["y_range"][0] - 0.08 <= c[1] <= s["y_range"][1] + 0.08):
                continue
            if arm is not None:
                x1, y1, x2, y2 = [int(v) for v in box]
                sub = arm[max(0, y1):y2, max(0, x1):x2]
                if sub.size and sub.mean() > 0.3:
                    continue
            if self.res.cube is not None and np.linalg.norm(c[:2] - self.res.cube[:2]) < 0.03:
                continue  # that's the cube
            if best is None or score > best[1]:
                best = (box, score)
        if best is None:
            return None, None, None
        box = best[0]
        mask = largest_blob(self._mask_from_box(bgr, box))
        if mask is None:
            return None, None, None
        M = cv2.moments(mask)
        uv = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        c = self.cam.backproject_to_z([uv], z_mid)[0]
        target = np.array([c[0], c[1], self.table_z + self.o["tray_height_m"] + self.p["drop_height_m"]])
        return target, np.array(box), c

    def detect_marker(self, bgr):
        g = self.cfg.gripper_marker
        if not g["enabled"] or self.kin is None or self.q is None:
            return None
        pred = self.cam.project(self.kin.marker_point(self.q[:5]))[0]
        m = hsv_mask(bgr, g["hsv_lo"], g["hsv_hi"])
        blob = largest_blob(m, near=pred, max_dist=g["search_radius_px"])
        if blob is None or blob.sum() < 15:
            return None
        M = cv2.moments(blob)
        return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])

    # ------------------------------------------------------------- main step
    def process(self, frame, q=None, want_tray=True) -> PerceptionResult:
        t0 = time.perf_counter()
        if q is not None:
            self.q = np.asarray(q, float)
        bgr = frame.bgr
        r = PerceptionResult(t=frame.t, frame_idx=frame.idx, tray=self.res.tray, tray_box=self.res.tray_box,
                             tray_center=self.res.tray_center, lost=self.res.lost, cube=self.res.cube)
        # --- occlusion by the gripper: keep the last pose
        tool_px, tool_z = self.tool_px_and_z()
        if (self.res.cube is not None and tool_px is not None and self.res.cube_px is not None
                and np.linalg.norm(tool_px - self.res.cube_px) < self.p["occlusion_radius_px"]
                and tool_z < self.table_z + self.fitter.h + self.p["occlusion_height_m"]):
            r.frozen, r.cube_px, r.cube_source = True, self.res.cube_px, "frozen"
        else:
            mask, src = None, ""
            due = (now() - self._last_detect) > self.p["redetect_s"] and self.allow_redetect
            if self.tracker is not None and self.res.cube_px is not None and not due:
                mask = self.tracker.track(bgr, self.res.cube_px, 70)
                if mask is not None and not (0.4 < mask.sum() / max(1, self.tracker.area) < 2.5):
                    mask = None
                src = "track"
            if mask is None and (self.tracker is None or due or self.res.lost >= 2):
                mask, src, r.boxes = self.detect_cube(bgr)
                self._last_detect = now()
                if mask is not None:
                    self.tracker = HistTracker(bgr, mask)
            if mask is not None:
                fit = self.fitter.fit(mask, refine=self.p["silhouette_fit"])
                if fit is not None:
                    pose, score = fit
                    if self.use_depth and frame.depth_m is not None and self.p["icp"]:
                        try:
                            pose = self.fitter.icp(pose, frame.depth_m, mask)
                        except Exception as e:
                            print(f"[perception] ICP skipped: {e}")
                    r.cube_raw, r.cube_score, r.cube_mask, r.cube_source = pose, score, mask, src
                    M = cv2.moments(mask)
                    r.cube_px = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
                    r.cube = self.filter.update(pose)
                    r.lost = 0
            if r.cube_raw is None:
                r.lost = self.res.lost + 1
                r.cube_px = self.res.cube_px
                if r.lost > self.p["lost_frames"]:
                    r.cube, self.tracker = None, None
                    self.filter.reset()
        # --- tray (slow refresh, median of the last few)
        if want_tray and self.allow_redetect and now() - self._last_tray > self.p["tray_refresh_s"]:
            self._last_tray = now()
            tgt, box, c = self.detect_tray(bgr)
            if tgt is not None:
                self._tray_hist = (self._tray_hist + [tgt])[-5:]
                r.tray, r.tray_box, r.tray_center = np.median(self._tray_hist, axis=0), box, c
        r.marker_px = self.detect_marker(bgr)
        r.ms = (time.perf_counter() - t0) * 1000
        self.res = r
        return r


class PerceptionThread:
    """Runs Perception on every new camera frame; the controller reads .latest without blocking."""

    def __init__(self, perception: Perception, camera, q_getter):
        self.p, self.cam, self.q_getter = perception, camera, q_getter
        self.latest = PerceptionResult()
        self.frame = None
        self.want_tray = True
        self._stop = False
        self.error = None
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        idx = -1
        while not self._stop:
            f = self.cam.wait_new(idx, 1.0)
            if f is None or f.idx == idx:
                continue
            idx = f.idx
            try:
                self.latest = self.p.process(f, self.q_getter(), self.want_tray)
                self.frame = f
            except Exception as e:  # keep running; controller sees stale timestamps
                self.error = e
                print(f"[perception] error: {e}")
                time.sleep(0.1)

    def stop(self):
        self._stop = True
        self._th.join(timeout=2)
