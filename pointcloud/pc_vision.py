"""Point cloud from the RGB F450 (monocular depth) for detection, separation from the arm, and grasping.

Per frame:
  1. Depth Anything V2 (small) -> relative inverse depth.
  2. Metric scale: the table plane is known (autonomous --setup) and so is the camera pose (solvePnP on the
     setup points + the F450 intrinsics), so every table pixel has a known true depth. A robust fit
     1/depth = a*disp + b on table pixels turns the network output into metres -> a metric point cloud.
     (Tested 7 Dec: table flat to 1.4 mm median, the 25 mm cube measured 26.6 mm.)
  3. Arm removal: the robot's links (forward kinematics, a separate Kinematics instance) are capsules; cloud
     points inside them are the arm, so the cube stays separable even when the gripper is right next to it.
  4. Objects: points 6 mm-12 cm above the table, not arm, in the workspace -> connected components ->
     per component: footprint (minimum-area rectangle of the top points), height, centroid.
     The cube = component whose footprint/height match the CAD; refined by planar ICP of the CAD's
     visible surface to the component. The tray = large component; OWLv2 labels confirm both (~every 1.5 s).
  5. Grasp from the cloud: centre, yaw (mod symmetry), measured top height, width across the jaws.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from pbvs.common import load_yaml, resolve
from pbvs.kinematics import Kinematics
from pbvs.perception import OwlDetector, sample_surface
from vision import TopResult


@dataclass
class CloudResult(TopResult):
    height_map: np.ndarray | None = None   # metres above the table, per pixel (NaN outside)
    arm_mask: np.ndarray | None = None
    comps: list = field(default_factory=list)
    cube_pose: np.ndarray | None = None    # x, y, z_center, yaw
    cube_top_h: float | None = None        # measured top height above the table (m)
    cube_dims: tuple | None = None         # footprint (m)
    grasp_yaw: float | None = None
    grasp_width: float | None = None
    tray_rim_h: float | None = None
    points: np.ndarray | None = None       # subsampled cloud (N,3) base frame, for the panel / PLY
    point_h: np.ndarray | None = None
    scale_inliers: float = 0.0


class CameraGeometry:
    def __init__(self, cfg, setup, table, obj):
        intr = load_yaml(cfg.pointcloud["intrinsics"])
        if intr is None:
            raise SystemExit("no F450 intrinsics (config/intrinsics.yaml)")
        self.K = np.array(intr["K"], float)
        self.dist = np.array(intr["dist"], float).ravel()
        px = np.array(setup["top_px"], float)
        xy = np.array(setup["top_xy"], float)
        P = np.array([[x, y, table((x, y)) + obj.height / 2] for x, y in xy])
        ok, rv, tv = cv2.solvePnP(P, px, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
        rv, tv = cv2.solvePnPRefineLM(P, px, self.K, self.dist, rv, tv)
        pr, _ = cv2.projectPoints(P, rv, tv, self.K, self.dist)
        self.reproj = np.linalg.norm(pr.reshape(-1, 2) - px, axis=1)
        R, _ = cv2.Rodrigues(rv)
        T_cb = np.eye(4)
        T_cb[:3, :3], T_cb[:3, 3] = R, tv.ravel()
        self.T_cb = T_cb
        self.T_bc = np.linalg.inv(T_cb)
        self.rvec, self.tvec = rv, tv
        self._rays = None

    def rays(self, w, h, stride):
        key = (w, h, stride)
        if self._rays is None or self._rays[0] != key:
            vv, uu = np.mgrid[0:h:stride, 0:w:stride]
            n = cv2.undistortPoints(np.stack([uu, vv], -1).reshape(-1, 1, 2).astype(np.float64), self.K,
                                    self.dist).reshape(-1, 2)
            rc = np.column_stack([n, np.ones(len(n))])
            self._rays = (key, rc @ self.T_bc[:3, :3].T, uu, vv)
        return self._rays[1:]

    def project(self, P):
        uv, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 3), self.rvec, self.tvec, self.K, self.dist)
        return uv.reshape(-1, 2)


class MonoDepth:
    def __init__(self, name, device="cuda"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.dev = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModelForDepthEstimation.from_pretrained(name, dtype=self.dtype).to(self.dev).eval()

    def disparity(self, bgr, out_hw):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = self.proc(images=rgb, return_tensors="pt").to(self.dev, self.dtype)
        with torch.no_grad():
            d = self.model(**inp).predicted_depth
        return torch.nn.functional.interpolate(d[None].float(), size=out_hw, mode="bilinear")[0, 0].cpu().numpy()


LINKS = ["base_link", "shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link",
         "gripper_frame_link"]


class PointCloudVision:
    def __init__(self, cfg, setup):
        from core import load_table
        from pbvs.objectmodel import ObjectModel

        self.cfg = cfg
        self.pc = cfg.pointcloud
        self.o, self.p = cfg.objects, cfg.perception
        self.table = load_table(cfg)
        self.obj = ObjectModel(cfg)
        self.geo = CameraGeometry(cfg, setup, self.table, self.obj)
        print(f"[cloud] camera pose from the setup points: reprojection {self.geo.reproj.mean():.1f} px mean, "
              f"camera at {np.round(self.geo.T_bc[:3, 3], 3)} m (base frame)")
        print("[cloud] loading Depth Anything V2 ...")
        self.depth = MonoDepth(self.pc["depth_model"], self.p["device"])
        self.owl = OwlDetector(self.p["owlv2_model"], self.p["device"])
        self.kin = Kinematics(cfg)  # own instance: the control loop uses its own (placo is not thread safe)
        self.q_getter = lambda: None
        px = np.array(setup["top_px"], float)
        c = px.mean(0)
        self.region = cv2.convexHull(((px - c) * self.pc["region_scale"] + c).astype(np.float32))
        self.H = np.array(setup["H_top"], float)
        # CAD model points for ICP (centred, resting on z = 0)
        pts = self.obj.pts.copy()
        pts[:, 2] -= pts[:, 2].min()
        self.cad = sample_surface(pts, 1500)
        self.owl_last = 0.0
        self.owl_boxes = {"cube": [], "tray": []}
        self.last_cube = None
        self._region_mask = None

    # homography helpers kept for the shared viewer / run loop
    def to_xy(self, px):
        v = self.H @ np.r_[px, 1.0]
        return v[:2] / v[2]

    def to_px(self, xy):
        z = self.table(xy) + self.obj.height / 2
        return self.geo.project([[xy[0], xy[1], z]])[0]

    # ------------------------------------------------------------------ geometry
    def _scale(self, disp, rays_b, origin, valid_tab):
        """Fit 1/depth = a*disp + b on table pixels (robust), return metric depth along each ray."""
        a_, b_, c_ = self.table.plane
        den = rays_b[:, 2] - a_ * rays_b[:, 0] - b_ * rays_b[:, 1]
        s_tab = (a_ * origin[0] + b_ * origin[1] + c_ - origin[2]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        idx = np.flatnonzero(valid_tab & (s_tab > 0.05))
        if len(idx) < 50:
            return None, 0.0
        idx = idx[:: max(1, len(idx) // 3000)]
        d, z = disp[idx], s_tab[idx]
        A = np.column_stack([d, np.ones_like(d)])
        best, coef = -1, None
        rng = np.random.default_rng(0)
        for _ in range(150):
            j = rng.choice(len(d), 2, replace=False)
            try:
                cf = np.linalg.solve(A[j], 1 / z[j])
            except np.linalg.LinAlgError:
                continue
            inl = np.abs(A @ cf - 1 / z) * z ** 2 < 0.004
            if inl.sum() > best:
                best, coef = inl.sum(), cf
        inl = np.abs(A @ coef - 1 / z) * z ** 2 < 0.004
        coef = np.linalg.lstsq(A[inl], 1 / z[inl], rcond=None)[0]
        depth = 1 / np.clip(coef[0] * disp + coef[1], 1e-3, None)
        return depth, float(inl.mean())

    def _arm_points(self, P, q):
        if q is None:
            return np.zeros(len(P), bool)
        self.kin.fk_flange(q[:5])
        r = self.kin.robot
        pts = [r.get_T_world_frame(f)[:3, 3] for f in LINKS]
        arm = np.zeros(len(P), bool)
        rad = self.pc["arm_radius_m"]
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
            d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
            arm |= d < rad
        # the jaws reach below gripper_frame_link: a small sphere around the tip
        arm |= np.linalg.norm(P - pts[-1], axis=1) < self.pc["jaw_radius_m"]
        return arm

    def _icp(self, P, init):
        """Planar (x, y, yaw) ICP of the CAD surface onto the component's points."""
        x, y, yaw = init
        tree = cKDTree(P)
        for _ in range(20):
            c, s = math.cos(yaw), math.sin(yaw)
            M = self.cad @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + [x, y, 0]
            M[:, 2] += self.table((x, y))
            # only CAD points that face the camera can be seen
            dist, nn = tree.query(M, distance_upper_bound=0.02)
            ok = np.isfinite(dist)
            if ok.sum() < 30:
                break
            src, dst = M[ok, :2], P[nn[ok], :2]
            ms, md = src.mean(0), dst.mean(0)
            Hm = (src - ms).T @ (dst - md)
            U, _, Vt = np.linalg.svd(Hm)
            Rm = Vt.T @ U.T
            if np.linalg.det(Rm) < 0:
                Vt[-1] *= -1
                Rm = Vt.T @ U.T
            dyaw = math.atan2(Rm[1, 0], Rm[0, 0])
            t = md - Rm @ ms
            # compose: rotate about the current centre
            cxy = np.array([x, y])
            cxy = Rm @ cxy + t
            x, y, yaw = cxy[0], cxy[1], yaw + dyaw
            if abs(dyaw) < 1e-3 and np.linalg.norm(t) < 2e-4:
                break
        return x, y, yaw

    # ------------------------------------------------------------------ main
    def detect(self, bgr, want_tray=True) -> CloudResult:
        t0 = time.perf_counter()
        r = CloudResult()
        h_img, w_img = bgr.shape[:2]
        st = self.pc["stride"]
        rays_b, uu, vv = self.geo.rays(w_img, h_img, st)
        disp = self.depth.disparity(bgr, (h_img, w_img))[::st, ::st].reshape(-1)
        if self._region_mask is None or self._region_mask.shape != uu.shape:
            self._region_mask = np.array([cv2.pointPolygonTest(self.region, (float(u), float(v)), False) >= 0
                                          for u, v in zip(uu.ravel(), vv.ravel())]).reshape(uu.shape)
        inreg = self._region_mask.ravel()
        origin = self.geo.T_bc[:3, 3]
        q = self.q_getter()
        # table pixels for the scale fit: in the region, and not where the arm projects
        depth, r.scale_inliers = self._scale(disp, rays_b, origin, inreg)
        if depth is None:
            r.ms = (time.perf_counter() - t0) * 1000
            return r
        P = origin + rays_b * depth[:, None]
        a_, b_, c_ = self.table.plane
        hgt = P[:, 2] - (a_ * P[:, 0] + b_ * P[:, 1] + c_)
        arm = self._arm_points(P, q)
        r.height_map = np.where(inreg, hgt, np.nan).reshape(uu.shape)
        r.arm_mask = arm.reshape(uu.shape)
        s = self.cfg.safety
        ws = ((P[:, 0] > s["x_range"][0] - 0.06) & (P[:, 0] < s["x_range"][1] + 0.06) &
              (P[:, 1] > s["y_range"][0] - 0.06) & (P[:, 1] < s["y_range"][1] + 0.06))
        objm = inreg & ws & ~arm & (hgt > self.pc["min_height_m"]) & (hgt < self.pc["max_height_m"])
        keep = inreg & ws & (hgt > -0.02) & (hgt < 0.2)
        sub = np.flatnonzero(keep)[::4]
        r.points, r.point_h = P[sub], np.where(arm[sub], -1.0, hgt[sub])
        # ---- OWLv2 labels every owl_every_s
        if time.monotonic() - self.owl_last > self.pc["owl_every_s"]:
            self.owl_last = time.monotonic()
            cb = self.owl.text(bgr, list(self.o["object_text_queries"]), thr=self.p["object_score_min"])
            tb = self.owl.text(bgr, list(self.o["tray_text_queries"]), thr=self.p["tray_score_min"]) if want_tray else []
            self.owl_boxes = {"cube": [np.array(b) for b, _, _ in cb], "tray": [np.array(b) for b, _, _ in tb]}
        # ---- components
        m = objm.reshape(uu.shape).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        H_ = hgt.reshape(uu.shape)
        Pg = P.reshape(*uu.shape, 3)
        cube_c, tray_c = [], []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.pc["min_comp_px"]:
                continue
            sel = lab == i
            pts, hh = Pg[sel], H_[sel]
            top_h = float(np.percentile(hh, 90))
            top = pts[hh > 0.6 * top_h]
            if len(top) < 5:
                continue
            (cx, cy), (dw, dl), ang = cv2.minAreaRect((top[:, :2] * 1e4).astype(np.float32))
            dims = (min(dw, dl) / 1e4, max(dw, dl) / 1e4)
            ys_, xs_ = np.nonzero(sel)
            box = np.array([xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1], float) * st
            comp = dict(center=np.array([cx, cy]) / 1e4, dims=dims, top_h=top_h, yaw=math.radians(ang),
                        box=box, pts=pts, area=int(sel.sum()))
            r.comps.append(comp)
            c_ok = (abs(top_h - self.obj.height) < 0.45 * self.obj.height + 0.004
                    and 0.5 * self.obj.width < dims[0] < 1.8 * self.obj.length + 0.01 and dims[1] < 2.2 * self.obj.length + 0.01)
            t_ok = dims[1] > self.pc["tray_min_size_m"] and top_h < 0.08
            owl_c = any(_overlap(box, b) > 0.3 for b in self.owl_boxes["cube"])
            owl_t = any(_overlap(box, b) > 0.3 for b in self.owl_boxes["tray"])
            if c_ok or (owl_c and top_h < 0.08 and dims[1] < 0.08):
                cube_c.append((comp, owl_c))
            if t_ok or owl_t and dims[1] > 0.05:
                tray_c.append((comp, owl_t))
        # ---- tray: ORANGE pixels (saturation separates it from the wooden table), as a cloud blob
        tray = self._orange_tray(bgr, st, uu.shape, Pg, H_, inreg.reshape(uu.shape), arm.reshape(uu.shape))
        if tray is None and tray_c:  # no orange found: fall back to the geometric / OWL guess
            tray = max(tray_c, key=lambda c: (c[1], c[0]["dims"][1]))[0]
        tray_c = [tray] if tray is not None else []
        if tray is not None:
            r.tray_xy = tray["center"]
            r.tray_box = tray["box"]
            r.tray_px = (tray["box"][:2] + tray["box"][2:]) / 2
            r.tray_rim_h = tray["top_h"]
        # ---- cube: outside the tray, prefer OWL agreement, then continuity
        best = None
        for comp, owl_c in cube_c:
            if tray_c and _inside(comp["center"], tray):
                continue  # already in the tray
            score = (1.0 if owl_c else 0.5)
            if self.last_cube is not None and np.linalg.norm(comp["center"] - self.last_cube) < 0.03:
                score += 0.3
            if best is None or score > best[1]:
                best = (comp, score)
        if best is not None:
            comp = best[0]
            x, y, yaw = self._icp(comp["pts"], (comp["center"][0], comp["center"][1], comp["yaw"]))
            sym = self.obj.sym
            yaw = (yaw + sym / 2) % sym - sym / 2
            r.cube_pose = np.array([x, y, self.table((x, y)) + self.obj.height / 2, yaw])
            r.cube_xy = np.array([x, y])
            r.cube_top_h = comp["top_h"]
            r.cube_dims = comp["dims"]
            r.cube_box = comp["box"]
            r.cube_px = (comp["box"][:2] + comp["box"][2:]) / 2
            r.cube_score = best[1]
            r.grasp_yaw = yaw + self.obj.close_dir_yaw
            r.grasp_width = comp["dims"][0]
            self.last_cube = r.cube_xy
        r.ms = (time.perf_counter() - t0) * 1000
        return r

    def _orange_tray(self, bgr, st, shape, Pg, H_, inreg, arm):
        hsv = cv2.cvtColor(bgr[::st, ::st][:shape[0], :shape[1]], cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, np.array(self.pc["tray_hsv_lo"]), np.array(self.pc["tray_hsv_hi"])) > 0
        m &= inreg & ~arm & (H_ > -0.01) & (H_ < 0.08)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        s = self.cfg.safety
        best = None
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < self.pc["min_comp_px"] * 4:
                continue
            sel = lab == i
            pts, hh = Pg[sel], H_[sel]
            (cx, cy), (dw, dl), ang = cv2.minAreaRect((pts[:, :2] * 1e4).astype(np.float32))
            dims = (min(dw, dl) / 1e4, max(dw, dl) / 1e4)
            c = np.array([cx, cy]) / 1e4
            if dims[1] < self.pc["tray_min_size_m"] or dims[1] > 0.35:
                continue  # e.g. the small orange piece on the back wall
            if not (s["x_range"][0] - 0.08 < c[0] < s["x_range"][1] + 0.08 and
                    s["y_range"][0] - 0.08 < c[1] < s["y_range"][1] + 0.08):
                continue
            ys_, xs_ = np.nonzero(sel)
            box = np.array([xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1], float) * st
            t = dict(center=c, dims=dims, top_h=float(np.percentile(hh, 95)), box=box, area=int(sel.sum()))
            if best is None or t["area"] > best["area"]:
                best = t
        return best

    # ------------------------------------------------------------------ viewer panel
    def panel(self, r: CloudResult, h=480):
        """Bird's-eye view of the cloud over the workspace: colour = height, grey = arm."""
        s = self.cfg.safety
        x0, x1 = s["x_range"][0] - 0.06, s["x_range"][1] + 0.06
        y0, y1 = s["y_range"][0] - 0.06, s["y_range"][1] + 0.06
        w = int(h * (y1 - y0) / (x1 - x0))
        img = np.full((h, w, 3), 30, np.uint8)
        if r.points is not None and len(r.points):
            P, ph = r.points, r.point_h
            u = ((y1 - P[:, 1]) / (y1 - y0) * (w - 1)).astype(int)   # +y to the left, like looking from behind the arm
            v = ((x1 - P[:, 0]) / (x1 - x0) * (h - 1)).astype(int)   # far (+x) at the top
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            col = cv2.applyColorMap(np.clip(ph * 1000 * 4, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
            col[ph < 0] = (150, 150, 150)
            img[v[ok], u[ok]] = col[ok]

        def to_uv(xy):
            return int((y1 - xy[1]) / (y1 - y0) * (w - 1)), int((x1 - xy[0]) / (x1 - x0) * (h - 1))
        if r.cube_pose is not None:
            x, y, _, yaw = r.cube_pose
            c, s_ = math.cos(yaw), math.sin(yaw)
            hw = self.obj.width / 2
            corners = [(x + c * dx - s_ * dy, y + s_ * dx + c * dy) for dx, dy in ((hw, hw), (hw, -hw), (-hw, -hw), (-hw, hw))]
            cv2.polylines(img, [np.array([to_uv(p) for p in corners], np.int32)], True, (0, 255, 0), 2)
        if r.tray_xy is not None:
            cv2.drawMarker(img, to_uv(r.tray_xy), (255, 0, 255), cv2.MARKER_SQUARE, 30, 2)
        cv2.putText(img, f"point cloud  {r.ms:.0f} ms  scale-fit {r.scale_inliers * 100:.0f}%", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if r.cube_top_h is not None:
            cv2.putText(img, f"cube top {r.cube_top_h * 1000:.0f} mm  width {r.grasp_width * 1000:.0f} mm", (8, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        return img


def _overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area if area > 0 else 0.0


def _inside(xy, tray):
    c, (w, l) = tray["center"], tray["dims"]
    return np.linalg.norm(np.asarray(xy) - c) < 0.5 * l


class CloudThread:
    """Same interface as vision.TopThread (latest, frame, tray_xy, stop)."""

    def __init__(self, vision: PointCloudVision, cam):
        self.v, self.cam = vision, cam
        self.latest = CloudResult()
        self.frame = None
        self.tray_xy_hist: list[np.ndarray] = []
        self.tray_xy = None
        self.tray_rim_hist: list[float] = []
        self.tray_rim_h = None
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
                    # a jump of > 4 cm restarts the history (the tray was moved)
                    if self.tray_xy is not None and np.linalg.norm(r.tray_xy - self.tray_xy) > 0.04:
                        self.tray_xy_hist, self.tray_rim_hist = [], []
                    self.tray_xy_hist = (self.tray_xy_hist + [r.tray_xy])[-7:]
                    self.tray_xy = np.median(self.tray_xy_hist, axis=0)
                    if r.tray_rim_h is not None:
                        self.tray_rim_hist = (self.tray_rim_hist + [r.tray_rim_h])[-7:]
                        self.tray_rim_h = float(np.median(self.tray_rim_hist))
                self.latest, self.frame = r, f
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[cloud] error: {e}")
                time.sleep(0.2)

    def stop(self):
        self._stop = True
        self.th.join(timeout=2)


def save_ply(path, P, h):
    col = cv2.applyColorMap(np.clip(h * 1000 * 4, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)
    col[h < 0] = (150, 150, 150)
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(P, col):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[2]} {c[1]} {c[0]}\n")
