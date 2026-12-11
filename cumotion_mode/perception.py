"""Two-camera perception for the cuMotion mode.

* Overhead Intel F450 (RGB, monocular metric point cloud from the autonomous ``--setup``):
  finds the cube pose and the tray, which become cuMotion world obstacles and task targets.
* Wrist Ausha webcam: at the pre-grasp pose it measures where the cube sits relative to the
  pixel/angle learned during ``--setup``, for the last-centimetre PBVS alignment.

Both run in their own threads using the project's existing modules; this class is only the adapter
that turns their output into the poses cuMotion needs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "autonomous"), str(ROOT / "pointcloud")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import load_setup, load_table, open_cameras  # noqa: E402
from pbvs.objectmodel import ObjectModel  # noqa: E402
from pc_vision import CloudThread, PointCloudVision, save_ply  # noqa: E402
from vision import WristThread, WristVision  # noqa: E402


class TwoCameras:
    def __init__(self, cfg, setup: dict | None, q_getter, verbose: bool = True):
        if setup is None:
            raise SystemExit("no autonomous/state/setup.yaml - run  python autonomous/run.py --setup  first")
        self.cfg, self.setup = cfg, setup
        self.table = load_table(cfg)
        self.obj = ObjectModel(cfg)
        if verbose:
            print(f"[cumotion] {self.obj.describe()}")
        self.top_cam, self.wr_cam = open_cameras(cfg)
        print("[cumotion] loading the overhead point-cloud detector (OWLv2 + Depth Anything V2) ...")
        self.topv = PointCloudVision(cfg, setup)
        self.topv.q_getter = q_getter
        self.topth = CloudThread(self.topv, self.top_cam)
        self.wv = WristVision(cfg.wrist_camera, setup)
        self.wth = WristThread(self.wv, self.wr_cam)

    # ------------------------------------------------------------------ overhead
    @property
    def top(self):
        return self.topth.latest

    def cube(self):
        """Overhead cube pose [x, y, z_centre, yaw] or None."""
        r = self.top
        return None if r.cube_pose is None else np.asarray(r.cube_pose, float).copy()

    def tray(self):
        """(centre_xy, [short, long], rim_height, yaw) or None."""
        r = self.top
        if r.tray_xy is None:
            return None
        c = np.asarray(r.tray_xy, float)
        best = None
        for comp in r.comps:
            d = np.linalg.norm(np.asarray(comp["center"], float) - c)
            if best is None or d < best[0]:
                best = (d, comp)
        if best is not None and best[0] < 0.05:
            comp = best[1]
            return c.copy(), tuple(comp["dims"]), float(r.tray_rim_h or 0.035), float(comp.get("yaw", 0.0))
        return c.copy(), tuple(self.cfg.cumotion.get("tray_size_m", [0.16, 0.16])), \
            float(r.tray_rim_h or self.cfg.objects.get("tray_height_m", 0.035)), 0.0

    def save_cloud(self, path):
        r = self.top
        if r.points is not None:
            save_ply(path, r.points, r.point_h)

    # ------------------------------------------------------------------ wrist
    def wrist(self, max_age=0.5):
        return self.wth.fresh(max_age)

    # ------------------------------------------------------------------ display
    def panel(self, top_bgr=None, wrist_bgr=None, lines=()):
        import cv2

        r = self.top
        top = top_bgr if top_bgr is not None else (self.topth.frame.bgr if self.topth.frame else None)
        wr = wrist_bgr if wrist_bgr is not None else (self.wth.frame.bgr if self.wth.frame else None)
        imgs = []
        if top is not None:
            t = top.copy()
            for i, ln in enumerate((f"overhead  cube {'' if r.cube_xy is None else np.round(r.cube_xy, 3)}"
                                    f"  tray {'' if r.tray_xy is None else np.round(r.tray_xy, 3)}"
                                    f"  {r.ms:.0f} ms",)):
                cv2.putText(t, ln, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(t, ln, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            imgs.append(cv2.resize(t, (int(t.shape[1] * 480 / t.shape[0]), 480)))
        if wr is not None:
            w = wr.copy()
            for i, ln in enumerate(lines):
                cv2.putText(w, ln, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(w, ln, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            imgs.append(cv2.resize(w, (int(w.shape[1] * 480 / w.shape[0]), 480)))
        if r.points is not None:
            imgs.append(self.topv.panel(r, 480))
        return np.hstack(imgs) if imgs else None

    def close(self):
        try:
            self.topth.stop()
        except Exception:
            pass
        try:
            self.wth.stop()
        except Exception:
            pass
        for c in (self.top_cam, self.wr_cam):
            try:
                c.close()
            except Exception:
                pass
