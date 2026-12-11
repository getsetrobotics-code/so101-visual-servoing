#!/usr/bin/env python3
"""Camera intrinsics from a printed checkerboard.

  SPACE  capture the current view (only when the board is found)
  c      calibrate + save (needs calibration.min_views views)
  u      undo last capture
  q/ESC  quit

Move the board over the WHOLE image (corners and edges too) and tilt it ~30-45 deg in different
directions; also hold it flat on the table where the cube will be. 15-25 views is plenty.
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from pbvs.camera import Camera
from pbvs.common import load_config, save_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--cols", type=int, help="inner corners along the long side")
    ap.add_argument("--rows", type=int, help="inner corners along the short side")
    ap.add_argument("--square-mm", type=float)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cc = cfg.calibration
    cols, rows = a.cols or cc["board_cols"], a.rows or cc["board_rows"]
    sq = (a.square_mm or cc["board_square_mm"]) / 1000.0
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

    cam = Camera(cfg)
    w, h = cam.size
    print(f"camera {w}x{h}; board {cols}x{rows} inner corners, {sq * 1000:.1f} mm squares")
    obj_pts, img_pts, thumbs = [], [], []
    cover = np.zeros((h, w), np.uint8)
    idx = -1
    win = "intrinsics (SPACE capture, c calibrate, u undo, q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        f = cam.wait_new(idx)
        if f is None:
            continue
        idx = f.idx
        gray = cv2.cvtColor(f.bgr, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        vis = f.bgr.copy()
        vis[cover > 0] = (0.6 * vis[cover > 0] + [0, 60, 0]).astype(np.uint8)
        if ok:
            cv2.drawChessboardCorners(vis, (cols, rows), corners, ok)
        cv2.putText(vis, f"views {len(img_pts)}/{cc['min_views']}  board {'FOUND' if ok else 'not found'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if ok else (0, 0, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break
        if k == ord(" ") and ok:
            obj_pts.append(objp.copy())
            img_pts.append(corners.reshape(-1, 1, 2))
            cv2.fillConvexPoly(cover, cv2.convexHull(corners.reshape(-1, 2).astype(np.int32)), 1)
            print(f"captured view {len(img_pts)}  (image coverage {cover.mean() * 100:.0f} %)")
        if k == ord("u") and img_pts:
            obj_pts.pop()
            img_pts.pop()
            cover[:] = 0
            for c in img_pts:
                cv2.fillConvexPoly(cover, cv2.convexHull(c.reshape(-1, 2).astype(np.int32)), 1)
            print(f"undo -> {len(img_pts)} views")
        if k == ord("c"):
            if len(img_pts) < cc["min_views"]:
                print(f"need {cc['min_views']} views, have {len(img_pts)}")
                continue
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None)
            per = []
            for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
                p, _ = cv2.projectPoints(o, r, t, K, dist)
                per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, 1)))))
            print(f"\nRMS reprojection error: {rms:.3f} px   (good < 0.5, OK < 1.0)")
            print("per view:", " ".join(f"{e:.2f}" for e in per))
            worst = int(np.argmax(per))
            if per[worst] > 2 * np.median(per) and per[worst] > 0.8:
                print(f"view {worst + 1} is an outlier ({per[worst]:.2f} px) - consider undoing/recapturing")
            print(f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}; dist {np.round(dist.ravel(), 4)}")
            print(f"image coverage {cover.mean() * 100:.0f} % (aim for > 60 %)")
            p = save_yaml(cc["intrinsics"], dict(width=w, height=h, K=K.tolist(), dist=dist.ravel().tolist(),
                                                  rms_px=float(rms), per_view_px=per, n_views=len(img_pts),
                                                  board=dict(cols=cols, rows=rows, square_m=sq)))
            print(f"saved {p}")
            if rms > 1.0:
                print("WARNING: RMS > 1 px - check the square size, board flatness and focus; recapture.")
            break
    cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
