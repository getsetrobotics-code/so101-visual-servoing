#!/usr/bin/env python3
"""Hand-eye (eye-to-hand) calibration: camera pose in the robot base frame, no markers on the table.

The follower's torque is switched OFF and you move it by hand. For each point:
  1. put the gripper somewhere in view, let go / hold it still
  2. SPACE in the image window -> joints are averaged, the FK position of the marker point
     (robot.marker_offset_m on the gripper, default the TCP) is recorded and the frame frozen
  3. click the marker point in the frozen image (or ENTER to accept the auto-detected sticker)
Keys:  SPACE capture | ENTER accept auto-detection | ESC cancel this capture | u undo | s solve+save | q quit
Needs >= 8 points spread over the table at >= 2 heights (e.g. ~2 cm and ~10 cm above the table).
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from pbvs.camera import Camera
from pbvs.common import CameraModel, inv_T, load_config, make_T, save_yaml
from pbvs.kinematics import Kinematics
from pbvs.perception import hsv_mask, largest_blob
from pbvs.robot import Arm


def solve(obj, img, K, dist):
    obj, img = np.asarray(obj, np.float64), np.asarray(img, np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, dist, iterationsCount=500, reprojectionError=8.0,
                                             confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 6:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        inl = np.arange(len(obj)).reshape(-1, 1)
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    R, _ = cv2.Rodrigues(rvec)
    T_cam_base = make_T(R, tvec.ravel())
    return inv_T(T_cam_base), err, inl, proj.reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--sticker", action="store_true", help="auto-detect the colour sticker (gripper_marker.hsv_*)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cc = cfg.calibration

    cam = Camera(cfg)
    model = CameraModel.load(cfg, need_extrinsics=False, frame_size=cam.size)
    kin = Kinematics(cfg, joint_margin_deg=0.0)
    arm = Arm(cfg, "read").connect()
    te = arm.bus.sync_read("Torque_Enable", normalize=False)
    print(f"\nTorque_Enable now: {te}")
    print("The follower torque will be switched OFF so you can move it by hand.")
    print(">>> Hold the arm (it will go limp), then type  off  and ENTER  (anything else aborts): ", end="", flush=True)
    if input().strip().lower() != "off":
        print("aborted, nothing written")
        arm.disconnect()
        cam.close()
        return 1
    arm.torque_off()
    print("torque OFF - move the arm by hand.\n")

    pts3d, pts2d = [], []
    T_est = None
    click = {"uv": None}
    win = "extrinsics (SPACE capture | click/ENTER | ESC cancel | u undo | s solve | q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda ev, x, y, fl, p: click.update(uv=(x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    idx = -1
    result = None
    try:
        while True:
            f = cam.wait_new(idx)
            if f is None:
                continue
            idx = f.idx
            q = arm.read()
            P = kin.marker_point(q[:5])
            vis = f.bgr.copy()
            for i, (p3, p2) in enumerate(zip(pts3d, pts2d)):
                cv2.circle(vis, tuple(np.int32(p2)), 5, (0, 255, 0), 2)
                cv2.putText(vis, str(i + 1), tuple(np.int32(p2) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            if T_est is not None:
                model.T_base_cam = T_est
                uv = model.project(P)[0]
                cv2.drawMarker(vis, tuple(uv.astype(int)), (0, 165, 255), cv2.MARKER_CROSS, 22, 2)
                for p3 in pts3d:
                    cv2.circle(vis, tuple(model.project(p3)[0].astype(int)), 3, (0, 0, 255), -1)
            zs = [p[2] for p in pts3d]
            spread = (max(zs) - min(zs)) if zs else 0
            info = [f"points {len(pts3d)} (need {cc['extrinsic_min_points']}), height spread {spread * 100:.1f} cm "
                    f"(need {cc['extrinsic_min_height_spread_m'] * 100:.0f})",
                    f"marker FK  x {P[0]:.3f}  y {P[1]:.3f}  z {P[2]:.3f} m"]
            if T_est is not None:
                info.append("orange cross = live FK projection with the current estimate")
            for i, ln in enumerate(info):
                cv2.putText(vis, ln, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(vis, ln, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("u") and pts3d:
                pts3d.pop()
                pts2d.pop()
                print(f"undo -> {len(pts3d)} points")
            if k == ord(" "):
                qa, jitter = arm.read_avg(10)
                if jitter > 0.5:
                    print(f"arm was moving ({jitter:.2f} deg) - hold it still and press SPACE again")
                    continue
                P = kin.marker_point(qa[:5])
                frozen = f.bgr.copy()
                auto = None
                if a.sticker:
                    g = cfg.gripper_marker
                    near = model.project(P)[0] if T_est is not None else None
                    blob = largest_blob(hsv_mask(frozen, g["hsv_lo"], g["hsv_hi"]), near=near,
                                        max_dist=g["search_radius_px"] * 2 if near is not None else None)
                    if blob is not None and blob.sum() > 15:
                        M = cv2.moments(blob)
                        auto = (M["m10"] / M["m00"], M["m01"] / M["m00"])
                click["uv"] = None
                print("click the marker point (ENTER = accept auto, ESC = cancel)")
                while True:
                    v2 = frozen.copy()
                    if auto is not None:
                        cv2.drawMarker(v2, tuple(np.int32(auto)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
                    if T_est is not None:
                        cv2.drawMarker(v2, tuple(model.project(P)[0].astype(int)), (0, 165, 255), cv2.MARKER_CROSS, 22, 1)
                    cv2.putText(v2, "FROZEN - click the marker point", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imshow(win, v2)
                    kk = cv2.waitKey(20) & 0xFF
                    if click["uv"] is not None:
                        uv = click["uv"]
                        break
                    if kk in (13, 10) and auto is not None:
                        uv = auto
                        break
                    if kk == 27:
                        uv = None
                        break
                if uv is None:
                    print("capture cancelled")
                    continue
                pts3d.append(P.copy())
                pts2d.append(np.array(uv, float))
                print(f"point {len(pts3d)}: FK {np.round(P, 4)} m  pixel {np.round(uv, 1)}")
                if len(pts3d) >= 6:
                    try:
                        T_est, err, inl, _ = solve(pts3d, pts2d, model.K, model.dist)
                        print(f"  running estimate: mean error {err.mean():.2f} px, max {err.max():.2f} px")
                    except cv2.error as e:
                        print(f"  (no estimate yet: {e})")
            if k == ord("s"):
                if len(pts3d) < cc["extrinsic_min_points"]:
                    print(f"need {cc['extrinsic_min_points']} points")
                    continue
                if spread < cc["extrinsic_min_height_spread_m"]:
                    print(f"need points at 2 heights (spread {spread * 100:.1f} cm < "
                          f"{cc['extrinsic_min_height_spread_m'] * 100:.0f} cm)")
                    continue
                T, err, inl, proj = solve(pts3d, pts2d, model.K, model.dist)
                outl = sorted(set(range(len(pts3d))) - set(inl.tolist()))
                rms = float(np.sqrt(np.mean(err[inl] ** 2)))
                print(f"\nreprojection error (inliers): RMS {rms:.2f} px, mean {err[inl].mean():.2f}, max {err[inl].max():.2f}")
                for i, e in enumerate(err):
                    print(f"  point {i + 1:2d}: {e:5.2f} px{'   OUTLIER' if i in outl else ''}")
                cpos = T[:3, 3]
                print(f"camera position in base frame: x {cpos[0]:.3f} y {cpos[1]:.3f} z {cpos[2]:.3f} m "
                      f"(check with a tape measure!)")
                if rms > cc["extrinsic_warn_px"]:
                    print(f"WARNING: error > {cc['extrinsic_warn_px']} px. Usual causes: clicked a different point "
                          "than marker_offset_m, wrong LeRobot calibration (FK), bad intrinsics, arm flexing.")
                v3 = f.bgr.copy()
                for i, (p2, pr) in enumerate(zip(pts2d, proj)):
                    col = (0, 0, 255) if i in outl else (0, 255, 0)
                    cv2.circle(v3, tuple(np.int32(p2)), 6, col, 2)
                    cv2.drawMarker(v3, tuple(np.int32(pr)), (0, 165, 255), cv2.MARKER_CROSS, 14, 2)
                    cv2.line(v3, tuple(np.int32(p2)), tuple(np.int32(pr)), (0, 255, 255), 1)
                cv2.putText(v3, f"RMS {rms:.2f} px  (circles = clicked, crosses = re-projected FK)  any key",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow(win, v3)
                cv2.waitKey(0)
                result = dict(T_base_cam=T.tolist(), rms_px=rms, mean_px=float(err[inl].mean()),
                              max_px=float(err[inl].max()), n_points=len(pts3d), outliers=outl,
                              points_base_m=[p.tolist() for p in pts3d], points_px=[p.tolist() for p in pts2d],
                              marker_offset_m=list(cfg.robot["marker_offset_m"]), robot_id=cfg.robot["id"])
                p = save_yaml(cc["extrinsics"], result)
                print(f"saved {p}")
                break
    finally:
        print("\nThe arm is still LIMP (torque off). Rest it on the table.")
        arm.disconnect()
        cam.close()
        cv2.destroyAllWindows()
    return 0 if result else 1


if __name__ == "__main__":
    sys.exit(main())
