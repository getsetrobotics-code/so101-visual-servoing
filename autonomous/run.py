#!/usr/bin/env python3
"""Fully autonomous two-camera visual servoing pick-and-place for the SO-101 (no manual calibration).

  python autonomous/run.py --setup     one-off (and after moving a camera): the robot learns the cameras,
                                       table and gripper using the cube (about 3-4 minutes)
  python autonomous/run.py --watch     cameras + detections only, arm read-only (no motion)
  python autonomous/run.py --run       pick the cube wherever it is, put it in the tray, keep watching
                                       (move the cube at any time - it follows)

Top camera (F450): finds the cube and tray, coarse x, y (homography learned in --setup), watches for moves.
Wrist camera (Ausha): final alignment over the cube (image-based, Jacobian learned in --setup).
E-STOP: SPACE / ESC / q in the terminal or the window -> the arm holds; then h = home, c = continue, x = exit.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time

import cv2
import numpy as np

from core import (LOGS, EStopHold, Mover, load_cfg, load_setup, load_table, natural_yaw, open_cameras,
                  side_by_side)
from pbvs.common import nearest_equivalent, now, topdown_R
from pbvs.controller import PBVS
from pbvs.kinematics import Kinematics
from pbvs.objectmodel import ObjectModel
from pbvs.robot import Arm
from pbvs.safety import KeyboardEStop, Safety, move_joints, safe_home
from setup_auto import obj_center_from_tcp, run_setup
from vision import TopThread, TopVision, WristThread, WristVision, wrap90

# the point-cloud mode (../pointcloud/run.py) swaps these for its own classes
TOP_VISION, TOP_THREAD = TopVision, TopThread


class Runtime:
    def __init__(self, cfg, args, need_arm_control: bool):
        self.cfg, self.args = cfg, args
        self.setup = load_setup()
        if self.setup is None:
            raise SystemExit("no autonomous/state/setup.yaml - run  python autonomous/run.py --setup  first")
        self.table = load_table(cfg)
        self.kin = Kinematics(cfg)
        self.obj = ObjectModel(cfg)
        print("[auto]", self.obj.describe())
        self.top_cam, self.wr_cam = open_cameras(cfg)
        print("[auto] loading OWLv2 ...")
        self.topv = TOP_VISION(cfg, self.setup)
        self.topv.q_getter = lambda: self.q
        self.wv = WristVision(cfg.wrist_camera, self.setup)
        self.topth = TOP_THREAD(self.topv, self.top_cam)
        self.on_save = None
        self.wth = WristThread(self.wv, self.wr_cam)
        s = self.setup
        self.J = np.array(s["wrist_J"], float)
        self.Jinv = np.linalg.pinv(self.J)
        self.w_target = np.array(s["wrist_target_px"], float)
        self.w_angle = float(s["wrist_target_angle"])
        self.yaw_k = float(s["wrist_yaw_k"]) if abs(float(s["wrist_yaw_k"])) >= 0.5 else -1.0
        self.empty_below = max(4.0, 0.5 * float(s["gripper_hold"]))
        self.state = "WATCH"
        self.q = None
        self.gui = not args.no_gui
        self.last_view = 0.0
        self.estop = None

    # ------------------------------------------------------------------ view
    def view(self, extra=()):
        if now() - self.last_view < 1 / 12:
            return
        self.last_view = now()
        tr, tf = self.topth.latest, self.topth.frame
        wr, wf = self.wth.latest, self.wth.frame
        timg = tf.bgr.copy() if tf is not None else None
        if timg is not None:
            if tr.cube_box is not None:
                x1, y1, x2, y2 = tr.cube_box.astype(int)
                cv2.rectangle(timg, (x1, y1), (x2, y2), (0, 255, 0), 3)
            if tr.tray_box is not None:
                x1, y1, x2, y2 = tr.tray_box.astype(int)
                cv2.rectangle(timg, (x1, y1), (x2, y2), (255, 0, 255), 3)
            if self.q is not None:
                p = self.kin.fk(self.q[:5])[:3, 3]
                px = self.topv.to_px(p[:2])
                if px is not None and np.all(np.abs(px) < 5000):
                    cv2.circle(timg, tuple(px.astype(int)), 9, (255, 255, 255), 2)
        wimg = wf.bgr.copy() if wf is not None else None
        if wimg is not None:
            t = tuple(self.w_target.astype(int))
            cv2.drawMarker(wimg, t, (0, 165, 255), cv2.MARKER_CROSS, 28, 2)
            if wr.px is not None:
                cv2.circle(wimg, tuple(wr.px.astype(int)), 7, (0, 255, 0), 2)
                cv2.line(wimg, t, tuple(wr.px.astype(int)), (0, 255, 255), 1)
        tl = [f"{self.state}", f"cube {np.round(tr.cube_xy, 3) if tr.cube_xy is not None else '-'}"
              f"  tray {np.round(self.topth.tray_xy, 3) if self.topth.tray_xy is not None else '-'}"] + list(extra)
        wl = ["wrist", f"err {np.round(wr.px - self.w_target, 0) if wr.px is not None else '-'}",
              "SPACE/ESC/q = E-STOP"]
        img = side_by_side(timg, wimg, tl, wl)
        if hasattr(self.topv, "panel"):
            img = np.hstack([img, self.topv.panel(tr, img.shape[0])])
        if self.gui:
            cv2.imshow("autonomous", img)
            k = cv2.waitKey(1) & 0xFF
            if k != 255 and self.estop is not None:
                self.estop.key(chr(k))
            return k
        cv2.imwrite(str(LOGS / "live.jpg"), img)

    def top_cube(self, max_age=1.5):
        r = self.topth.latest
        if r.cube_xy is None or time.monotonic() - r.t > max_age:
            return None
        return r.cube_xy

    def close(self):
        self.topth.stop()
        self.wth.stop()
        self.top_cam.close()
        self.wr_cam.close()
        cv2.destroyAllWindows()


# ============================================================================ watch (no motion)
def watch(cfg, args):
    rt = Runtime(cfg, args, False)
    arm = None
    try:
        arm = Arm(cfg, "read").connect()
    except Exception as e:
        print(f"[watch] arm not read ({e})")
    LOGS.mkdir(parents=True, exist_ok=True)
    print("[watch] q to quit. Green = cube, magenta = tray, white circle = gripper (top view), "
          "orange cross = wrist target")
    t_print = 0.0
    try:
        while True:
            if arm is not None:
                rt.q = arm.read()
            k = rt.view()
            if now() - t_print > 1.5:
                t_print = now()
                tr, wr = rt.topth.latest, rt.wth.latest
                print(f"top: cube {np.round(tr.cube_xy, 3) if tr.cube_xy is not None else '-'} score {tr.cube_score:.2f}"
                      f" | tray {np.round(rt.topth.tray_xy, 3) if rt.topth.tray_xy is not None else '-'} | "
                      f"wrist: {np.round(wr.px, 0) if wr.px is not None else '-'} | top {tr.ms:.0f} ms", flush=True)
            if k in (27, ord("q")):
                break
            if k == ord("s") and rt.on_save is not None:
                rt.on_save()
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        rt.close()
        if arm:
            arm.disconnect()


# ============================================================================ run
def run(cfg, args):
    rt = Runtime(cfg, args, True)
    a, c, r = cfg.auto, cfg.control, cfg.robot
    kin, obj, table = rt.kin, rt.obj, rt.table
    safety = Safety(cfg, kin, table.points[0][2] if table.points else 0.0)
    safety.table = table
    tilt = c["max_tilt_deg"]
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"auto_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    logf = open(log_path, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "state", "tcp_x", "tcp_y", "tcp_z", "tcp_yaw", "tgt_x", "tgt_y", "tgt_z", "e_mm",
                  "wrist_ex", "wrist_ey", "wrist_eang", "top_x", "top_y", "grip", "note"])

    def L(state, info=None, tgt=None, we=None, note=""):
        p, yaw = mv.tcp()
        tc = rt.top_cube()
        log.writerow([f"{time.time():.3f}", state, *np.round(p, 4), round(math.degrees(yaw), 1),
                      *(np.round(tgt, 4) if tgt is not None else ["", "", ""]),
                      round(info["e_pos"] * 1000, 1) if info else "",
                      *(np.round(we, 1) if we is not None else ["", "", ""]),
                      *(np.round(tc, 4) if tc is not None else ["", ""]), round(float(mv.q[5]), 1), note])

    print("\n=== AUTONOMOUS RUN ===  put the cube anywhere on the table, the tray on the table.")
    print("Move the cube whenever you like - the arm follows. SPACE / ESC / q = E-STOP (hold).")
    if input("Type  go  + ENTER to switch torque on: ").strip().lower() != "go":
        rt.close()
        return 1
    estop = KeyboardEStop()
    rt.estop = estop
    arm = Arm(cfg, "control")
    placed = 0
    try:
        arm.connect()
        pbvs = PBVS(cfg, kin, safety)

        def viewer():
            rt.q = mv.q
            rt.view([f"placed {placed}"])

        mv = Mover(cfg, arm, kin, safety, estop, pbvs, viewer)
        sp = cfg.safety["home_speed_dps"] * 1.5

        def to_search():
            move_joints(arm, safety, estop, np.r_[r["search_q_deg"], r["search_gripper"]], sp)
            mv.grip = r["search_gripper"]
            mv.sync()

        def hover_z(xy):
            return table(xy) + obj.height + a["hover_above_m"]

        def joint_to(p, yaw, grip):
            q, res, tl = kin.ik_topdown(arm.read()[:5], p, yaw, max_tilt_deg=tilt["LIFT"])
            if res > 0.006:
                return False
            if not move_joints(arm, safety, estop, np.r_[q, grip], cfg.safety["max_joint_speed_dps"] / 2):
                raise EStopHold(estop.reason)
            mv.grip = grip
            mv.sync()
            return True

        blocked = [np.array(b, float) for b in rt.setup.get("blocked_xy", [])]

        def in_box(xy):
            s = cfg.safety
            if any(np.linalg.norm(np.asarray(xy) - b) < 0.05 for b in blocked):
                return False  # setup found something in the way there
            return s["x_range"][0] <= xy[0] <= s["x_range"][1] and s["y_range"][0] <= xy[1] <= s["y_range"][1]

        to_search()
        rt.state = "WATCH"
        cube_xy = None
        misses = 0
        while True:
            try:
                st = rt.state
                # ------------------------------------------------ WATCH: arm folded, top camera looks
                if st == "WATCH":
                    hist, t0, last_idx = [], now(), -1
                    while True:
                        mv.idle()
                        tr = rt.topth.latest
                        if tr.frame_idx != last_idx:
                            last_idx = tr.frame_idx
                            if tr.cube_xy is not None and in_box(tr.cube_xy):
                                hist = (hist + [tr.cube_xy])[-a["top_stable_n"]:]
                            else:
                                hist = []
                        if (len(hist) == a["top_stable_n"] and np.ptp(np.array(hist), axis=0).max() < 0.015
                                and rt.topth.tray_xy is not None):
                            cube_xy = np.median(hist, axis=0)
                            break
                        if now() - t0 > 5 and int(now() - t0) % 10 == 0:
                            print("[watch] waiting for a cube in the workspace (and the tray) ...", flush=True)
                            time.sleep(1.0)
                        time.sleep(0.03)
                    print(f"[{time.strftime('%H:%M:%S')}] cube at {np.round(cube_xy, 3)}, tray at "
                          f"{np.round(rt.topth.tray_xy, 3)}", flush=True)
                    misses = 0
                    rt.state = "APPROACH"

                # ------------------------------------------------ APPROACH: hover over the top-camera estimate
                elif st == "APPROACH":
                    yaw = natural_yaw(cube_xy)
                    gy = getattr(rt.topth.latest, "grasp_yaw", None)
                    if gy is not None and rt.top_cube() is not None and np.linalg.norm(rt.top_cube() - cube_xy) < 0.03:
                        yaw = nearest_equivalent(gy, yaw, math.pi / 2 if obj.sym_deg <= 90 else math.pi)
                    p = np.r_[obj.tcp_xy(cube_xy, yaw), hover_z(cube_xy)]
                    if not joint_to(p, yaw, r["gripper_open"]):
                        print(f"[approach] {np.round(cube_xy, 3)} is out of reach - waiting for it to move")
                        to_search()
                        time.sleep(2)
                        rt.state = "WATCH"
                        continue
                    L("APPROACH", tgt=p)
                    rt.state = "ALIGN"

                # ------------------------------------------------ ALIGN: wrist-camera servo at hover height
                elif st == "ALIGN":
                    t_seen, t_start, ok_since = now(), now(), None
                    nxt = None
                    while nxt is None:
                        ts = now()
                        p, yaw = mv.tcp()
                        zh = hover_z(p[:2])
                        w = rt.wth.fresh(0.4)
                        tc = rt.top_cube()
                        here = obj_center_from_tcp(obj, p[:2], yaw)
                        if (tc is not None and np.linalg.norm(tc - here) > a["moved_m"]
                                and np.linalg.norm(tc - p[:2]) > a["near_gripper_m"] and in_box(tc)):
                            print(f"[align] top camera: cube moved to {np.round(tc, 3)}", flush=True)
                            cube_xy, nxt = tc, "APPROACH"
                            break
                        if w is not None:
                            t_seen = now()
                            e = w.px - rt.w_target
                            d_tool = -a["align_gain"] * (rt.Jinv @ e)
                            R = topdown_R(yaw)
                            d = R[:, 0] * d_tool[0] + R[:, 1] * d_tool[1]
                            n = np.linalg.norm(d)
                            if n > 0.03:
                                d *= 0.03 / n
                            e_ang = wrap90(w.angle - rt.w_angle)
                            yaw_t = yaw - math.radians(e_ang / rt.yaw_k) * 0.6 if abs(rt.yaw_k) > 0.3 else yaw
                            tgt = np.r_[p[:2] + d[:2], zh]
                            info = mv.tick(tgt, yaw_t, 0.03, tilt["ALIGN"], r["gripper_open"])
                            L("ALIGN", info, tgt, np.r_[e, e_ang])
                            if np.linalg.norm(e) < a["align_tol_px"] and abs(e_ang) < a["align_yaw_tol_deg"]:
                                ok_since = ok_since or now()
                                if now() - ok_since > a["align_settle_s"]:
                                    nxt = "DESCEND"
                            else:
                                ok_since = None
                        else:
                            ok_since = None
                            lost = now() - t_seen
                            if lost > a["lost_wrist_s"] and tc is not None and in_box(tc):
                                # wrist lost it: go back over where the top camera sees it
                                yaw_n = natural_yaw(tc)
                                tgt = np.r_[obj.tcp_xy(tc, yaw_n), hover_z(tc)]
                                info = mv.tick(tgt, yaw_n, 0.04, tilt["LIFT"], r["gripper_open"])
                                L("ALIGN", info, tgt, note="wrist lost, following top camera")
                            else:
                                info = mv.tick(np.r_[p[:2], zh], yaw, 0.03, tilt["ALIGN"], r["gripper_open"])
                            if lost > a["lost_all_s"]:
                                print("[align] cube not seen - back to watching", flush=True)
                                nxt = "WATCH_FROM_ARM"
                        if now() - t_start > 30:
                            nxt = "WATCH_FROM_ARM"
                        time.sleep(max(0.0, mv.dt - (now() - ts)))
                    if nxt == "WATCH_FROM_ARM":
                        to_search()
                        nxt = "WATCH"
                    rt.state = nxt

                # ------------------------------------------------ DESCEND straight down, watching for a move
                elif st == "DESCEND":
                    p, yaw = mv.tcp()
                    g_xy = p[:2].copy()
                    here = obj_center_from_tcp(obj, g_xy, yaw)
                    moved = {"n": 0, "idx": -1}

                    def check(info):
                        tr = rt.topth.latest
                        if tr.frame_idx == moved["idx"] or tr.cube_xy is None:
                            return None
                        moved["idx"] = tr.frame_idx
                        far = (np.linalg.norm(tr.cube_xy - here) > a["moved_m"]
                               and np.linalg.norm(tr.cube_xy - mv.tcp()[0][:2]) > a["near_gripper_m"])
                        moved["n"] = moved["n"] + 1 if far else 0
                        return "moved" if moved["n"] >= 2 else None

                    z_rel = obj.grasp_z_rel
                    lr = rt.topth.latest
                    top_h = getattr(lr, "cube_top_h", None)
                    if (top_h is not None and lr.cube_xy is not None and np.linalg.norm(lr.cube_xy - here) < 0.03
                            and abs(top_h - obj.height) > a.get("cloud_height_trust_m", 0.008)):
                        # the cloud says the object is not as tall as the CAD: grasp by the measured height
                        z_rel = top_h - min(top_h * cfg.objects.get("grasp_height_frac", 0.5),
                                            cfg.objects.get("max_grasp_depth_m", 0.03))
                        print(f"[descend] point cloud height {top_h * 1000:.0f} mm vs CAD {obj.height * 1000:.0f} mm "
                              f"- grasping at {z_rel * 1000:.0f} mm", flush=True)
                    tgt = np.r_[g_xy, table(here) + z_rel + c.get("grasp_z_offset_m", 0.0)]
                    res = mv.go(tgt, yaw, vmax=a["descend_v_max"], tilt=tilt["DESCEND"], tol=0.004, timeout=10,
                                grip=r["gripper_open"], check=check)
                    L("DESCEND", mv.last_info, tgt, note=res)
                    if res == "moved":
                        print("[descend] cube moved - going back up", flush=True)
                        mv.go(np.r_[g_xy, hover_z(g_xy)], yaw, vmax=0.04, tol=0.01, timeout=6)
                        cube_xy = rt.top_cube() if rt.top_cube() is not None else cube_xy
                        rt.state = "APPROACH"
                    elif res in ("ok", "timeout"):
                        rt.state = "GRASP"
                    else:
                        mv.go(np.r_[g_xy, hover_z(g_xy)], yaw, vmax=0.04, tol=0.01, timeout=6)
                        rt.state = "ALIGN"

                # ------------------------------------------------ GRASP
                elif st == "GRASP":
                    g = mv.gripper(r["gripper_closed"], 0.8)
                    p, yaw = mv.tcp()
                    L("GRASP", note=f"gripper {g:.1f}")
                    if g < rt.empty_below:
                        misses += 1
                        print(f"[grasp] missed (gripper {g:.1f}) - #{misses}", flush=True)
                        mv.gripper(r["gripper_open"], 0.5, stop_on_current=False)
                        mv.go(np.r_[p[:2], hover_z(p[:2])], yaw, vmax=0.04, tol=0.008, timeout=6)
                        if misses >= a["max_misses"]:
                            to_search()
                            rt.state = "WATCH"
                        else:
                            rt.state = "ALIGN"
                        continue
                    rt.state = "LIFT"

                # ------------------------------------------------ LIFT
                elif st == "LIFT":
                    p, yaw = mv.tcp()
                    mv.go(np.r_[p[:2], hover_z(p[:2]) + 0.01], yaw, vmax=0.04, tilt=tilt["LIFT"], tol=0.01,
                          timeout=6, yaw_tol_deg=90)
                    g = float(arm.read()[5])
                    if g < rt.empty_below:
                        print(f"[lift] cube slipped (gripper {g:.1f})", flush=True)
                        mv.gripper(r["gripper_open"], 0.4, stop_on_current=False)
                        rt.state = "ALIGN"
                        continue
                    rt.state = "TRANSPORT"

                # ------------------------------------------------ TRANSPORT / PLACE / RELEASE / RETREAT
                elif st == "TRANSPORT":
                    t0 = now()
                    while rt.topth.tray_xy is None and now() - t0 < 10:
                        mv.tick(mv.tcp()[0], mv.tcp()[1], 0.02, tilt["LIFT"])
                        time.sleep(mv.dt)
                    if rt.topth.tray_xy is None:
                        estop.trigger("tray not visible - holding the cube")
                        continue
                    tray = rt.topth.tray_xy.copy()
                    rim = getattr(rt.topth, "tray_rim_h", None)
                    rim = float(np.clip(rim, 0.005, 0.08)) if rim is not None else cfg.objects["tray_height_m"]
                    p, yaw = mv.tcp()
                    txy = obj.tcp_xy(tray, yaw)
                    base_z = table(tray) + rim + obj.grasp_z_rel  # TCP height with the cube bottom on the rim
                    print(f"[place] tray at {np.round(tray, 3)}, rim {rim * 1000:.0f} mm above the table", flush=True)
                    # carry over the tray: try a comfortable clearance, lower if the arm cannot reach it
                    res = "unreachable"
                    for clear in (a["transit_above_m"], 0.03, 0.02):
                        res = mv.go(np.r_[txy, base_z + clear], yaw, tilt=tilt["PRE_PLACE"], tol=0.008, timeout=12,
                                    yaw_tol_deg=20)
                        L("TRANSPORT", mv.last_info, np.r_[txy, base_z + clear], note=f"{res} clear {clear}")
                        if res == "ok":
                            break
                    # lower to just above the rim; release ONLY if really there
                    res2 = "unreachable"
                    for drop in (cfg.perception["drop_height_m"], 0.015, 0.008):
                        res2 = mv.go(np.r_[txy, base_z + drop], yaw, vmax=0.03, tilt=tilt["DESCEND_PLACE"], tol=0.006,
                                     timeout=8, yaw_tol_deg=20)
                        L("PLACE", mv.last_info, np.r_[txy, base_z + drop], note=f"{res2} drop {drop}")
                        if res2 == "ok":
                            break
                    pnow = mv.tcp()[0]
                    off = float(np.linalg.norm(pnow[:2] - txy))
                    if res2 != "ok" and off > 0.015:
                        estop.trigger(f"cannot get over the tray (off by {off * 1000:.0f} mm) - holding the cube")
                        continue
                    mv.gripper(r["gripper_open"], 0.6, stop_on_current=False)
                    p, yaw = mv.tcp()
                    mv.go(p + [0, 0, 0.05], yaw, tilt=tilt["RETREAT"], tol=0.015, timeout=5, yaw_tol_deg=90)
                    placed += 1
                    print(f"[{time.strftime('%H:%M:%S')}] placed #{placed} in the tray", flush=True)
                    to_search()
                    rt.state = "WATCH"

            except EStopHold as e:
                print(f"\n[E-STOP] {e} - holding.  h = safe-home + exit, c = continue, x = exit (torque stays on)")
                while True:
                    k = estop.pop_key()
                    if rt.gui:
                        kk = cv2.waitKey(50) & 0xFF
                        if kk != 255:
                            k = chr(kk)
                    else:
                        time.sleep(0.05)
                    if k in ("h", "c", "x"):
                        break
                estop.reset()
                if k == "h":
                    safe_home(arm, kin, safety, estop, cfg)
                    return 0
                if k == "x":
                    return 0
                mv.sync()
                mv.gripper(r["gripper_open"], 0.5, stop_on_current=False)
                to_search()
                rt.state = "WATCH"
    except KeyboardInterrupt:
        print("\n[ctrl-c] holding, then safe-home")
        try:
            arm.hold()
            estop.reset()
            safe_home(arm, kin, safety, estop, cfg)
        except Exception as e:
            print(f"safe-home failed: {e}")
    finally:
        logf.close()
        estop.close()
        rt.close()
        if arm.connected:
            rel = input("Release torque? The arm must be resting/supported. [y/N]: ").strip().lower() == "y"
            arm.disconnect(release_torque=rel)
        print(f"log: {log_path}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--setup", action="store_true")
    g.add_argument("--watch", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    from core import single_instance
    single_instance("autonomous " + ("setup" if args.setup else "watch" if args.watch else "run"))
    if args.setup:
        return run_setup(cfg, args)
    if args.watch:
        return watch(cfg, args)
    return run(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
