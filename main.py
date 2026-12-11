#!/usr/bin/env python3
"""so101_pbvs - marker-free closed-loop PBVS pick-and-place on a real SO-101 with one fixed camera.

  python main.py --calibrate [intrinsics|extrinsics|table|all]
  python main.py --dry-run            camera + perception + planned targets, arm READ-ONLY (no writes)
  python main.py --hover              validation: hover 1 cm above the cube, 5 spots
  python main.py --run [--record user/name]
Options: --use-depth (RealSense only), --no-gui (writes logs/live.jpg instead of a window), --config
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time

import cv2
import numpy as np

from pbvs.common import ROOT, CameraModel, load_config, now, resolve, table_z


def make_viewer(cfg, cam_model, perception, kin, gui, estop=None):
    win = "so101_pbvs"
    last = {"t": 0.0}
    if gui:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def view(res, q, targets, lines, frame_bgr=None):
        if now() - last["t"] < 1 / 15:
            return
        last["t"] = now()
        bgr = frame_bgr if frame_bgr is not None else (view.pth.frame.bgr if view.pth and view.pth.frame else None)
        if bgr is None:
            return
        from pbvs.viz import overlay

        img = overlay(bgr, cam_model, perception, res, kin, q, targets, lines)
        if gui:
            cv2.imshow(win, img)
            k = cv2.waitKey(1) & 0xFF
            if k != 255 and estop is not None:
                estop.key(chr(k))
            return k
        cv2.imwrite(str(resolve(cfg.logging["dir"]) / "live.jpg"), img)

    view.pth = None
    return view


def setup_perception(cfg, args, kin, need_arm_q=True):
    from pbvs.camera import Camera
    from pbvs.perception import Perception

    cam = Camera(cfg, use_depth=args.use_depth)
    model = CameraModel.load(cfg, need_extrinsics=True, frame_size=cam.size)
    tz = table_z(cfg)
    perc = Perception(cfg, model, tz, kin, use_depth=args.use_depth)
    return cam, model, tz, perc


# ============================================================================ dry run
def dry_run(cfg, args):
    from pbvs.kinematics import Kinematics
    from pbvs.perception import PerceptionThread
    from pbvs.robot import Arm

    kin = Kinematics(cfg)
    arm = None
    try:
        arm = Arm(cfg, "read").connect()
        print("[dry-run] arm connected READ-ONLY (nothing is written to the servos)")
    except Exception as e:
        print(f"[dry-run] arm not available ({e}); perception only")
    cam, model, tz, perc = setup_perception(cfg, args, kin)
    state = {"q": None}

    def q_get():
        if arm is None:
            return None
        try:
            state["q"] = arm.read()
        except Exception:
            pass
        return state["q"]

    pth = PerceptionThread(perc, cam, q_get)
    from pbvs.common import TablePlane
    table = TablePlane(cfg)
    view = make_viewer(cfg, model, perc, kin, not args.no_gui)
    view.pth = pth
    c, o = cfg.control, cfg.objects
    last_print = 0.0
    print("[dry-run] q / ESC to quit")
    try:
        while True:
            time.sleep(0.03)
            res = pth.latest
            q = state["q"]
            targets, lines = {}, [f"DRY RUN  cam {cam.fps:.1f} fps  percep {res.ms:.0f} ms",
                                  f"cube: {res.cube_source or '-'}  lost {res.lost}  score {res.cube_score:.2f}"]
            obj = perc.obj
            tool_yaw = 0.0
            if res.cube is not None:
                cx, cy, cz, yaw = res.cube
                tool_yaw = obj.tool_yaw_for(yaw)
                if q is not None:
                    from pbvs.common import nearest_equivalent
                    tool_yaw = nearest_equivalent(tool_yaw, kin.tcp_yaw(kin.fk(q[:5])), obj.tool_period)
                gxy = obj.tcp_xy(res.cube, tool_yaw)
                lines.append(f"object x {cx:.3f} y {cy:.3f}  yaw {math.degrees(yaw):.1f} deg -> tool yaw "
                             f"{math.degrees(tool_yaw):.1f}")
                targets["pregrasp"] = np.r_[gxy, table(gxy) + obj.height + c["pregrasp_height_m"]]
                targets["grasp"] = np.r_[gxy, table(gxy) + obj.grasp_z_rel + c.get("grasp_z_offset_m", 0.0)]
            if res.tray is not None:
                lines.append(f"tray drop x {res.tray[0]:.3f} y {res.tray[1]:.3f} z {res.tray[2]:.3f}")
                txy = obj.tcp_xy(res.tray, tool_yaw)
                targets["preplace"] = np.r_[txy, table(txy) + o["tray_height_m"] + c["place_clear_m"] + obj.height]
            ok, why = obj.fits_gripper()
            if not ok:
                lines.append("WON'T GRASP: " + why)
            if q is not None:
                T = kin.fk(q[:5])
                lines.append(f"TCP x {T[0, 3]:.3f} y {T[1, 3]:.3f} z {T[2, 3]:.3f}  gripper {q[5]:.1f}")
                seed = q[:5]
                for name, p in targets.items():  # chained seeds, like the real motion
                    mt = c["max_tilt_deg"].get({"pregrasp": "PRE_GRASP", "grasp": "DESCEND",
                                                "preplace": "PRE_PLACE"}[name], 3)
                    qq, r, tilt = kin.ik_topdown(seed, p, tool_yaw, max_tilt_deg=mt)
                    seed = qq
                    ok = r < c["ik_pos_tol_m"] and tilt <= mt + 0.5
                    lines.append(f"  IK {name}: {'OK' if ok else 'UNREACHABLE'} res {r * 1000:.1f} mm tilt {tilt:.0f}  "
                                 f"q {np.round(qq, 0).tolist()}")
            if now() - last_print > 2.0:
                last_print = now()
                print(" | ".join(lines[1:4]), flush=True)
            k = view(res, q, targets, lines)
            if k in (27, ord("q")):
                break
    except KeyboardInterrupt:
        pass
    finally:
        pth.stop()
        cam.close()
        if arm:
            arm.disconnect()
        cv2.destroyAllWindows()


# ============================================================================ run / hover
def controlled(cfg, args, fn):
    from pbvs.kinematics import Kinematics
    from pbvs.perception import PerceptionThread
    from pbvs.robot import Arm
    from pbvs.safety import KeyboardEStop, Safety, safe_home

    kin = Kinematics(cfg)
    cam, model, tz, perc = setup_perception(cfg, args, kin)
    safety = Safety(cfg, kin, tz)
    print("\n=== LIVE ARM ===  workspace x %s y %s, table_z %.3f, v_max %.2f m/s, joint speed <= %.0f deg/s"
          % (cfg.safety["x_range"], cfg.safety["y_range"], tz, cfg.control["v_max"], cfg.safety["max_joint_speed_dps"]))
    print("Keep a hand near the power switch.  SPACE / ESC / q (terminal or window) = E-STOP (hold).")
    if input("Type  go  + ENTER to switch torque on and start: ").strip().lower() != "go":
        cam.close()
        return
    estop = KeyboardEStop()
    arm = Arm(cfg, "control")
    shared = {"q": None}
    pth = None
    try:
        arm.connect()
        shared["q"] = arm.read()
        pth = PerceptionThread(perc, cam, lambda: shared["q"])
        view = make_viewer(cfg, model, perc, kin, not args.no_gui, estop)
        view.pth = pth
        orig_read = arm.read

        def read_and_share():
            q = orig_read()
            shared["q"] = q
            return q

        arm.read = read_and_share
        fn(cfg, args, arm, kin, safety, estop, pth, model, view)
    except KeyboardInterrupt:
        print("\n[ctrl-c] holding, then safe-home")
        try:
            arm.hold()
            estop.reset()
            safe_home(arm, kin, safety, estop, cfg)
        except Exception as e:
            print(f"safe-home failed: {e}")
    finally:
        estop.close()
        if pth:
            pth.stop()
        cam.close()
        if arm.connected:
            release = input("Release torque? The arm must be resting/supported. [y/N]: ").strip().lower() == "y"
            arm.disconnect(release_torque=release)
        cv2.destroyAllWindows()


def do_run(cfg, args, arm, kin, safety, estop, pth, model, view):
    from pbvs.controller import PickPlace, Recorder

    rec = None
    if args.record:
        rec = Recorder(args.record, cfg.logging["record_fps"], pth.cam.size, cfg.logging["task"])
    try:
        n = 0
        while True:
            task = PickPlace(cfg, arm, kin, safety, estop, pth, model, view, rec)
            ok = task.run()
            n += 1
            if not ok or not args.repeat:
                break
            if estop.ask(f"[{n} done] put a cube back, ENTER for another run, q to stop: ").strip().lower() == "q":
                break
    finally:
        if rec:
            rec.close()


def do_hover(cfg, args, arm, kin, safety, estop, pth, model, view):
    """Validation: hover the TCP 1 cm above the cube's top face; measure the gap/offset with a ruler."""
    from pbvs.controller import PBVS
    from pbvs.safety import move_joints, safe_home

    c, r = cfg.control, cfg.robot
    pb = PBVS(cfg, kin, safety)
    results = []
    for spot in range(1, 6):
        move_joints(arm, safety, estop, np.r_[r["search_q_deg"], r["search_gripper"]], cfg.safety["home_speed_dps"] * 1.5)
        estop.ask(f"\n[spot {spot}/5] place the cube somewhere new, hands away, ENTER: ")
        t0, stable = now(), []
        while now() - t0 < 10 and len(stable) < 10:
            res = pth.latest
            if res.cube is not None and res.lost == 0:
                stable.append(res.cube.copy())
            view(res, arm.read(), {}, [f"hover spot {spot}: waiting for a stable cube"])
            time.sleep(0.05)
        if len(stable) < 10:
            print("cube not found - check the dry-run view")
            continue
        cube = np.mean(stable, axis=0)
        obj = pth.p.obj
        from pbvs.common import nearest_equivalent
        yaw = nearest_equivalent(obj.tool_yaw_for(cube[3]), kin.tcp_yaw(kin.fk(arm.read()[:5])), obj.tool_period)
        gxy = obj.tcp_xy(cube, yaw)
        p = np.r_[gxy, safety.table(gxy) + obj.height + 0.01]
        q_pre, res_ik, tilt = kin.ik_topdown(arm.read()[:5], p + [0, 0, 0.03], yaw)
        if res_ik > c["ik_pos_tol_m"] or tilt > 3.5:
            print("unreachable spot, skip")
            continue
        if not move_joints(arm, safety, estop, np.r_[q_pre, r["gripper_open"]], cfg.safety["max_joint_speed_dps"] / 2):
            break
        q = arm.read()
        pb.reset(q)
        t0, ok_since, info = now(), None, {}
        while now() - t0 < 12:
            if estop.triggered:
                arm.hold()
                if estop.ask("\n[E-STOP] holding. h + ENTER = safe-home, ENTER = stay: ").strip().lower() == "h":
                    estop.reset()
                    safe_home(arm, kin, safety, estop, cfg)
                return
            q = arm.read()
            q5, info = pb.step(q, p, yaw, c["descend_v_max"], c["max_tilt_deg"]["DESCEND"])
            if q5 is None:
                print("IK failed")
                break
            arm.send(np.r_[q5, r["gripper_open"]])
            view(pth.latest, q, {"hover": p}, [f"hover spot {spot}: e {info['e_pos'] * 1000:.1f} mm"])
            if info["e_pos"] < 0.002:
                ok_since = ok_since or now()
                if now() - ok_since > 1.0:
                    break
            else:
                ok_since = None
            time.sleep(1 / c["rate_hz"])
        T = kin.fk(arm.read()[:5])
        print(f"cube (vision) x {cube[0]:.4f} y {cube[1]:.4f} yaw {math.degrees(yaw):.1f}; TCP (FK) "
              f"x {T[0, 3]:.4f} y {T[1, 3]:.4f} z {T[2, 3]:.4f}; servo error {info.get('e_pos', float('nan')) * 1000:.1f} mm")
        meas = estop.ask("MEASURE: gap jaw tips -> object top (mm), and how far the FIXED jaw's inner face is from "
                     "the object's side face it will touch (mm, + = outside, - = over the object), "
                     "e.g. '10 1' (ENTER to skip): ").strip()
        results.append(dict(spot=spot, cube=cube.tolist(), tcp=T[:3, 3].tolist(), measured=meas))
    move_joints(arm, safety, estop, np.r_[r["search_q_deg"], r["search_gripper"]], cfg.safety["home_speed_dps"] * 1.5)
    print("\nHover summary:")
    for rr in results:
        print(f"  spot {rr['spot']}: cube {np.round(rr['cube'][:2], 4)}  tcp {np.round(rr['tcp'], 4)}  measured '{rr['measured']}'")
    print("Pass: gap 10 +- 3 mm and fixed-jaw face within +- 3 mm of the object face at all 5 spots.")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibrate", nargs="?", const="all", choices=["intrinsics", "extrinsics", "table", "all"])
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--hover", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--use-depth", action="store_true")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--record", metavar="REPO_ID", help="record episodes as a LeRobotDataset")
    ap.add_argument("--repeat", action="store_true", help="ask for another cube after each success")
    args = ap.parse_args()
    cfg = load_config(args.config)
    resolve(cfg.logging["dir"]).mkdir(parents=True, exist_ok=True)
    if args.calibrate:
        steps = ["intrinsics", "extrinsics", "table"] if args.calibrate == "all" else [args.calibrate]
        for s in steps:
            print(f"\n===== calibrate_{s}.py =====")
            rc = subprocess.call([sys.executable, str(ROOT / f"calibrate_{s}.py"), "--config", args.config], cwd=ROOT)
            if rc != 0:
                print(f"calibrate_{s} did not finish (exit {rc}); stopping")
                return rc
        return 0
    if args.dry_run:
        return dry_run(cfg, args)
    if args.hover:
        return controlled(cfg, args, do_hover)
    if args.run:
        return controlled(cfg, args, do_run)


if __name__ == "__main__":
    sys.exit(main())
