"""--setup: the robot learns everything it needs by itself, using the cube.

You: move the tray off the table, put the cube between the open jaws once, press ENTER.
Robot, for each of ~8 spots on the table:
  1. lowers the cube slowly until it touches the table      -> table height there (plane fit)
  2. opens, rises straight up                                -> where the cube appears in the WRIST camera
     when it sits exactly between the jaws (the servo target); at the first spot it also nudges
     1.5 cm in x / y and turns 10 deg                         -> wrist image Jacobian
  3. folds out of the way                                    -> where the TOP camera sees the cube
  4. picks the cube up again (it knows exactly where it is) and moves on.
Then: homography top-pixel -> table x, y (RANSAC, leave-one-out error), wrist target, Jacobian.
Written to autonomous/state/ (setup.yaml, table.yaml, jaw_mask.png).
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

from core import (LOGS, STATE, EStopHold, Mover, Table, natural_yaw, open_cameras, side_by_side)
from pbvs.common import now, save_yaml, topdown_R
from pbvs.controller import PBVS
from pbvs.kinematics import Kinematics
from pbvs.objectmodel import ObjectModel
from pbvs.robot import Arm
from pbvs.safety import KeyboardEStop, Safety, move_joints, safe_home
from vision import TopVision, WristThread, WristVision, wrap90


def median_wrist(wth, n=10, timeout=3.0):
    pts, angs, areas = [], [], []
    t0 = now()
    last = None
    while len(pts) < n and now() - t0 < timeout:
        r = wth.latest
        if r.px is not None and r.t != last:
            last = r.t
            pts.append(r.px)
            angs.append(r.angle)
            areas.append(r.area)
        time.sleep(0.03)
    if len(pts) < max(3, n // 2):
        return None
    a0 = angs[0]
    angs = [a0 + wrap90(a - a0) for a in angs]
    return np.median(pts, axis=0), float(np.median(angs)), float(np.median(areas))


def run_setup(cfg, args):
    STATE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    a = cfg.auto
    kin = Kinematics(cfg)
    obj = ObjectModel(cfg)
    print("[setup]", obj.describe())
    top_cam, wr_cam = open_cameras(cfg)
    print("[setup] loading OWLv2 ...")
    topv = TopVision(cfg, None)
    wv = WristVision(cfg.wrist_camera, None)
    wth = WristThread(wv, wr_cam)
    table = Table(fallback=-0.20)  # filled by the jaw-tip touches below
    safety = Safety(cfg, kin, -0.20)
    no_floor = lambda xy: -0.20  # noqa: E731  (the touch-down itself finds the table)
    safety.table = no_floor

    gui = not args.no_gui
    status = {"msg": "setup"}

    def viewer():
        if not gui:
            return
        if now() - viewer.t < 1 / 12:
            return
        viewer.t = now()
        tf = top_cam.latest()
        wf = wth.frame
        wimg = None
        if wf is not None:
            wimg = wf.bgr.copy()
            r = wth.latest
            if wv.jaw is not None:
                wimg[wv.jaw > 0] = (0.5 * wimg[wv.jaw > 0] + [80, 0, 0]).astype(np.uint8)
            if r.px is not None:
                cv2.circle(wimg, tuple(r.px.astype(int)), 6, (0, 255, 0), 2)
        cv2.imshow("autonomous setup", side_by_side(tf.bgr if tf else None, wimg, [status["msg"]],
                                                    ["wrist", "SPACE/ESC/q = E-STOP"]))
        k = cv2.waitKey(1) & 0xFF
        if k != 255:
            estop.key(chr(k))
    viewer.t = 0.0

    print("\n=== AUTO SETUP (the arm moves by itself, slowly) ===")
    print(" * take the TRAY and the CUBE off the table (the table must be empty; you hand the cube over later)")
    print(" * keep hands out of the workspace; SPACE / ESC / q = E-STOP (arm holds)")
    if input("Type  go  + ENTER to switch torque on: ").strip().lower() != "go":
        return 1
    estop = KeyboardEStop()
    arm = Arm(cfg, "control")
    result = 1
    try:
        arm.connect()
        pbvs = PBVS(cfg, kin, safety)
        mv = Mover(cfg, arm, kin, safety, estop, pbvs, viewer)
        tilt_lift = cfg.control["max_tilt_deg"]["LIFT"]
        sp = cfg.safety["home_speed_dps"] * 1.5

        def to_search():
            status["msg"] = "search pose"
            move_joints(arm, safety, estop, np.r_[cfg.robot["search_q_deg"], mv.grip], sp)
            mv.sync()

        def joint_to(p, yaw, grip):
            q, res, tilt = kin.ik_topdown(arm.read()[:5], p, yaw, max_tilt_deg=tilt_lift)
            if res > 0.006:
                raise RuntimeError(f"cannot reach {np.round(p, 3)} (IK residual {res * 1000:.0f} mm)")
            if not move_joints(arm, safety, estop, np.r_[q, grip], cfg.safety["max_joint_speed_dps"] / 2):
                raise EStopHold(estop.reason)
            mv.grip = grip
            mv.sync()

        touch_log = open(LOGS / f"touch_{time.strftime('%Y%m%d_%H%M%S')}.csv", "w")
        touch_log.write("touch,t,z_cmd,z_meas,lag,n_dev,phase\n")
        n_touch = [0]

        def touch(txy, yaw, z_from):
            """Slow straight-down move from z_from until the arm is blocked. Returns the TCP at contact.
            The servos move stick-slip at this speed, so a short pause is not contact (see the rule below)."""
            r = mv.go(np.r_[txy, z_from], yaw, vmax=0.03, tol=0.004, timeout=8)
            if r != "ok":
                return None
            n_touch[0] += 1
            spd = a["touch_speed_m_s"]
            for _ in range(10):  # settle, then start from a clean command (no built-up lag)
                mv.idle()
                time.sleep(mv.dt)
            mv.sync()
            z0 = mv.tcp()[0][2]
            target = np.r_[txy, z0 - a["touch_max_depth_m"]]
            hist, t0 = [], now()
            windup0 = pbvs.windup
            ref, n_dev = [], 0
            while now() - t0 < a["touch_max_depth_m"] / spd + 4:
                ts = now()
                mv.tick(target, yaw, spd)
                el = now() - t0
                z = mv.tcp()[0][2]
                lag = pbvs.p_cmd[2] - z
                hist.append((el, z))
                # Contact ONSET (fitted on the logged touches, 7 Dec): the free-motion lag is measured over
                # 1-2 s; contact = lag more than touch_lag_m below it for 6 ticks in a row (~0.2 s). Stopping
                # here avoids the push that made the arm slide and flex 10-17 mm lower.
                if 1.0 <= el < 2.0:
                    ref.append(lag)
                    phase = "ref"
                elif el >= 2.0:
                    r0 = float(np.median(ref)) if ref else 0.0
                    n_dev = n_dev + 1 if lag < r0 - a["touch_lag_m"] else 0
                    phase = "detect"
                else:
                    phase = "start"
                touch_log.write(f"{n_touch[0]},{el:.3f},{pbvs.p_cmd[2]:.5f},{z:.5f},{lag:.5f},{n_dev},{phase}\n")
                if n_dev >= 6:
                    break
                time.sleep(max(0.0, mv.dt - (now() - ts)))
            else:
                pbvs.windup = windup0
                raise RuntimeError("no table contact found - is the table there? (stopped)")
            pbvs.windup = windup0
            c = mv.tcp()[0]
            mv.sync()  # stop at once
            # back off 2 mm straight up at once so nothing keeps sliding on the table
            mv.go(c + [0, 0, 0.002], yaw, vmax=0.02, tol=0.0015, timeout=1.5, settle=0.05)
            return c

        to_search()
        # ---- top camera background: things that look like the cube while the table is empty
        status["msg"] = "top camera: noting look-alikes (table must be empty)"
        background = []
        idx = -1
        for _ in range(4):
            f = top_cam.wait_new(idx, 1.0)
            if f is None:
                continue
            idx = f.idx
            topv.last_px = None
            r0 = topv.detect(f.bgr, want_tray=False)
            for box, score, _l in r0.cands:
                background.append(np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]))
            viewer()
        if background:
            print(f"[setup] top camera: {len(background)} look-alike detections on the empty table will be ignored "
                  f"(e.g. {np.round(background[0], 0)})")

        # ---- table: touch it with the closed, empty jaw tips (= the TCP)
        print("[setup] measuring the table with the closed jaw tips ...")
        blocked = []
        probes = [np.array(p, float) for p in a["table_probe_spots"]]
        # start at the centre: most likely free, gives a reference height for the others
        probes.sort(key=lambda p: np.linalg.norm(p - [0.20, 0.0]))
        for k, xy in enumerate(probes):
            xy = np.array(xy, float)
            yaw = natural_yaw(xy)
            status["msg"] = f"table probe {k + 1}/{len(a['table_probe_spots'])}"
            if blocked and min(np.linalg.norm(xy - b) for b in blocked) < 0.04:
                continue
            z_from = min(float(np.median([p[2] for p in table.points])) + 0.035, 0.05) if table.points else 0.05
            try:
                joint_to(np.r_[xy, z_from], yaw, 1.0)
            except RuntimeError as e:
                print(f"[setup] probe {k + 1} skipped: {e}")
                continue
            zs_here = []
            for rep in range(3):
                c = touch(xy, yaw, z_from)
                if c is None:
                    break
                zs_here.append(c)
                mv.go(np.r_[c[:2], z_from], yaw, vmax=0.03, tol=0.006, timeout=5)
                if len(zs_here) >= 2 and abs(zs_here[-1][2] - zs_here[-2][2]) < 0.004:
                    break
            if len(zs_here) < 2:
                print(f"[setup] probe {k + 1}: no repeatable contact - skipped")
                continue
            zz = np.array(zs_here)
            if np.ptp(zz[-2:, 2]) > 0.004:
                print(f"[setup] probe {k + 1}: touches disagree {np.round(zz[:, 2] * 1000, 1)} mm - skipped")
                continue
            c = zz[-2:].mean(0)
            if table.points:
                med = float(np.median([p[2] for p in table.points]))
                if c[2] > med + 0.012:
                    print(f"[setup] probe {k + 1}: blocked {(c[2] - med) * 1000:.0f} mm above the table at x {c[0]:.3f} "
                          f"y {c[1]:.3f} - something is in the way there; avoiding that area")
                    blocked.append(c[:2].copy())
                    continue
            table.add(c)
            print(f"[setup] table probe {k + 1}: z {c[2] * 1000:.1f} mm at x {c[0]:.3f} y {c[1]:.3f} "
                  f"(touches {np.round(zz[:, 2] * 1000, 1)})")
        if len(table.points) < 3:
            raise RuntimeError("could not measure the table (fewer than 3 touches)")
        # first probe could itself be on an obstacle: re-check everyone against the final median
        med = float(np.median([p[2] for p in table.points]))
        for p in table.points:
            if p[2] > med + 0.012:
                blocked.append(p[:2].copy())
        table.points = [p for p in table.points if p[2] <= med + 0.012 and p[2] >= med - 0.012]
        if len(table.points) < 3:
            raise RuntimeError("could not measure the table (fewer than 3 consistent touches)")
        zs = [p[2] for p in table.points]
        print(f"[setup] table: spread {np.ptp(zs) * 1000:.1f} mm over {len(zs)} spots"
              + (f"; avoiding {len(blocked)} blocked area(s)" if blocked else ""))
        if np.ptp(zs) > 0.015:
            raise RuntimeError(f"table heights spread {np.ptp(zs) * 1000:.0f} mm - not a flat table? "
                               f"send me {touch_log.name}")
        safety.table = table  # from now on the table is a hard floor again

        # ---- handover pose, jaw mask
        hand_xy = np.array([0.18, 0.0])
        yaw0 = natural_yaw(hand_xy)
        joint_to(np.r_[obj.tcp_xy(hand_xy, yaw0), min(table(hand_xy) + 0.07, 0.07)], yaw0, cfg.robot["gripper_open"])
        status["msg"] = "learning the jaw mask (empty table under the gripper)"
        frames = []
        idx = -1
        while len(frames) < 12:
            f = wr_cam.wait_new(idx, 1.0)
            if f is not None and f.idx != idx:
                idx = f.idx
                frames.append(f.bgr)
            viewer()
        jaw = wv.learn_jaws(frames)
        cv2.imwrite(str(STATE / "jaw_mask.png"), jaw * 255)
        rest = wv.dark(frames[-1]) & (1 - jaw)
        print(f"[setup] jaw mask {jaw.mean() * 100:.1f} % of the wrist image; other dark pixels {rest.sum()} "
              f"(should be ~0 over an empty table; else lower wrist_camera.dark_threshold)")

        status["msg"] = "put the cube between the jaws, ENTER"
        estop.ask("\nPut the CUBE between the open jaws (faces parallel to the jaws), hold it, press ENTER: ")
        g_hold = mv.gripper(cfg.robot["gripper_closed"], 1.0)
        print(f"[setup] gripper reading holding the cube: {g_hold:.1f}")
        if g_hold < 5:
            raise RuntimeError("the gripper closed on nothing - put the cube between the jaws and rerun")

        spots = [np.array(s, float) for s in a["setup_spots"]]
        rec = []  # per spot: dict
        wrist_J = None
        yaw_k = None
        for i, spot in enumerate(spots):
            if blocked and min(np.linalg.norm(spot - b) for b in blocked) < 0.05:
                print(f"[setup] spot {i + 1} skipped: near the blocked area")
                continue
            yaw = natural_yaw(spot)
            txy = obj.tcp_xy(spot, yaw)
            status["msg"] = f"spot {i + 1}/{len(spots)}: carrying"
            # carry height: clear of the table but low enough for a straight-down gripper (TCP z <~ 0.07)
            z_travel = float(np.clip(table(spot) + obj.height + 0.05, 0.03, 0.07))
            p, _ = mv.tcp()
            mv.go(np.r_[p[:2], max(p[2], z_travel)], mv.tcp()[1], tilt=tilt_lift, tol=0.01, timeout=8,
                  yaw_tol_deg=90)
            try:
                joint_to(np.r_[txy, z_travel], yaw, mv.grip)
            except RuntimeError as e:
                print(f"[setup] spot {i + 1} skipped: {e}")
                continue
            # ---- set the cube down gently (guarded; the hold depth may differ after the hand-over)
            status["msg"] = f"spot {i + 1}: setting the cube down"
            safety.table = lambda xy: table(xy) - 0.03  # the touch itself stops on the table
            contact = touch(txy, yaw, min(table(spot) + obj.height + 0.03, z_travel))
            safety.table = table
            if contact is None:
                print(f"[setup] spot {i + 1} skipped: approach failed")
                continue
            cube_xy = obj_center_from_tcp(obj, contact[:2], yaw)
            tz = table(cube_xy)
            print(f"[setup] spot {i + 1}: cube down at x {cube_xy[0]:.3f} y {cube_xy[1]:.3f} "
                  f"(held {(contact[2] - tz) * 1000:.0f} mm above its bottom)")
            mv.gripper(cfg.robot["gripper_open"], 0.6, stop_on_current=False)
            # ---- wrist view from the hover height, straight above
            status["msg"] = f"spot {i + 1}: wrist camera"
            hover = np.r_[contact[:2], tz + obj.height + a["hover_above_m"]]
            mv.go(hover, yaw, vmax=0.03, tol=0.003, timeout=8)
            w = median_wrist(wth)
            if w is not None and wrist_J is None:
                # Jacobian probe in the tool frame
                R = topdown_R(yaw)
                cols = []
                for axis in (0, 1):
                    d = R[:, axis] * a["probe_m"]
                    mv.go(hover + d, yaw, vmax=0.02, tol=0.002, timeout=6)
                    wp = median_wrist(wth)
                    mv.go(hover, yaw, vmax=0.02, tol=0.002, timeout=6)
                    if wp is None:
                        break
                    cols.append((wp[0] - w[0]) / a["probe_m"])
                mv.go(hover, yaw + math.radians(10), vmax=0.02, tol=0.003, timeout=6)
                wr_ = median_wrist(wth)
                mv.go(hover, yaw, vmax=0.02, tol=0.003, timeout=6)
                if len(cols) == 2 and wr_ is not None:
                    wrist_J = np.column_stack(cols)  # px per metre, tool x/y
                    yaw_k = wrap90(wr_[1] - w[1]) / 10.0
                    if abs(yaw_k) < 0.5:
                        print(f"[setup] wrist angle barely changed ({yaw_k:+.2f}); using -1 (camera turns with the wrist)")
                        yaw_k = -1.0
                    print(f"[setup] wrist Jacobian px/m:\n{np.round(wrist_J, 0)}  cond {np.linalg.cond(wrist_J):.1f}; "
                          f"image angle per tool-yaw deg {yaw_k:+.2f}")
                w = median_wrist(wth)
            # ---- top view with the arm folded away
            status["msg"] = f"spot {i + 1}: top camera"
            q_hover = arm.read()
            to_search()
            time.sleep(0.6)
            dets = []
            idx = -1
            t0 = now()
            while len(dets) < 3 and now() - t0 < 6:
                f = top_cam.wait_new(idx, 1.0)
                if f is None or f.idx == idx:
                    continue
                idx = f.idx
                topv.last_px = None  # no continuity bonus during setup (static distractors)
                r = topv.detect(f.bgr, want_tray=False)
                best = None
                for box, score, _l in r.cands:
                    cpx = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                    if any(np.linalg.norm(cpx - b) < 25 for b in background):
                        continue  # a look-alike that was there before the cube
                    if best is None or score > best[2]:
                        best = (cpx, max(box[2] - box[0], box[3] - box[1]), score)
                if best is not None:
                    dets.append(best)
                viewer()
            item = dict(spot=i + 1, cube_xy=cube_xy.tolist(), table_z=tz, yaw=yaw)
            if w is not None:
                item.update(wrist_px=w[0].tolist(), wrist_angle=w[1], wrist_area=w[2])
            if dets:
                item.update(top_px=np.median([d[0] for d in dets], axis=0).tolist(),
                            top_box=float(np.median([d[1] for d in dets])), top_score=float(np.median([d[2] for d in dets])))
            print(f"[setup] spot {i + 1}: wrist {'ok' if w is not None else 'NOT SEEN'}, top "
                  f"{'ok %s' % np.round(item['top_px'], 0) if dets else 'NOT SEEN'}")
            rec.append(item)
            if i == len(spots) - 1:
                break  # leave the last cube on the table
            # ---- pick it up again (it is exactly where we left it)
            status["msg"] = f"spot {i + 1}: picking up again"
            if not move_joints(arm, safety, estop, np.r_[q_hover[:5], cfg.robot["gripper_open"]],
                               cfg.safety["max_joint_speed_dps"] / 2):
                raise EStopHold(estop.reason)
            mv.grip = cfg.robot["gripper_open"]
            mv.sync()
            mv.go(np.r_[contact[:2], tz + obj.grasp_z_rel], yaw, vmax=0.02, tol=0.003, timeout=8)
            g = mv.gripper(cfg.robot["gripper_closed"], 0.8)
            if g < g_hold * 0.5:
                mv.gripper(cfg.robot["gripper_open"], 0.5, stop_on_current=False)
                mv.go(hover, yaw, vmax=0.03, tol=0.005, timeout=6)
                estop.ask(f"\n[setup] missed the cube ({g:.1f}). Put it back between the jaws, ENTER: ")
                mv.gripper(cfg.robot["gripper_closed"], 1.0)
            mv.go(hover, yaw, vmax=0.03, tol=0.005, timeout=6)

        # ---- fit everything
        top_ok = [r for r in rec if "top_px" in r]
        wr_ok = [r for r in rec if "wrist_px" in r]
        print(f"\n[setup] spots: {len(rec)}, seen by top camera {len(top_ok)}, by wrist camera {len(wr_ok)}")
        if len(top_ok) < a["min_spots"]:
            raise RuntimeError(f"top camera saw the cube at only {len(top_ok)} spots (need {a['min_spots']}); "
                               "point it at the table area in front of the arm")
        if wrist_J is None or len(wr_ok) < 2:
            raise RuntimeError("the wrist camera did not see the cube from the hover height")
        px = np.array([r["top_px"] for r in top_ok], np.float64)
        xy = np.array([r["cube_xy"] for r in top_ok], np.float64)
        H, inl = cv2.findHomography(px, xy, cv2.RANSAC, 0.012)
        loo = []
        for k in range(len(px)):
            m = np.ones(len(px), bool)
            m[k] = False
            Hk, _ = cv2.findHomography(px[m], xy[m], 0)
            v = Hk @ np.r_[px[k], 1]
            loo.append(np.linalg.norm(v[:2] / v[2] - xy[k]))
        print(f"[setup] top camera -> table: leave-one-out error mean {np.mean(loo) * 1000:.1f} mm, "
              f"max {np.max(loo) * 1000:.1f} mm (the wrist camera does the final centimetre)")
        wpx = np.array([r["wrist_px"] for r in wr_ok])
        wang = [r["wrist_angle"] for r in wr_ok]
        print(f"[setup] wrist target pixel {np.round(np.median(wpx, 0), 1)} (spread {np.ptp(wpx, 0).round(1)} px), "
              f"angle {np.median(wang):.1f} deg")
        print(f"[setup] table: {len(table.points)} touches, height spread {np.ptp([p[2] for p in table.points]) * 1000:.1f} mm")
        table.save(STATE / "table.yaml")
        save_yaml(STATE / "setup.yaml", dict(
            H_top=H.tolist(), top_px=px.tolist(), top_xy=xy.tolist(),
            top_box_size=[r["top_box"] for r in top_ok], top_loo_mm=[float(v * 1000) for v in loo],
            wrist_target_px=np.median(wpx, 0).tolist(), wrist_target_angle=float(np.median(wang)),
            wrist_target_area=float(np.median([r["wrist_area"] for r in wr_ok])),
            wrist_J=wrist_J.tolist(), wrist_yaw_k=float(yaw_k), jaw_mask_file=str(STATE / "jaw_mask.png"),
            gripper_hold=float(g_hold), object_mesh=str(cfg.objects["object_mesh"]), spots=rec,
            blocked_xy=[b.tolist() for b in blocked],
            created=time.strftime("%Y-%m-%d %H:%M:%S")))
        print(f"[setup] saved {STATE / 'setup.yaml'}")
        to_search()
        print("\n[setup] DONE. Put the tray back on the table, then:  python autonomous/run.py --run")
        result = 0
    except EStopHold as e:
        print(f"\n[E-STOP] {e} - arm holding.")
        if estop.ask("h + ENTER = safe-home, ENTER = stay: ").strip().lower() == "h":
            estop.reset()
            safe_home(arm, kin, safety, estop, cfg)
    except Exception as e:
        print(f"\n[setup] stopped: {e}")
        try:
            arm.hold()
        except Exception:
            pass
    finally:
        try:
            touch_log.close()
        except Exception:
            pass
        estop.close()
        wth.stop()
        top_cam.close()
        wr_cam.close()
        cv2.destroyAllWindows()
        if arm.connected:
            rel = input("Release torque? The arm must be resting/supported. [y/N]: ").strip().lower() == "y"
            arm.disconnect(release_torque=rel)
    return result


def obj_center_from_tcp(obj, tcp_xy, yaw):
    """Inverse of ObjectModel.tcp_xy."""
    if not obj.fixed_jaw_at_tcp:
        return np.asarray(tcp_xy, float).copy()
    return np.asarray(tcp_xy, float) - topdown_R(yaw)[:2, 0] * obj.width / 2
