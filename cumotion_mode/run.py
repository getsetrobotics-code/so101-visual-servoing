#!/usr/bin/env python3
"""cuMotion pick-and-place for the SO-101 follower, with the overhead Intel F450 and the wrist camera.

    python cumotion_mode/run.py --check    # no hardware: cuMotion plans the whole sequence
    python cumotion_mode/run.py --watch    # both cameras + detections, the arm does not move
    python cumotion_mode/run.py --run      # pick the cube, put it in the tray, repeat

The overhead camera turns the scene into a metric point cloud (the project's autonomous --setup
result) and gives cuMotion the cube/tray poses and obstacles.  cuMotion plans collision-free,
jerk-limited motions to the pre-grasp, lift and tray-transfer poses.  The wrist camera closes the
last centimetres with the learned image Jacobian, exactly like the autonomous mode.  The final
descent/place and the gripper are PBVS/position controlled, because the gripper must close around
the cube (an object that cannot remain a collision obstacle).

E-STOP: SPACE / ESC / q in the terminal or the image window -> the arm holds; h = slow home,
c = continue, x = exit.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / "autonomous"), str(ROOT / "pointcloud")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import EStopHold, Mover, _merge, load_setup, single_instance  # noqa: E402
from pbvs.common import ALL_JOINTS, Cfg, TablePlane, load_yaml, make_T, nearest_equivalent, now, \
    resolve, table_z, topdown_R, wrap  # noqa: E402
from pbvs.controller import PBVS  # noqa: E402
from pbvs.kinematics import Kinematics  # noqa: E402
from pbvs.objectmodel import ObjectModel  # noqa: E402
from pbvs.robot import Arm  # noqa: E402
from pbvs.safety import KeyboardEStop, Safety, move_joints, safe_home  # noqa: E402
from vision import wrap90  # noqa: E402

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

STATES = ("WATCH", "APPROACH", "ALIGN", "DESCEND", "GRASP", "LIFT", "TRANSPORT",
          "PRE_PLACE", "DESCEND_PLACE", "RELEASE", "RETREAT")


def load_cfg() -> Cfg:
    base = yaml.safe_load(open(ROOT / "config" / "config.yaml"))
    auto = yaml.safe_load(open(ROOT / "autonomous" / "config.yaml"))
    cloud = yaml.safe_load(open(ROOT / "pointcloud" / "config.yaml"))
    mine = yaml.safe_load(open(HERE / "config.yaml"))
    return Cfg(_merge(_merge(_merge(base, auto), cloud), mine))


def import_cumotion():
    try:
        import cumotion  # noqa: F401
    except ImportError:
        raise SystemExit("cuMotion is not installed.  Run:  bash tools/install_cumotion.sh")


# ---------------------------------------------------------------------------- small helpers
def T_down(xyz, yaw) -> np.ndarray:
    return make_T(topdown_R(yaw), np.asarray(xyz, float))


def tool_yaw_candidates(obj, cube_yaw: float, here: float) -> list[float]:
    """All equivalent grasp yaws, closest to the current tool yaw first."""
    base = obj.tool_yaw_for(cube_yaw)
    out: list[float] = []
    for k in (-2, -1, 0, 1, 2):
        y = float(wrap(nearest_equivalent(base, here, obj.tool_period) + k * obj.tool_period))
        if not any(abs(wrap(y - a)) < 1e-6 for a in out):
            out.append(y)
    return sorted(out, key=lambda a: abs(wrap(a - here)))


# ============================================================================ hardware-free check
def check(cfg: Cfg) -> int:
    from cumotion_mode.planner import Planner
    from cumotion_mode.robot import So101Cumotion
    from cumotion_mode.scene import Scene

    table = TablePlane(cfg)
    obj = ObjectModel(cfg)
    robot = So101Cumotion(cfg)
    scene = Scene(cfg, robot, table.mean, cfg.cumotion.get("object_pad_m", 0.002))
    planner = Planner(cfg, robot, scene)
    tray_dims = cfg.cumotion.get("tray_size_m", [0.16, 0.16])
    cube_xy = np.array([0.18, 0.0])
    cube = np.array([cube_xy[0], cube_xy[1], table(cube_xy) + obj.height / 2, 0.0])
    tray_xy = np.array([0.18, 0.15])
    tray_rim = float(cfg.objects.get("tray_height_m", 0.035))
    scene.set_cube(cube, [obj.length, obj.width, obj.height])
    scene.set_tray(tray_xy, tray_dims, tray_rim, 0.0)
    scene.update()

    yaw = obj.tool_yaw_for(float(cube[3]))
    tcp_xy = obj.tcp_xy(cube[:2], yaw)
    home = np.array(cfg.robot["home_q_deg"], float)
    print(f"\ntable z {table.mean * 1000:.1f} mm, cube at {np.round(cube[:2], 3)}, tray at {np.round(tray_xy, 3)}")
    print(f"home TCP {np.round(robot.fk(home)[:3, 3], 3)}")
    print(f"home world collision: {scene.in_collision(home)}")
    ok = not scene.in_collision(home)

    # The run aligns at the setup hover height (the height the wrist target was taught at).
    z_pre = table(cube_xy) + obj.height + float(cfg.auto.get("hover_above_m", cfg.control["pregrasp_height_m"]))
    z_lift = table(cube_xy) + obj.height + float(cfg.control["lift_height_m"])
    z_transit = table(tray_xy) + float(cfg.cumotion.tasks["transit_tcp_above_table_m"])
    z_place = table(tray_xy) + tray_rim + float(cfg.control["place_clear_m"]) + obj.height
    z_drop = table(tray_xy) + tray_rim + float(cfg.perception["drop_height_m"]) + obj.grasp_z_rel
    print(f"targets: pregrasp z {z_pre * 1000:.1f}, lift {z_lift * 1000:.1f}, transit {z_transit * 1000:.1f}, "
          f"pre-place {z_place * 1000:.1f}, drop {z_drop * 1000:.1f} mm")

    def show(plan, status, target, name):
        nonlocal ok
        if plan is None:
            print(f"  {name:12s} FAILED ({status})")
            ok = False
            return home
        err = 1000 * float(np.linalg.norm(robot.fk(plan.q_end_deg)[:3, 3] - np.asarray(target)[:3, 3]))
        bad = scene.plan_collisions(plan.trajectory)
        print(f"  {name:12s} OK  {plan.duration:5.2f} s  end error {err:5.2f} mm  world collisions {bad}")
        ok = ok and err < 5.0 and bad == 0
        return plan.q_end_deg

    q = home
    p, s = planner.plan_pose(q, T_down(np.r_[tcp_xy, z_pre], yaw), "pregrasp")
    q = show(p, s, T_down(np.r_[tcp_xy, z_pre], yaw), "pregrasp")
    scene.enable_cube(False)
    scene.update()
    p, s = planner.plan_pose(q, T_down(np.r_[tcp_xy, z_lift], yaw), "lift")
    q = show(p, s, T_down(np.r_[tcp_xy, z_lift], yaw), "lift")
    # The SO-101 cannot hold a top-down tool pose over the far side of the tray (the full
    # orientation is out of reach), so the transfer is allowed a free tool orientation and the
    # PBVS controller turns the tool top-down during the short pre-place move.
    p, s = planner.plan_pose(q, T_down(np.r_[tray_xy, z_transit], yaw), "transit", orientation="none")
    q = show(p, s, T_down(np.r_[tray_xy, z_transit], yaw), "transit")
    # The last place segment is the existing PBVS/placo controller, not cuMotion: check it is reachable.
    kin = Kinematics(cfg)
    txy = obj.tcp_xy(tray_xy, yaw)
    for name, zz, tilt_lim in (("pre-place", z_place, 45.0), ("drop", z_drop, 45.0)):
        _, res, tilt = kin.ik_topdown(q, np.r_[txy, zz], yaw, max_tilt_deg=tilt_lim)
        print(f"  {name:12s} PBVS/placo: residual {res * 1000:5.2f} mm, tilt {tilt:4.1f} deg")
        ok = ok and res < 0.008 and tilt <= tilt_lim + 0.5
    # place the cube in the tray for the retreat test
    scene.enable_tray(False)
    scene.set_cube([tray_xy[0], tray_xy[1], z_drop - obj.grasp_z_rel + obj.height / 2, yaw])
    scene.update()
    p, s = planner.plan_joint(q, np.array(cfg.robot["search_q_deg"], float), "retreat")
    show(p, s, robot.fk(np.array(cfg.robot["search_q_deg"], float)), "retreat")
    print("\nCHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ============================================================================ watch mode
def watch(cfg: Cfg) -> int:
    from cumotion_mode.perception import TwoCameras

    single_instance("cumotion watch")
    (HERE / "logs").mkdir(parents=True, exist_ok=True)
    cams = TwoCameras(cfg, load_setup(), lambda: None)
    last = 0.0
    try:
        while True:
            r = cams.top
            if now() - last > 1.0:
                last = now()
                cube, tray = cams.cube(), cams.tray()
                print(f"[watch] cube {None if cube is None else np.round(cube, 3)}  "
                      f"tray {None if tray is None else (np.round(tray[0], 3), np.round(tray[1], 3), tray[2])}  "
                      f"cloud {r.ms:.0f} ms  wrist {'yes' if cams.wrist() else 'no'}", flush=True)
            if cv2 is not None:
                w = cams.panel(lines=["SPACE/ESC/q = quit"])
                if w is not None:
                    cv2.imshow("cuMotion - overhead | wrist | cloud", w)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (27, ord("q"), 32):
                        break
                    if k == ord("s"):
                        cams.save_cloud(HERE / "logs" / f"cloud_{time.strftime('%Y%m%d_%H%M%S')}.ply")
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        cams.close()
        if cv2 is not None:
            cv2.destroyAllWindows()
    return 0


# ============================================================================ pick and place
class App:
    def __init__(self, cfg: Cfg, args):
        import_cumotion()
        from cumotion_mode.perception import TwoCameras
        from cumotion_mode.planner import Planner
        from cumotion_mode.robot import So101Cumotion
        from cumotion_mode.scene import Scene

        single_instance("cumotion run")
        (HERE / "logs").mkdir(parents=True, exist_ok=True)
        self.cfg, self.args = cfg, args
        self.setup = load_setup()
        if self.setup is None:
            raise SystemExit("no autonomous/state/setup.yaml - run  python autonomous/run.py --setup  first")
        self.table = TablePlane(cfg)
        self.obj = ObjectModel(cfg)
        print(f"[cumotion] {self.obj.describe()}")
        self.arm = Arm(cfg, mode="control").connect()
        self.kin = Kinematics(cfg)
        self.safety = Safety(cfg, self.kin, self.table.mean)
        self.estop = KeyboardEStop()
        self.pbvs = PBVS(cfg, self.kin, self.safety)
        try:
            self.robot = So101Cumotion(cfg)
            self.scene = Scene(cfg, self.robot, self.table.mean, cfg.cumotion.get("object_pad_m", 0.002))
            self.planner = Planner(cfg, self.robot, self.scene)
            self.q = self.arm.read()
            self.cams = TwoCameras(cfg, self.setup, lambda: self.q)
        except Exception:
            # the arm is already torqued: keep holding and free the bus instead of dropping it
            try:
                self.arm.hold()
                self.arm.disconnect(release_torque=False)
                self.estop.close()
            except Exception:
                pass
            raise
        self.gui = not args.no_gui and cv2 is not None
        self.view_t = 0.0
        self.mover = Mover(cfg, self.arm, self.kin, self.safety, self.estop, self.pbvs,
                           viewer=self.view if self.gui else None)
        s = self.setup
        self.Jinv = np.linalg.pinv(np.array(s["wrist_J"], float))
        self.w_target = np.array(s["wrist_target_px"], float)
        self.w_angle = float(s["wrist_target_angle"])
        self.yaw_k = float(s["wrist_yaw_k"])
        self.empty_below = max(4.0, 0.5 * float(s["gripper_hold"]))
        self.fine = cfg.cumotion.get("fine", {}) or {}
        self.cal = cfg.cumotion.get("calibration", {}) or {}
        self.state = "WATCH"
        self.cube_lock = None
        self.tray = None
        self.yaw = 0.0
        self.grasp_xy = np.zeros(2)
        self.grasp_yaw = 0.0
        self.grip_held = float(self.q[5])
        self.holding = False
        self.misses = 0

    # ------------------------------------------------------------------ display / e-stop
    def view(self):
        if not self.gui or now() - self.view_t < 1 / 12:
            return
        self.view_t = now()
        img = self.cams.panel(lines=[f"{self.state}  miss {self.misses}",
                                     f"q {np.round(self.q[:5], 0)}",
                                     "SPACE/ESC/q = E-STOP"])
        if img is None:
            return
        cv2.imshow("cuMotion - overhead | wrist | cloud", img)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q"), 32):
            self.estop.trigger("window key")
        elif k == ord("s"):
            self.cams.save_cloud(HERE / "logs" / f"cloud_{time.strftime('%Y%m%d_%H%M%S')}.ply")

    def estop_menu(self) -> bool:
        self.arm.hold()
        print(f"[E-STOP] holding ({self.estop.reason}).  h = safe home (releases any held cube), "
              f"c = continue, x = exit", flush=True)
        while True:
            if self.gui:
                self.view()
            k = self.estop.pop_key()
            if k == "h":
                self.estop.reset()
                safe_home(self.arm, self.kin, self.safety, self.estop, self.cfg)
                return False
            if k == "c":
                self.estop.reset()
                self.q = self.arm.read()
                self.pbvs.reset(self.q)
                self.mover.sync()
                return True
            if k == "x":
                return False
            time.sleep(0.05)

    # ------------------------------------------------------------------ geometry
    def hover_z(self, xy):
        # The wrist target pixel was taught at setup's hover height (auto.hover_above_m); the
        # wrist camera is angled, so aligning at a different height shifts the cube in the image
        # and the servo parks the TCP a few mm off (visible as a slight pick miss).  Use the
        # taught height, falling back to control.pregrasp_height_m.
        above = float(self.cfg.auto.get("hover_above_m", self.cfg.control["pregrasp_height_m"]))
        return self.table(xy) + self.obj.height + above

    def grasp_z(self, xy):
        return self.table(xy) + self.obj.grasp_z_rel + float(self.cfg.control.get("grasp_z_offset_m", 0.0))

    def lift_z(self, xy):
        return self.table(xy) + self.obj.height + float(self.cfg.control["lift_height_m"])

    def drop_z(self, xy):
        return self.table(xy) + self.tray[2] + float(self.cfg.perception["drop_height_m"]) + self.obj.grasp_z_rel

    def pre_place_z(self, xy):
        return self.table(xy) + self.tray[2] + float(self.cfg.control["place_clear_m"]) + self.obj.height

    def sync_after_motion(self):
        self.q = self.arm.read()
        self.pbvs.reset(self.q)
        self.mover.sync()

    # ------------------------------------------------------------------ accuracy trims
    def _fine(self, key, default):
        """Tight PBVS gate from cumotion.fine, falling back to the autonomous default."""
        try:
            return float(self.fine.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    def _trim(self, key) -> np.ndarray:
        """Residual grasp/place trim in the tool frame (x along the jaws' closing axis)."""
        v = np.asarray(self.cal.get(key, [0.0, 0.0]), float).reshape(-1)
        return v[:2] if v.size >= 2 else np.zeros(2)

    def _shifted(self, xy, yaw, trim) -> np.ndarray:
        return np.asarray(xy, float)[:2] + topdown_R(yaw)[:2, :2] @ trim

    def stable_tray(self):
        """Median of several overhead tray detections; the raw cloud jitters a few mm per frame."""
        n = int(self._fine("tray_samples", 5))
        deadline, last_idx, seen = now() + self._fine("tray_wait_s", 1.5), -1, []
        while len(seen) < n and now() < deadline:
            r = self.cams.top
            if r.frame_idx != last_idx:
                last_idx = r.frame_idx
                t = self.cams.tray()
                if t is not None:
                    seen.append(t)
            time.sleep(0.03)
        if not seen:
            return None
        if len(seen) == 1:
            return seen[0]
        c = np.median(np.stack([t[0] for t in seen]), axis=0)
        dims = tuple(np.median(np.stack([t[1] for t in seen]), axis=0))
        rim = float(np.median([t[2] for t in seen]))
        yaw = float(np.median([t[3] for t in seen]))
        return c, dims, rim, yaw

    def landed_cube(self, timeout=1.2):
        """Where the overhead cloud sees the cube after release (accuracy log).

        Keep the last detection of a window rather than the first, so a frame still showing the arm
        folding away cannot be mistaken for the landed cube."""
        deadline, last_idx, last = now() + timeout, -1, None
        while now() < deadline:
            r = self.cams.top
            if r.frame_idx != last_idx:
                last_idx = r.frame_idx
                c = self.cams.cube()
                if c is not None:
                    last = c
            time.sleep(0.03)
        return last

    def run_plan(self, plan, status, grip) -> bool:
        if plan is None:
            print(f"[cumotion] planning failed ({status})", flush=True)
            return False
        ok = self.planner.execute(plan, self.arm, self.safety, self.estop, grip, viewer=self.view if self.gui else None)
        self.sync_after_motion()
        return ok

    # ------------------------------------------------------------------ states
    def fold(self):
        """Fold the arm out of the overhead view; safe only when no cube is held."""
        self.q = self.arm.read()
        goal = np.r_[self.cfg.robot["search_q_deg"], self.cfg.robot["search_gripper"]]
        if np.max(np.abs(self.q[:5] - goal[:5])) > 2.0:
            if not move_joints(self.arm, self.safety, self.estop, goal,
                               float(self.cfg.safety["home_speed_dps"]) * 1.5):
                raise EStopHold(self.estop.reason)
            self.sync_after_motion()

    def do_watch(self):
        self.state = "WATCH"
        if self.holding:
            self.estop.trigger("WATCH while holding the cube")
            raise EStopHold(self.estop.reason)
        self.fold()
        self.cube_lock, self.tray = None, None
        n = int(self.cfg.cumotion.overhead["stable_n"])
        tol = float(self.cfg.cumotion.overhead["stable_tol_m"])
        hist, last_idx, t0, last_print = [], -1, now(), 0.0
        print("[cumotion] watching for a cube (and the tray) ...", flush=True)
        while True:
            self.mover.idle()
            r = self.cams.top
            if r.frame_idx != last_idx:
                last_idx = r.frame_idx
                p = self.cams.cube()
                hist = (hist + [p])[-n:] if p is not None else []
            if len(hist) == n and np.ptp(np.stack([h[:2] for h in hist]), axis=0).max() < tol:
                tray = self.cams.tray()
                if tray is not None:
                    cube = np.median(np.stack(hist), axis=0)
                    cube[3] = hist[-1][3]
                    self.cube_lock, self.tray = cube, tray
                    self.misses = 0
                    here = self.kin.tcp_yaw(self.kin.fk(self.q[:5]))
                    self.yaw = tool_yaw_candidates(self.obj, float(cube[3]), here)[0]
                    print(f"[cumotion] cube {np.round(cube[:3], 3)} yaw {math.degrees(cube[3]):.0f} deg -> tool yaw "
                          f"{math.degrees(self.yaw):.0f} deg; tray {np.round(tray[0], 3)} rim "
                          f"{tray[2] * 1000:.0f} mm", flush=True)
                    return "APPROACH"
            if now() - t0 > 4 and now() - last_print > 4:
                last_print = now()
                print("[cumotion] waiting for a stable cube + tray ...", flush=True)
            time.sleep(0.03)

    def do_approach(self):
        self.state = "APPROACH"
        assert self.cube_lock is not None and self.tray is not None
        cube, tray = self.cube_lock, self.tray
        self.scene.set_cube([cube[0], cube[1], cube[2], cube[3]], [self.obj.length, self.obj.width, self.obj.height])
        self.scene.set_tray(tray[0], tray[1], tray[2], tray[3])
        self.scene.enable_cube(True)
        self.scene.enable_tray(True)
        self.scene.update()
        here = self.kin.tcp_yaw(self.kin.fk(self.q[:5]))
        plan, status = None, "NO_PLAN"
        for yw in tool_yaw_candidates(self.obj, float(cube[3]), here):
            tgt = T_down(np.r_[self.obj.tcp_xy(cube[:2], yw), self.hover_z(cube[:2])], yw)
            plan, status = self.planner.plan_pose(self.q[:5], tgt, "pregrasp", orientation="terminal")
            if plan is None:
                plan, status = self.planner.plan_pose(self.q[:5], tgt, "pregrasp", orientation="constant")
            if plan is not None:
                self.yaw = yw
                break
        if plan is None:
            print(f"[cumotion] cannot reach the pre-grasp ({status}) - waiting", flush=True)
            time.sleep(1.0)
            return "WATCH"
        if not self.run_plan(plan, status, float(self.cfg.robot["gripper_open"])):
            if self.estop.triggered:
                raise EStopHold(self.estop.reason)
            return "WATCH"
        return "ALIGN"

    def do_align(self):
        self.state = "ALIGN"
        apples = self.cfg.auto
        tol_px = self._fine("align_tol_px", float(apples["align_tol_px"]))
        tol_yaw = self._fine("align_yaw_tol_deg", float(apples["align_yaw_tol_deg"]))
        settle = self._fine("align_settle_s", float(apples["align_settle_s"]))
        t0, t_seen, ok_since = now(), now(), None
        p, yaw = self.mover.tcp()
        while True:
            self.q = self.arm.read()
            self.mover.q = self.q
            p, yaw = self.mover.tcp()
            zh = self.hover_z(p[:2])
            w = self.cams.wrist(0.4)
            tc = self.cams.cube()
            here = self.obj.tcp_xy(self.cube_lock[:2], yaw)
            if (tc is not None and np.linalg.norm(tc[:2] - self.cube_lock[:2]) > float(apples["moved_m"])
                    and np.linalg.norm(tc[:2] - p[:2]) > float(apples["near_gripper_m"])):
                print(f"[align] the cube moved to {np.round(tc[:2], 3)} - re-planning", flush=True)
                self.cube_lock = tc.copy()
                return "APPROACH"
            if w is not None:
                t_seen = now()
                e = w.px - self.w_target
                d_tool = -float(apples["align_gain"]) * (self.Jinv @ e)
                R = topdown_R(yaw)
                d = R[:, 0] * d_tool[0] + R[:, 1] * d_tool[1]
                n = np.linalg.norm(d)
                if n > 0.03:
                    d *= 0.03 / n
                e_ang = wrap90(w.angle - self.w_angle)
                yaw_t = yaw - math.radians(e_ang / self.yaw_k) * 0.6 if abs(self.yaw_k) > 0.3 else yaw
                tgt = np.r_[p[:2] + d[:2], zh]
                info = self.mover.tick(tgt, yaw_t, 0.03, self.cfg.control["max_tilt_deg"]["ALIGN"],
                                       float(self.cfg.robot["gripper_open"]))
                self.q = self.mover.q
                if np.linalg.norm(e) < tol_px and abs(e_ang) < tol_yaw:
                    ok_since = ok_since or now()
                    if now() - ok_since >= settle:
                        self.grasp_xy, self.grasp_yaw = p[:2].copy(), yaw_t
                        self.scene.enable_cube(False)
                        self.scene.update()
                        print(f"[align] centred (wrist error {np.linalg.norm(e):.1f} px, {e_ang:.1f} deg)", flush=True)
                        return "DESCEND"
                else:
                    ok_since = None
            else:
                ok_since = None
                lost = now() - t_seen
                if lost > float(apples["lost_wrist_s"]) and tc is not None:
                    tgt = np.r_[self.obj.tcp_xy(tc[:2], yaw), zh]
                    self.mover.tick(tgt, yaw, 0.04, self.cfg.control["max_tilt_deg"]["LIFT"],
                                    float(self.cfg.robot["gripper_open"]))
                    self.q = self.mover.q
                if lost > float(apples["lost_all_s"]):
                    print("[align] wrist camera lost the cube - watching again", flush=True)
                    return "WATCH"
            if now() - t0 > 30:
                print("[align] timeout - watching again", flush=True)
                return "WATCH"
            time.sleep(max(0.0, self.mover.dt - 0.0))

    def do_descend(self):
        self.state = "DESCEND"
        # A residual grasp trim is applied in the tool frame; the cube itself stays at grasp_xy.
        self.grasp_tcp_xy = self._shifted(self.grasp_xy, self.grasp_yaw, self._trim("grasp_offset_m"))
        tgt = np.r_[self.grasp_tcp_xy, self.grasp_z(self.grasp_tcp_xy)]
        moved = {"n": 0}

        def check(info):
            tc = self.cams.cube()
            if tc is not None and np.linalg.norm(tc[:2] - self.cube_lock[:2]) > float(self.cfg.auto["moved_m"]) \
                    and np.linalg.norm(tc[:2] - info["p"][:2]) > float(self.cfg.auto["near_gripper_m"]):
                return "moved"
            return None

        result = self.mover.go(tgt, self.grasp_yaw, self.cfg.control["descend_v_max"],
                               self.cfg.control["max_tilt_deg"]["DESCEND"],
                               tol=self._fine("descend_tol_m", 0.004),
                               settle=self._fine("descend_settle_s", 0.25), timeout=12.0,
                               grip=float(self.cfg.robot["gripper_open"]), check=check)
        self.q = self.mover.q
        if result == "moved":
            print("[descend] the cube moved - lifting and re-planning", flush=True)
            p, yaw = self.mover.tcp()
            self.scene.enable_cube(True)
            self.scene.update()
            self.mover.go(np.r_[p[:2], self.hover_z(p[:2])], yaw, 0.03,
                          self.cfg.control["max_tilt_deg"]["LIFT"], tol=0.008, timeout=6.0)
            tc = self.cams.cube()
            self.cube_lock = tc if tc is not None else self.cube_lock
            return "APPROACH"
        if result != "ok":
            print(f"[descend] {result} - retrying", flush=True)
            return "WATCH"
        return "GRASP"

    def do_grasp(self):
        self.state = "GRASP"
        g = self.mover.gripper(float(self.cfg.robot["gripper_closed"]),
                               seconds=float(self.cfg.control["gripper_close_s"]))
        if g < self.empty_below:
            self.holding = False
            self.misses += 1
            print(f"[grasp] closed on nothing ({g:.1f}) - miss {self.misses}", flush=True)
            p, yaw = self.mover.tcp()
            self.mover.go(np.r_[p[:2], self.hover_z(p[:2])], yaw, 0.03,
                          self.cfg.control["max_tilt_deg"]["LIFT"], tol=0.008, timeout=6.0)
            self.mover.gripper(float(self.cfg.robot["gripper_open"]), seconds=0.5, stop_on_current=False)
            self.scene.enable_cube(True)
            self.scene.update()
            return "WATCH" if self.misses >= int(self.cfg.control["max_retries"]) else "APPROACH"
        self.grip_held = g
        self.holding = True
        self.q = self.mover.q
        print(f"[grasp] holding the cube (gripper {g:.1f})", flush=True)
        return "LIFT"

    def do_lift(self):
        self.state = "LIFT"
        self.scene.enable_cube(False)
        self.scene.update()
        # Lift from where the jaws actually closed (same tool trim as the descent), not from the
        # visually centred cube x/y, so the trim cannot drag the cube sideways.
        start = getattr(self, "grasp_tcp_xy", self.grasp_xy)
        tgt = T_down(np.r_[start, self.lift_z(start)], self.grasp_yaw)
        plan, status = self.planner.plan_pose(self.q[:5], tgt, "lift")
        if not self.run_plan(plan, status, self.grip_held):
            if self.estop.triggered:
                raise EStopHold(self.estop.reason)
            self.estop.trigger("cuMotion lift failed while holding the cube")
            raise EStopHold(self.estop.reason)
        if float(self.arm.read()[5]) < self.empty_below:
            print("[lift] the cube slipped", flush=True)
            self.holding = False
            self.misses += 1
            return "WATCH"
        return "TRANSPORT"

    def do_transport(self):
        self.state = "TRANSPORT"
        tray = self.stable_tray()
        if tray is not None:
            # The tray does not move during a cycle, and with the arm in view the detector can
            # latch onto another component, so only accept a refresh that agrees with the lock.
            jump = 0.0 if self.tray is None else float(np.linalg.norm(tray[0] - self.tray[0]))
            if jump <= self._fine("tray_max_shift_m", 0.03):
                self.tray = tray
            else:
                print(f"[transport] tray detection moved {jump * 1000:.0f} mm - keeping the locked tray",
                      flush=True)
        self.scene.enable_cube(False)
        self.scene.set_tray(self.tray[0], self.tray[1], self.tray[2], self.tray[3])
        self.scene.enable_tray(True)
        self.scene.update()
        z = self.table(self.tray[0]) + float(self.cfg.cumotion.tasks["transit_tcp_above_table_m"])
        # Transfer over the tray centre.  A top-down pose is often out of reach this far out, so
        # try it first and fall back to a free orientation; the PBVS pre-place turns the tool down.
        plan, status = self.planner.plan_pose(self.q[:5], T_down(np.r_[self.tray[0], z], self.grasp_yaw), "transit")
        if plan is None:
            plan, status = self.planner.plan_pose(self.q[:5], T_down(np.r_[self.tray[0], z], self.grasp_yaw),
                                                  "transit-free", orientation="none")
        if not self.run_plan(plan, status, self.grip_held):
            if self.estop.triggered:
                raise EStopHold(self.estop.reason)
            self.estop.trigger("cuMotion tray transfer failed while holding the cube")
            raise EStopHold(self.estop.reason)
        self._place_z = z
        return "PRE_PLACE"

    def do_pre_place(self):
        self.state = "PRE_PLACE"
        self.scene.enable_tray(False)
        self.scene.update()
        tray_tcp = self._shifted(self.obj.tcp_xy(self.tray[0], self.grasp_yaw), self.grasp_yaw,
                                 self._trim("place_offset_m"))
        tgt = np.r_[tray_tcp, self.pre_place_z(tray_tcp)]
        result = self.mover.go(tgt, self.grasp_yaw, self.cfg.control["v_max"],
                               self.cfg.control["max_tilt_deg"]["PRE_PLACE"],
                               tol=self._fine("place_tol_m", 0.008),
                               settle=self._fine("place_settle_s", 0.25), timeout=15.0,
                               grip=self.grip_held)
        self.q = self.mover.q
        if result == "unreachable":
            # the SO-101 loses top-down reach above TCP z ~0.08 m; lower the pre-place a little
            print("[pre-place] pose out of reach - lowering the pre-place height", flush=True)
            tgt[2] = max(self.drop_z(tray_tcp) + 0.025, tgt[2] - 0.02)
            result = self.mover.go(tgt, self.grasp_yaw, self.cfg.control["v_max"],
                                   self.cfg.control["max_tilt_deg"]["PRE_PLACE"],
                                   tol=self._fine("place_tol_m", 0.008),
                                   settle=self._fine("place_settle_s", 0.25), timeout=12.0,
                                   grip=self.grip_held)
            self.q = self.mover.q
        if result != "ok":
            print(f"[pre-place] {result} while holding the cube", flush=True)
            self.estop.trigger(f"pre-place {result} while holding the cube")
            raise EStopHold(self.estop.reason)
        return "DESCEND_PLACE"

    def do_descend_place(self):
        self.state = "DESCEND_PLACE"
        tray_tcp = self._shifted(self.obj.tcp_xy(self.tray[0], self.grasp_yaw), self.grasp_yaw,
                                 self._trim("place_offset_m"))
        tgt = np.r_[tray_tcp, self.drop_z(tray_tcp)]
        result = self.mover.go(tgt, self.grasp_yaw, self.cfg.control["descend_v_max"],
                               self.cfg.control["max_tilt_deg"]["DESCEND_PLACE"],
                               tol=self._fine("place_tol_m", 0.008),
                               settle=self._fine("place_settle_s", 0.25), timeout=12.0,
                               grip=self.grip_held)
        self.q = self.mover.q
        if result != "ok":
            print(f"[place] {result} while holding the cube", flush=True)
            self.estop.trigger(f"place {result} while holding the cube")
            raise EStopHold(self.estop.reason)
        return "RELEASE"

    def do_release(self):
        self.state = "RELEASE"
        self.mover.gripper(float(self.cfg.robot["gripper_open"]),
                           seconds=float(self.cfg.control["gripper_open_s"]), stop_on_current=False)
        self.holding = False
        p, yaw = self.mover.tcp()
        self.mover.go(np.r_[p[:2], self.table(p[:2]) + 0.09], yaw, 0.03,
                      self.cfg.control["max_tilt_deg"]["RETREAT"], tol=0.01, timeout=8.0,
                      grip=float(self.cfg.robot["gripper_open"]))
        self.q = self.mover.q
        return "RETREAT"

    def do_retreat(self):
        self.state = "RETREAT"
        self.scene.enable_tray(False)
        cx, cy = self.tray[0]
        self.scene.set_cube([cx, cy, self.drop_z(np.array([cx, cy])) - self.obj.grasp_z_rel + self.obj.height / 2,
                             self.grasp_yaw])
        self.scene.enable_cube(True)
        self.scene.update()
        goal = np.array(self.cfg.robot["search_q_deg"], float)
        plan, status = self.planner.plan_joint(self.q[:5], goal, "retreat")
        if plan is not None:
            self.run_plan(plan, status, float(self.cfg.robot["gripper_open"]))
        else:
            print("[retreat] cuMotion could not plan home - slow joint move", flush=True)
            move_joints(self.arm, self.safety, self.estop,
                        np.r_[goal, float(self.cfg.robot["search_gripper"])],
                        float(self.cfg.safety["home_speed_dps"]) * 1.5)
        self.scene.enable_cube(False)
        self.scene.enable_tray(True)
        self.scene.update()
        self.sync_after_motion()
        # Measured place error (the arm is folded away, so the tray is unobstructed).  The tool-frame
        # number is what to put into cumotion.calibration.place_offset_m if a bias remains.
        if self.tray is not None:
            landed = self.landed_cube()
            if landed is not None:
                err = landed[:2] - np.asarray(self.tray[0], float)
                trim = topdown_R(self.grasp_yaw)[:2, :2].T @ (-err)
                print(f"[place] landed {np.round(landed[:2], 4)} m, tray {np.round(self.tray[0], 4)} m: "
                      f"error {np.round(err * 1000, 1)} mm, trim {np.round(trim * 1000, 1)} mm "
                      f"(tool x/y) -> put it in cumotion.calibration.place_offset_m", flush=True)
        self.cube_lock, self.tray = None, None
        self.holding = False
        self.misses = 0
        return "WATCH"

    # ------------------------------------------------------------------ main
    def run(self):
        print("[cumotion] moving to the search pose", flush=True)
        try:
            moved = move_joints(self.arm, self.safety, self.estop,
                                 np.r_[self.cfg.robot["search_q_deg"], self.cfg.robot["search_gripper"]],
                                 float(self.cfg.safety["home_speed_dps"]) * 1.5)
        except EStopHold:
            moved = False
        if not moved:
            if not self.estop_menu():
                return 1
        self.sync_after_motion()
        state = "WATCH"
        while True:
            self.state = state
            fn = getattr(self, f"do_{state.lower()}", None)
            if fn is None:
                print(f"[cumotion] unknown state {state}")
                break
            try:
                state = fn()
            except EStopHold:
                interrupted = self.state
                if not self.estop_menu():
                    break
                # With a cube in the gripper, folding for WATCH would carry it over the table:
                # resume the interrupted holding step instead.
                state = interrupted if interrupted in ("GRASP", "LIFT", "TRANSPORT", "PRE_PLACE",
                                                       "DESCEND_PLACE", "RELEASE") else "WATCH"
            except KeyboardInterrupt:
                self.arm.hold()
                break
            except Exception:
                traceback.print_exc()
                self.arm.hold()
                print("[cumotion] unexpected error - holding the arm (torque stays on)", flush=True)
                break
        try:
            self.cams.close()
        except Exception:
            pass
        self.estop.close()
        self.arm.disconnect(release_torque=False)
        if cv2 is not None:
            cv2.destroyAllWindows()
        return 0


# ============================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="hardware-free planning check")
    g.add_argument("--watch", action="store_true", help="cameras + detections only")
    g.add_argument("--run", action="store_true", help="pick and place")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    if args.check:
        return check(cfg)
    import_cumotion()
    if args.watch:
        return watch(cfg)
    app = App(cfg, args)
    try:
        return app.run()
    finally:
        try:
            app.arm.disconnect(release_torque=False)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
