"""Closed-loop PBVS pick-and-place state machine for the 5-DoF SO-101 (top-down grasp, wrist-roll yaw).

Each tick (30 Hz):  q_meas -> FK -> TCP pose;  e = p_meas - p_target;  v = -lambda * e
(speed + acceleration clamps);  p_cmd += v*dt (an integrating reference, so servo sag under gravity is
removed by the loop, with anti-windup);  same for yaw;  IK(p_cmd, top-down, yaw_cmd);  Safety.filter
(joint limits, joint speed/accel);  Goal_Position.
"""
from __future__ import annotations

import csv
import math
import time

import cv2
import numpy as np

from .common import ALL_JOINTS, nearest_equivalent, now, resolve, wrap
from .safety import move_joints, safe_home

STATES = ["SEARCH", "PRE_GRASP", "DESCEND", "GRASP", "LIFT", "PRE_PLACE", "DESCEND_PLACE", "RELEASE",
          "RETREAT", "DONE", "FAILED"]


class PBVS:
    def __init__(self, cfg, kin, safety):
        c = cfg.control
        self.kin, self.safety = kin, safety
        self.dt = 1.0 / c["rate_hz"]
        self.lam, self.lam_yaw = c["lambda"], c["lambda_yaw"]
        self.a_max = c["a_max"]
        self.w_max = math.radians(c["w_max_dps"])
        self.windup = c["windup_m"]
        self.ik_tol = c["ik_pos_tol_m"]
        self.p_cmd = self.yaw_cmd = self.q_cmd = None
        self.v = np.zeros(3)

    def reset(self, q_meas):
        T = self.kin.fk(q_meas[:5])
        self.p_cmd, self.yaw_cmd = T[:3, 3].copy(), self.kin.tcp_yaw(T)
        self.q_cmd = np.asarray(q_meas[:5], float).copy()
        self.v = np.zeros(3)
        self.safety.reset_motion()

    def step(self, q_meas, p_target, yaw_target, v_max, max_tilt_deg=3.0):
        T = self.kin.fk(q_meas[:5])
        p, yaw = T[:3, 3], self.kin.tcp_yaw(T)
        p_target, _ = self.safety.clamp_tcp(p_target)
        e = p - p_target
        v = -self.lam * e
        n = np.linalg.norm(v)
        if n > v_max:
            v *= v_max / n
        dv = v - self.v
        dvn = np.linalg.norm(dv)
        if dvn > self.a_max * self.dt:
            dv *= self.a_max * self.dt / dvn
        self.v = self.v + dv
        self.p_cmd = self.p_cmd + self.v * self.dt
        d = self.p_cmd - p  # anti-windup
        if np.linalg.norm(d) > self.windup:
            self.p_cmd = p + d * self.windup / np.linalg.norm(d)
        self.p_cmd, _ = self.safety.clamp_tcp(self.p_cmd)
        e_yaw = wrap(yaw - yaw_target)
        w = float(np.clip(-self.lam_yaw * e_yaw, -self.w_max, self.w_max))
        self.yaw_cmd = self.yaw_cmd + w * self.dt
        self.yaw_cmd = yaw + float(np.clip(wrap(self.yaw_cmd - yaw), -0.2, 0.2))
        q_ik, res, tilt = self.kin.ik_topdown(self.q_cmd, self.p_cmd, self.yaw_cmd, max_tilt_deg=max_tilt_deg)
        info = dict(p=p, yaw=yaw, e_pos=float(np.linalg.norm(e)), e_xyz=e, e_yaw=float(e_yaw), ik_res=res, tilt=tilt,
                    p_cmd=self.p_cmd.copy(), yaw_cmd=self.yaw_cmd)
        if res > self.ik_tol:
            info["unreachable"] = True
            return None, info
        self.q_cmd = self.safety.filter(q_ik, self.q_cmd)
        return self.q_cmd.copy(), info


class CsvLog:
    COLS = (["t", "state", "attempt"] + [f"q_{j}" for j in ALL_JOINTS] + [f"cmd_{j}" for j in ALL_JOINTS] +
            ["tcp_x", "tcp_y", "tcp_z", "tcp_yaw_deg", "tgt_x", "tgt_y", "tgt_z", "tgt_yaw_deg", "e_pos_mm",
             "e_yaw_deg", "ik_res_mm", "tilt_deg", "cube_x", "cube_y", "cube_z", "cube_yaw_deg", "cube_score",
             "cube_src", "frozen", "tray_x", "tray_y", "tray_z", "marker_px_err", "hyb_dx_mm", "hyb_dy_mm",
             "percep_ms", "loop_ms"])

    def __init__(self, path):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLS)

    def row(self, **k):
        def g(name, default=""):
            v = k.get(name, default)
            if isinstance(v, float):
                return f"{v:.5f}"
            return v
        self.w.writerow([g(c) for c in self.COLS])

    def close(self):
        self.f.close()


class Recorder:
    """Optional LeRobotDataset recording (observation.state, action, observation.images.top)."""

    def __init__(self, repo_id, fps, size, task, root=None):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        names = list(ALL_JOINTS)
        feats = {
            "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
            "action": {"dtype": "float32", "shape": (6,), "names": names},
            "observation.images.top": {"dtype": "video", "shape": (size[1], size[0], 3),
                                       "names": ["height", "width", "channels"]},
        }
        self.ds = LeRobotDataset.create(repo_id, fps, feats, root=root, robot_type="so101_follower", use_videos=True)
        self.task, self.fps, self._last = task, fps, 0.0
        self.n = 0

    def add(self, q, cmd, bgr):
        t = now()
        if t - self._last < 1.0 / self.fps - 1e-3:
            return
        self._last = t
        self.ds.add_frame({"observation.state": q.astype(np.float32), "action": cmd.astype(np.float32),
                           "observation.images.top": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "task": self.task})
        self.n += 1

    def save(self, keep=True):
        if self.n and keep:
            self.ds.save_episode()
        elif self.n:
            self.ds.clear_episode_buffer()
        self.n = 0

    def close(self):
        try:
            self.ds.finalize()
        except Exception as e:
            print(f"[record] finalize: {e}")


class PickPlace:
    def __init__(self, cfg, arm, kin, safety, estop, pth, cam_model, viewer=None, recorder=None, log_dir=None):
        self.cfg, self.arm, self.kin, self.safety, self.estop = cfg, arm, kin, safety, estop
        self.pth, self.cam, self.viewer, self.rec = pth, cam_model, viewer, recorder
        self.c, self.r, self.o = cfg.control, cfg.robot, cfg.objects
        self.table_z = safety.table_z
        self.pbvs = PBVS(cfg, kin, safety)
        self.dt = 1.0 / self.c["rate_hz"]
        self.obj = pth.p.obj  # ObjectModel from the CAD file
        self.sym = self.obj.tool_period  # equivalent tool yaws
        self.cube_h = self.obj.height
        self.state, self.t_state, self.attempt = "SEARCH", now(), 0
        self.q = arm.read()
        self.grip_cmd = float(self.q[5])
        self.cube_lock = None
        self.tray_lock = None
        self.yaw_goal = 0.0
        self.ok_since = None
        self.stable = []
        self.hyb = np.zeros(2)
        self.hyb_info = {}
        self.seen_left_behind = 0
        log_dir = resolve(log_dir or cfg.logging["dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.log = CsvLog(self.log_path)

    # ------------------------------------------------------------------ helpers
    def goto(self, s, why=""):
        print(f"[{time.strftime('%H:%M:%S')}] {self.state} -> {s} {why}", flush=True)
        self.state, self.t_state, self.ok_since = s, now(), None

    def tz(self, xy) -> float:
        """Table height under xy (fitted plane + calibration.table_z_offset_m)."""
        return self.safety.table(xy)

    def grasp_z(self, xy) -> float:
        return self.tz(xy) + self.obj.grasp_z_rel + self.c.get("grasp_z_offset_m", 0.0)

    def drop_z(self, xy) -> float:
        return self.tz(xy) + self.o["tray_height_m"] + self.cfg.perception["drop_height_m"] + self.obj.grasp_z_rel

    def tilt(self, state):
        return float(self.c["max_tilt_deg"].get(state, 3.0))

    def elapsed(self):
        return now() - self.t_state

    def converged(self, info, pos_tol=None, yaw_tol_deg=None):
        pos_tol = pos_tol or self.c["pos_tol_m"]
        yaw_tol = math.radians(yaw_tol_deg or self.c["yaw_tol_deg"])
        ok = info.get("e_pos", 1) < pos_tol and abs(info.get("e_yaw", 1)) < yaw_tol
        if not ok:
            self.ok_since = None
            return False
        self.ok_since = self.ok_since or now()
        return now() - self.ok_since >= self.c["settle_s"]

    def pick_yaw(self, cube_yaw):
        """Equivalent of the cube yaw (mod symmetry) that needs the least wrist roll and is reachable."""
        T = self.kin.fk(self.q[:5])
        here = self.kin.tcp_yaw(T)
        base = self.obj.tool_yaw_for(cube_yaw)
        cands = sorted((nearest_equivalent(base, here, self.sym) + k * self.sym for k in (0, -1, 1)),
                       key=lambda a: abs(wrap(a - here)))
        for a in cands:
            gxy = self.obj.tcp_xy(self.cube_lock, a)
            p = np.r_[gxy, self.tz(gxy) + self.cube_h + self.c["pregrasp_height_m"]]
            qq, res, tilt = self.kin.ik_topdown(self.q[:5], p, a, max_tilt_deg=self.tilt("PRE_GRASP"))
            if res < self.c["ik_pos_tol_m"] and tilt <= self.tilt("PRE_GRASP") + 0.5:
                return wrap(a)
        return None

    def plan_ok(self, cube, tray):
        """IK feasibility of the key poses before we move."""
        gxy = self.obj.tcp_xy(cube, self.yaw_goal)
        txy = self.obj.tcp_xy(tray, self.yaw_goal)
        pts = {"pregrasp": np.r_[gxy, self.tz(gxy) + self.cube_h + self.c["pregrasp_height_m"]],
               "grasp": np.r_[gxy, self.grasp_z(gxy)],
               "preplace": np.r_[txy, self.tz(txy) + self.o["tray_height_m"] + self.c["place_clear_m"] + self.cube_h],
               "drop": np.r_[txy, self.drop_z(txy)]}
        ok, why = self.obj.fits_gripper()
        if not ok:
            return [why], {}
        tilt_for = {"pregrasp": self.tilt("PRE_GRASP"), "grasp": self.tilt("DESCEND"),
                    "preplace": self.tilt("PRE_PLACE"), "drop": self.tilt("DESCEND_PLACE")}
        bad = []
        seed = self.q[:5]
        for k, p in pts.items():  # chained seeds, like the real motion
            pc, clamped = self.safety.clamp_tcp(p)
            if clamped:
                bad.append(f"{k} {np.round(p, 3)} outside the workspace box")
                continue
            seed, res, tilt = self.kin.ik_topdown(seed, p, self.yaw_goal, max_tilt_deg=tilt_for[k])
            if res > self.c["ik_pos_tol_m"] or tilt > tilt_for[k] + 0.5:
                bad.append(f"{k} {np.round(p, 3)} unreachable (res {res * 1000:.0f} mm, tilt {tilt:.0f} deg, "
                           f"allowed {tilt_for[k]:.0f})")
        return bad, pts

    def hybrid_target(self, res, target_xy, tcp_z):
        """Image-space correction: where the camera sees the marker vs where FK says it is."""
        h, g = self.c["hybrid"], self.cfg.gripper_marker
        self.hyb_info = {}
        if not (h["enabled"] and g["enabled"]) or res.marker_px is None:
            return target_xy
        if tcp_z > self.tz(target_xy) + self.cube_h + h["active_below_m"]:
            return target_xy
        m_fk = self.kin.marker_point(self.q[:5])
        m_img = self.cam.backproject_to_z([res.marker_px], m_fk[2])[0]
        d = (m_img - m_fk)[:2]
        self.hyb = 0.7 * self.hyb + 0.3 * (-d)
        n = np.linalg.norm(self.hyb)
        if n > h["max_correction_m"]:
            self.hyb *= h["max_correction_m"] / n
        self.hyb_info = dict(marker_px_err=float(np.linalg.norm(res.marker_px - self.cam.project(m_fk)[0])),
                             hyb_dx_mm=self.hyb[0] * 1000, hyb_dy_mm=self.hyb[1] * 1000)
        return target_xy + h["weight"] * self.hyb

    def send(self, q5, grip):
        q6 = np.r_[q5, grip]
        self.arm.send(q6)
        return q6

    def fail(self, why):
        self.attempt += 1
        print(f"[retry] {why} (attempt {self.attempt}/{self.c['max_retries']})", flush=True)
        if self.rec:
            self.rec.save(keep=False)
        # open, go up, search again
        self.grip_cmd = self.r["gripper_open"]
        T = self.kin.fk(self.q[:5])
        p = T[:3, 3].copy()
        p[2] = max(p[2], self.tz(p[:2]) + self.cube_h + self.c["pregrasp_height_m"])
        self.retreat_target = p
        self.after_retreat = "SEARCH" if self.attempt < self.c["max_retries"] else "FAILED"
        self.pth.p.filter.reset()
        self.goto("RETREAT", "(retry)")

    # ------------------------------------------------------------------ main loop
    def run(self) -> bool:
        print("[run] moving to the search pose", flush=True)
        if not move_joints(self.arm, self.safety, self.estop, np.r_[self.r["search_q_deg"], self.r["search_gripper"]],
                           self.cfg.safety["home_speed_dps"] * 1.5):
            return self.handle_estop()
        self.q = self.arm.read()
        self.pbvs.reset(self.q)
        self.after_retreat = "DONE"
        self.retreat_target = None
        t_next = now()
        try:
            while True:
                t0 = now()
                if self.estop.triggered:
                    if not self.handle_estop():
                        return False
                    t_next = now()
                    continue
                self.q = self.arm.read()
                res = self.pth.latest
                self.safety.check_health(self.arm, self.estop)
                target, yaw_t, vmax, info, q_sent = None, None, self.c["v_max"], {}, None
                st = self.state
                tmo = self.c["timeouts_s"].get(st)
                if tmo and self.elapsed() > tmo and st not in ("DONE", "FAILED"):
                    if st in ("SEARCH",):
                        print("[search] nothing usable found - check the dry-run view", flush=True)
                        self.goto("FAILED", "(search timeout)")
                    elif st in ("PRE_GRASP", "DESCEND", "GRASP", "LIFT"):
                        self.fail(f"timeout in {st}")
                    else:
                        self.estop.trigger(f"timeout in {st} while holding the cube")
                    continue

                # ---------------------------------------------------- states
                if st == "SEARCH":
                    self.pth.p.allow_redetect = True
                    self.send(self.pbvs.q_cmd, self.grip_cmd)
                    if res.cube is not None and res.lost == 0 and not res.frozen:
                        self.stable = (self.stable + [res.cube[:2]])[-10:]
                    else:
                        self.stable = []
                    if len(self.stable) == 10 and np.ptp(np.array(self.stable), axis=0).max() < 0.004 and res.tray is not None:
                        self.cube_lock, self.tray_lock = res.cube.copy(), res.tray.copy()
                        self.yaw_goal = self.pick_yaw(self.cube_lock[3])
                        bad, pts = (["no reachable grasp yaw"], {}) if self.yaw_goal is None else self.plan_ok(self.cube_lock, self.tray_lock)
                        if bad:
                            print("[plan] " + "; ".join(bad), flush=True)
                            self.stable = []
                            time.sleep(1.0)
                        else:
                            print(f"[plan] cube {np.round(self.cube_lock[:3], 3)} yaw {math.degrees(self.cube_lock[3]):.1f} "
                                  f"-> grasp yaw {math.degrees(self.yaw_goal):.1f}; tray {np.round(self.tray_lock, 3)}", flush=True)
                            q_pre, _, _ = self.kin.ik_topdown(self.q[:5], pts["pregrasp"], self.yaw_goal,
                                                              max_tilt_deg=self.tilt("PRE_GRASP"))
                            self.grip_cmd = self.r["gripper_open"]
                            if not move_joints(self.arm, self.safety, self.estop, np.r_[q_pre, self.grip_cmd],
                                               self.cfg.safety["max_joint_speed_dps"] / 2):
                                continue
                            self.q = self.arm.read()
                            self.pbvs.reset(self.q)
                            self.hyb[:] = 0
                            self.goto("PRE_GRASP")
                    q_sent = np.r_[self.pbvs.q_cmd, self.grip_cmd]

                elif st == "PRE_GRASP":
                    if res.cube is not None and not res.frozen and res.lost == 0:
                        if np.linalg.norm(res.cube[:2] - self.cube_lock[:2]) > 0.05:
                            self.fail("cube moved a lot - re-plan")
                            continue
                        self.cube_lock = res.cube.copy()
                        self.yaw_goal = nearest_equivalent(self.obj.tool_yaw_for(self.cube_lock[3]), self.yaw_goal, self.sym)
                    xy = self.hybrid_target(res, self.obj.tcp_xy(self.cube_lock, self.yaw_goal), self.pbvs.p_cmd[2])
                    target = np.r_[xy, self.tz(xy) + self.cube_h + self.c["pregrasp_height_m"]]
                    yaw_t = self.yaw_goal
                    if self.ok_since is None:
                        pass
                    q5, info = self.pbvs.step(self.q, target, yaw_t, vmax, self.tilt("PRE_GRASP"))
                    if q5 is None:
                        self.fail("pre-grasp unreachable")
                        continue
                    q_sent = self.send(q5, self.grip_cmd)
                    if self.converged(info):
                        self.pth.p.allow_redetect = False  # no slow detector pass during the descent
                        self.goto("DESCEND")

                elif st == "DESCEND":
                    xy = self.hybrid_target(res, self.obj.tcp_xy(self.cube_lock, self.yaw_goal), self.pbvs.p_cmd[2])
                    target = np.r_[xy, self.grasp_z(xy)]
                    yaw_t = self.yaw_goal
                    q5, info = self.pbvs.step(self.q, target, yaw_t, self.c["descend_v_max"], self.tilt("DESCEND"))
                    if q5 is None:
                        self.fail("grasp pose unreachable")
                        continue
                    q_sent = self.send(q5, self.grip_cmd)
                    if self.converged(info, pos_tol=0.004):
                        self.grip_t0, self.grip_from = now(), float(self.q[5])
                        self.goto("GRASP")

                elif st == "GRASP":
                    s = min(1.0, (now() - self.grip_t0) / self.c["gripper_close_s"])
                    if self.safety.gripper_over_current(self.arm):
                        self.grip_cmd = float(self.q[5]) - 1.0  # stop squeezing: hold just inside contact
                        s = 1.0
                    else:
                        self.grip_cmd = self.grip_from + (self.r["gripper_closed"] - self.grip_from) * s
                    q_sent = self.send(self.pbvs.q_cmd, self.grip_cmd)
                    if s >= 1.0 and self.elapsed() > self.c["gripper_close_s"] + 0.4:
                        g = float(self.arm.read()[5])
                        if g < self.r["gripper_empty_below"]:
                            self.fail(f"gripper closed on nothing ({g:.1f} < {self.r['gripper_empty_below']})")
                            continue
                        self.grip_held = g
                        self.grip_cmd = max(self.r["gripper_closed"], g - 4.0)  # gentle squeeze, not a full drive
                        self.goto("LIFT", f"(gripper {g:.1f})")

                elif st == "LIFT":
                    gxy = self.obj.tcp_xy(self.cube_lock, self.yaw_goal)
                    target = np.r_[gxy, self.tz(gxy) + self.cube_h + self.c["lift_height_m"]]
                    yaw_t = self.yaw_goal
                    q5, info = self.pbvs.step(self.q, target, yaw_t, vmax, self.tilt("LIFT"))
                    if q5 is None:
                        self.fail("lift unreachable")
                        continue
                    q_sent = self.send(q5, self.grip_cmd)
                    if self.converged(info, pos_tol=0.01):
                        g = float(self.q[5])
                        if g < self.r["gripper_empty_below"]:
                            self.fail(f"cube slipped (gripper {g:.1f})")
                            continue
                        self.seen_left_behind = 0
                        if res.tray is not None and np.linalg.norm(res.tray[:2] - self.tray_lock[:2]) < 0.05:
                            self.tray_lock = res.tray.copy()
                        self.goto("PRE_PLACE")

                elif st == "PRE_PLACE":
                    txy = self.obj.tcp_xy(self.tray_lock, self.yaw_goal)
                    z = max(self.tz(txy) + self.o["tray_height_m"] + self.c["place_clear_m"] + self.cube_h,
                            self.tz(txy) + self.cube_h + self.c["lift_height_m"])
                    target = np.r_[txy, z]
                    yaw_t = self.yaw_goal
                    q5, info = self.pbvs.step(self.q, target, yaw_t, vmax, self.tilt("PRE_PLACE"))
                    if q5 is None:
                        self.estop.trigger("pre-place unreachable")
                        continue
                    q_sent = self.send(q5, self.grip_cmd)
                    # visual grasp check: once the gripper is clear of the grasp spot, the camera must
                    # no longer see the cube there (checked here, not right after the lift, because an
                    # overhead camera sees a lifted cube almost where it was).
                    if np.linalg.norm(info["p"][:2] - self.cube_lock[:2]) > 0.04:
                        if (res.cube is not None and not res.frozen and res.lost == 0
                                and np.linalg.norm(res.cube[:2] - self.cube_lock[:2]) < 0.01):
                            self.seen_left_behind += 1
                        else:
                            self.seen_left_behind = 0
                        if self.seen_left_behind >= 5:
                            self.fail("camera still sees the cube where it was grasped")
                            continue
                    if self.converged(info, pos_tol=0.008, yaw_tol_deg=6):
                        self.goto("DESCEND_PLACE")

                elif st == "DESCEND_PLACE":
                    # the object's bottom ends drop_height_m above the rim; TCP sits grasp_z_rel above its bottom
                    txy = self.obj.tcp_xy(self.tray_lock, self.yaw_goal)
                    target = np.r_[txy, self.drop_z(txy)]
                    yaw_t = self.yaw_goal
                    q5, info = self.pbvs.step(self.q, target, yaw_t, self.c["descend_v_max"], self.tilt("DESCEND_PLACE"))
                    if q5 is None:
                        self.estop.trigger("drop pose unreachable")
                        continue
                    q_sent = self.send(q5, self.grip_cmd)
                    if self.converged(info, pos_tol=0.008, yaw_tol_deg=8):
                        self.grip_t0, self.grip_from = now(), float(self.q[5])
                        self.goto("RELEASE")

                elif st == "RELEASE":
                    s = min(1.0, (now() - self.grip_t0) / self.c["gripper_open_s"])
                    self.grip_cmd = self.grip_from + (self.r["gripper_open"] - self.grip_from) * s
                    q_sent = self.send(self.pbvs.q_cmd, self.grip_cmd)
                    if s >= 1.0 and self.elapsed() > self.c["gripper_open_s"] + 0.3:
                        T = self.kin.fk(self.q[:5])
                        self.retreat_target = T[:3, 3] + [0, 0, self.c["retreat_height_m"]]
                        self.after_retreat = "DONE"
                        self.goto("RETREAT")

                elif st == "RETREAT":
                    q5, info = self.pbvs.step(self.q, self.retreat_target, self.pbvs.yaw_cmd, vmax, self.tilt("RETREAT"))
                    if q5 is not None:
                        q_sent = self.send(q5, self.grip_cmd)
                    if q5 is None or self.converged(info, pos_tol=0.01, yaw_tol_deg=90):
                        nxt = self.after_retreat
                        if nxt == "SEARCH":
                            move_joints(self.arm, self.safety, self.estop,
                                        np.r_[self.r["search_q_deg"], self.r["search_gripper"]],
                                        self.cfg.safety["home_speed_dps"] * 1.5)
                            self.q = self.arm.read()
                            self.pbvs.reset(self.q)
                            self.grip_cmd = float(self.q[5])
                            self.stable = []
                        self.goto(nxt)

                elif st == "DONE":
                    if self.rec:
                        self.rec.save(keep=True)
                    move_joints(self.arm, self.safety, self.estop,
                                np.r_[self.r["search_q_deg"], self.r["search_gripper"]],
                                self.cfg.safety["home_speed_dps"] * 1.5)
                    print(f"[done] cube placed. log: {self.log_path}", flush=True)
                    return True

                elif st == "FAILED":
                    if self.rec:
                        self.rec.save(keep=False)
                    safe_home(self.arm, self.kin, self.safety, self.estop, self.cfg)
                    print(f"[failed] giving up after {self.attempt} attempts. log: {self.log_path}", flush=True)
                    return False

                # ---------------------------------------------------- log / view / record
                self._log(res, target, yaw_t, info, q_sent, (now() - t0) * 1000)
                if self.rec is not None and q_sent is not None and self.pth.frame is not None:
                    self.rec.add(self.q, q_sent, self.pth.frame.bgr)
                if self.viewer is not None:
                    self.viewer(res, self.q, {"target": target} if target is not None else {},
                                [f"{self.state}  attempt {self.attempt}",
                                 f"e_pos {info.get('e_pos', 0) * 1000:.1f} mm  e_yaw {math.degrees(info.get('e_yaw', 0)):.1f} deg",
                                 f"cube {res.cube_source} lost {res.lost}{' FROZEN' if res.frozen else ''}  percep {res.ms:.0f} ms",
                                 "SPACE/ESC/q = E-STOP"])
                t_next += self.dt
                sl = t_next - now()
                if sl > 0:
                    time.sleep(sl)
                else:
                    t_next = now()
        finally:
            self.log.close()

    def _log(self, res, target, yaw_t, info, q_sent, loop_ms):
        T = self.kin.fk(self.q[:5])
        row = dict(t=time.time(), state=self.state, attempt=self.attempt,
                   tcp_x=T[0, 3], tcp_y=T[1, 3], tcp_z=T[2, 3], tcp_yaw_deg=math.degrees(self.kin.tcp_yaw(T)),
                   e_pos_mm=info.get("e_pos", float("nan")) * 1000, e_yaw_deg=math.degrees(info.get("e_yaw", float("nan"))),
                   ik_res_mm=info.get("ik_res", float("nan")) * 1000, tilt_deg=info.get("tilt", float("nan")),
                   cube_score=res.cube_score, cube_src=res.cube_source, frozen=int(res.frozen),
                   percep_ms=res.ms, loop_ms=loop_ms, **self.hyb_info)
        for j, v in zip(ALL_JOINTS, self.q):
            row[f"q_{j}"] = float(v)
        if q_sent is not None:
            for j, v in zip(ALL_JOINTS, q_sent):
                row[f"cmd_{j}"] = float(v)
        if target is not None:
            row.update(tgt_x=target[0], tgt_y=target[1], tgt_z=target[2])
        if yaw_t is not None:
            row["tgt_yaw_deg"] = math.degrees(yaw_t)
        if res.cube is not None:
            row.update(cube_x=res.cube[0], cube_y=res.cube[1], cube_z=res.cube[2], cube_yaw_deg=math.degrees(res.cube[3]))
        if res.tray is not None:
            row.update(tray_x=res.tray[0], tray_y=res.tray[1], tray_z=res.tray[2])
        self.log.row(**row)

    def handle_estop(self) -> bool:
        """Hold position, then wait for: h = safe home, c = continue (re-search), x = exit holding torque."""
        self.arm.hold()
        print(f"[E-STOP] holding position ({self.estop.reason}).  h = safe-home, c = continue, x = exit (torque stays on)",
              flush=True)
        while True:
            k = self.estop.pop_key()
            if self.viewer is not None:
                key = cv2.waitKey(50) & 0xFF
                if key != 255:
                    k = chr(key)
            else:
                time.sleep(0.05)
            if k == "h":
                self.estop.reset()
                safe_home(self.arm, self.kin, self.safety, self.estop, self.cfg)
                return False
            if k == "c":
                self.estop.reset()
                self.q = self.arm.read()
                self.pbvs.reset(self.q)
                self.grip_cmd = float(self.q[5])
                self.goto("SEARCH", "(continue after e-stop)")
                return True
            if k == "x":
                return False
