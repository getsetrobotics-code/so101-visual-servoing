"""cuMotion trajectory generation and execution on the SO-101.

``TrajectoryOptimizer`` produces an optimal-time, jerk-limited, collision-free trajectory to a
tool pose or a joint target.  Execution sends the time-parameterised positions to the Feetech bus
through the existing ``Safety`` filter (joint limits, per-tick speed/acceleration) and watches the
tracking error, servo health and e-stop.

The final grasp descent is not planned here: once the tool is close to the cube the wrist camera
servos the last centimetres with the project's PBVS controller (see run.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from pbvs.common import now

try:
    import cumotion
except ImportError:
    cumotion = None


@dataclass
class Plan:
    trajectory: object
    q0_deg: np.ndarray
    q_end_deg: np.ndarray
    duration: float
    label: str
    status: str = "SUCCESS"


class Planner:
    def __init__(self, cfg, robot, scene, verbose: bool = True):
        if cumotion is None:
            raise RuntimeError("cumotion is not installed")
        self.cfg, self.robot, self.scene = cfg, robot, scene
        self.tool = robot.tool_frame
        self.config = cumotion.create_default_trajectory_optimizer_config(robot.desc, self.tool, scene.view)
        self.opt = cumotion.create_trajectory_optimizer(self.config)
        self.time_scale = float(cfg.cumotion.get("trajectory_time_scale", 1.15))
        self.rate_hz = float(cfg.control.get("rate_hz", 30.0))
        self.dt = 1.0 / self.rate_hz
        self.track_tol = float(cfg.cumotion.get("max_tracking_error_deg", 12.0))
        self.start_tol = float(cfg.cumotion.get("max_start_error_deg", 6.0))
        if verbose:
            print("[cumotion] trajectory optimizer ready")

    # ------------------------------------------------------------------ planning
    def _finish(self, res, q0_deg, label: str):
        status = str(res.status()).split(".")[-1]
        if status != "SUCCESS":
            return None, status
        traj = res.trajectory()
        d = traj.domain()
        q_end = self.robot.to_deg(traj.eval(d.upper))
        if self.scene.plan_collisions(traj):
            return None, "IN_COLLISION"
        return Plan(traj, self.robot.to_deg(traj.eval(d.lower)), q_end, float(d.upper - d.lower), label, status), status

    def plan_pose(self, q0_deg, T, label: str = "pose", orientation: str = "terminal",
                  translation: str = "target"):
        """Plan to a tool pose.  orientation: terminal | constant | none."""
        if cumotion is None:
            return None, "NO_CUMOTION"
        q0 = self.robot.clip(q0_deg)
        p = np.asarray(T, float)[:3, 3]
        if translation == "linear":
            tc = cumotion.TrajectoryOptimizer.TranslationConstraint.linear_path_constraint(p)
        else:
            tc = cumotion.TrajectoryOptimizer.TranslationConstraint.target(p)
        R = self.robot.rotation(np.asarray(T, float)[:3, :3])
        if orientation == "terminal":
            oc = cumotion.TrajectoryOptimizer.OrientationConstraint.terminal_target(R)
            target = cumotion.TrajectoryOptimizer.TaskSpaceTarget(tc, oc)
        elif orientation == "constant":
            oc = cumotion.TrajectoryOptimizer.OrientationConstraint.constant()
            target = cumotion.TrajectoryOptimizer.TaskSpaceTarget(tc, oc)
        else:
            target = cumotion.TrajectoryOptimizer.TaskSpaceTarget(tc)
        t0 = time.perf_counter()
        res = self.opt.plan_to_task_space_target(self.robot.to_rad(q0), target)
        plan, status = self._finish(res, q0, label)
        if plan is not None:
            plan.duration = float(plan.duration)
        self._last_plan_s = time.perf_counter() - t0
        if plan is None and status != "SUCCESS":
            print(f"[cumotion] {label}: {status} ({self._last_plan_s * 1000:.0f} ms)")
        elif plan is not None:
            print(f"[cumotion] {label}: {plan.duration:.2f} s, planned in {self._last_plan_s * 1000:.0f} ms")
        return plan, status

    def plan_joint(self, q0_deg, q_goal_deg, label: str = "joint"):
        if cumotion is None:
            return None, "NO_CUMOTION"
        q0 = self.robot.clip(q0_deg)
        qg = self.robot.clip(q_goal_deg)
        t0 = time.perf_counter()
        res = self.opt.plan_to_cspace_target(self.robot.to_rad(q0),
                                             cumotion.TrajectoryOptimizer.CSpaceTarget(self.robot.to_rad(qg)))
        plan, status = self._finish(res, q0, label)
        self._last_plan_s = time.perf_counter() - t0
        if plan is None:
            print(f"[cumotion] {label}: {status} ({self._last_plan_s * 1000:.0f} ms)")
        else:
            print(f"[cumotion] {label}: {plan.duration:.2f} s, planned in {self._last_plan_s * 1000:.0f} ms")
        return plan, status

    # ------------------------------------------------------------------ execution
    def execute(self, plan: Plan, arm, safety, estop, grip: float, viewer=None) -> bool:
        """Play a plan on the arm.  False = stopped (e-stop, tracking error, planning mismatch)."""
        q_meas = arm.read()
        err0 = float(np.max(np.abs(q_meas[:5] - plan.q0_deg)))
        if err0 > self.start_tol:
            print(f"[cumotion] {plan.label}: arm moved {err0:.1f} deg since planning - not executing")
            return False
        safety.reset_motion()
        q_prev = q_meas[:5].copy()
        d = plan.trajectory.domain()
        span = max(d.upper - d.lower, 1e-6)
        t_start = now()
        next_tick = t_start
        n = 0
        try:
            while True:
                if estop.triggered:
                    arm.hold()
                    print(f"[cumotion] {plan.label}: e-stop - holding")
                    return False
                elapsed = (now() - t_start) / max(self.time_scale, 1e-6)
                t = d.lower + min(elapsed, span)
                q_des = self.robot.to_deg(plan.trajectory.eval(t))
                q_safe = safety.filter(q_des, q_prev)
                arm.send(np.r_[q_safe, grip])
                q_prev = q_safe
                n += 1
                if n % 3 == 0:
                    q_now = arm.read()
                    err = float(np.max(np.abs(q_now[:5] - q_des)))
                    if err > self.track_tol:
                        arm.hold()
                        print(f"[cumotion] {plan.label}: tracking error {err:.1f} deg - holding")
                        return False
                safety.check_health(arm, estop)
                if viewer is not None:
                    viewer()
                if elapsed >= span:
                    break
                next_tick += self.dt
                time.sleep(max(0.0, next_tick - now()))
        except Exception as e:
            arm.hold()
            print(f"[cumotion] {plan.label}: execution aborted ({e}) - holding")
            return False
        # send the exact final configuration and let the servos settle
        q_end = safety.filter(plan.q_end_deg, q_prev)
        arm.send(np.r_[q_end, grip])
        time.sleep(0.25)
        q_now = arm.read()
        err = float(np.max(np.abs(q_now[:5] - plan.q_end_deg)))
        safety.reset_motion()
        if err > self.track_tol:
            print(f"[cumotion] {plan.label}: final error {err:.1f} deg (planned pose not reached)")
            return False
        return True
