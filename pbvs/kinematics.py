"""FK / IK through LeRobot's RobotKinematics (placo) on the SO-101 URDF.

Joint angles are LeRobot degrees (use_degrees=True, 0 = middle of the calibrated range), which is the
convention so101_new_calib.urdf was made for. The URDF's meshes are not needed for kinematics, so a
mesh-free copy is written next to the config (placo refuses to load a URDF with missing meshes).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .common import ARM_JOINTS, ROOT, make_T, resolve, topdown_R, tool_yaw


def kin_urdf(src: str | Path) -> Path:
    src = resolve(src)
    dst = ROOT / "config" / "so101_kin.urdf"
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        s = src.read_text()
        s = re.sub(r"<visual>.*?</visual>", "", s, flags=re.S)
        s = re.sub(r"<collision>.*?</collision>", "", s, flags=re.S)
        dst.write_text(s)
    return dst


def calibrated_limits_deg(robot_id: str) -> dict[str, tuple[float, float]]:
    """Joint ranges in LeRobot degrees from the LeRobot calibration file (read only)."""
    f = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{robot_id}.json"
    cal = json.loads(f.read_text())
    out = {}
    for j in ARM_JOINTS:
        lo, hi = cal[j]["range_min"], cal[j]["range_max"]
        mid = (lo + hi) / 2
        out[j] = ((lo - mid) * 360 / 4095, (hi - mid) * 360 / 4095)
    return out


class Kinematics:
    def __init__(self, cfg, joint_margin_deg: float | None = None):
        from lerobot.model.kinematics import RobotKinematics

        r = cfg.robot
        self.k = RobotKinematics(str(kin_urdf(r["urdf"])), r["tool_frame"], ARM_JOINTS)
        self.robot, self.solver = self.k.robot, self.k.solver
        self.tcp = np.array(r.get("tcp_offset_m", [0, 0, 0]), float)
        self.marker = np.array(r.get("marker_offset_m", [0, 0, 0]), float)
        self.jaw_yaw = np.deg2rad(r.get("jaw_yaw_offset_deg", 0.0))
        margin = cfg.safety["joint_margin_deg"] if joint_margin_deg is None else joint_margin_deg
        # joint limits = URDF limits intersected with the calibrated ranges, minus a margin
        cal = calibrated_limits_deg(r["id"])
        self.lim = np.zeros((5, 2))
        for i, j in enumerate(ARM_JOINTS):
            ulo, uhi = np.rad2deg(self.robot.get_joint_limits(j)) if hasattr(self.robot, "get_joint_limits") else (-180, 180)
            lo, hi = max(ulo, cal[j][0]) + margin, min(uhi, cal[j][1]) - margin
            self.lim[i] = (lo, hi)
            try:
                self.robot.set_joint_limits(j, np.deg2rad(lo), np.deg2rad(hi))
            except Exception:
                pass
        try:
            self.solver.enable_joint_limits(True)
            self.solver.enable_velocity_limits(False)
        except Exception:
            pass
        self.solver.dt = 0.01
        self.task = self.k.tip_frame

    # ---------------------------------------------------------------- FK
    def fk_flange(self, q5) -> np.ndarray:
        return self.k.forward_kinematics(np.asarray(q5, float)[:5]).copy()

    def fk(self, q5) -> np.ndarray:
        """TCP pose (4x4) in base frame."""
        T = self.fk_flange(q5)
        T[:3, 3] = T[:3, :3] @ self.tcp + T[:3, 3]
        return T

    def marker_point(self, q5) -> np.ndarray:
        T = self.fk_flange(q5)
        return T[:3, :3] @ self.marker + T[:3, 3]

    def tcp_yaw(self, T) -> float:
        return tool_yaw(T[:3, :3]) - self.jaw_yaw

    # ---------------------------------------------------------------- IK
    def _solve(self, q_seed, T, ori_weight, iters):
        q = np.clip(np.asarray(q_seed, float)[:5], self.lim[:, 0], self.lim[:, 1])
        for i, j in enumerate(ARM_JOINTS):
            self.robot.set_joint(j, np.deg2rad(q[i]))
        self.robot.update_kinematics()
        self.task.T_world_frame = T
        self.task.configure(self.k.target_frame_name, "soft", 1.0, ori_weight)
        for _ in range(iters):
            self.solver.solve(True)
            self.robot.update_kinematics()
            Tc = self.robot.get_T_world_frame(self.k.target_frame_name)
            if np.linalg.norm(Tc[:3, 3] - T[:3, 3]) < 2e-4 and ori_weight < 0.1:
                break
        q = np.rad2deg([self.robot.get_joint(j) for j in ARM_JOINTS])
        return np.clip(q, self.lim[:, 0], self.lim[:, 1])

    def ik_topdown(self, q_seed, p_tcp, yaw_rad, iters=30, max_tilt_deg=3.0, pos_tol=0.002):
        """Joint angles putting the TCP at p_tcp, approaching straight down, jaws at yaw.
        With this URDF the SO-101 can point straight down only up to TCP z ~ 0.08 m (wrist_flex
        limit), so when max_tilt_deg allows it a position-first solution with a tilted gripper is
        returned instead (used for lift / transit / place, never for the grasp descent).
        Returns (q5_deg, position_residual_m, tilt_deg)."""
        R = topdown_R(yaw_rad + self.jaw_yaw)
        p_tcp = np.asarray(p_tcp, float)
        T = make_T(R, p_tcp - R @ self.tcp)
        best = None
        # local solve from the seed first (continuity); canonical seeds only if that gets stuck
        pan = -np.rad2deg(np.arctan2(p_tcp[1], p_tcp[0]))
        roll = np.rad2deg(yaw_rad) - pan
        for k, seed in enumerate([q_seed, [pan, 0, 0, 90, roll], [pan, -30, 30, 90, roll], [pan, 30, -30, 90, roll]]):
            q = self._solve(seed, T, 0.5, iters)
            Tq = self.fk(q)
            res = float(np.linalg.norm(Tq[:3, 3] - p_tcp))
            tilt = float(np.rad2deg(np.arccos(np.clip(-Tq[2, 2], -1, 1))))
            if best is None or res + 0.001 * tilt < best[1] + 0.001 * best[2]:
                best = (q, res, tilt)
            if res <= pos_tol and tilt <= 1.0:
                break
        q, res, tilt = best
        if res > pos_tol and max_tilt_deg > 5.0:
            q2 = self._solve(q, T, 0.02, iters)
            T2 = self.fk(q2)
            # the TCP offset rotates with the tool: re-aim the flange so the TCP lands on p_tcp
            for _ in range(3):
                T[:3, 3] += p_tcp - T2[:3, 3]
                q2 = self._solve(q2, T, 0.02, iters)
                T2 = self.fk(q2)
            res2 = float(np.linalg.norm(T2[:3, 3] - p_tcp))
            tilt2 = float(np.rad2deg(np.arccos(np.clip(-T2[2, 2], -1, 1))))
            if res2 < res and tilt2 <= max_tilt_deg:
                return q2, res2, tilt2
        return q, res, tilt

    def within_limits(self, q5) -> bool:
        q = np.asarray(q5)[:5]
        return bool(np.all(q >= self.lim[:, 0] - 1e-6) and np.all(q <= self.lim[:, 1] + 1e-6))
