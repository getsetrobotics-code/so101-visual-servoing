"""SO-101 follower I/O on top of LeRobot's SOFollower / FeetechMotorsBus.

Two modes:
  read    - connects the bus, never writes anything (dry-run, live readout).
  control - writes Goal_Position = Present_Position BEFORE torque comes on (no jump to a stale goal),
            then LeRobot's configure() (P gain 16, gripper torque cap), then our torque limits.
Torque OFF is only done on explicit request (hand-guided calibration) - the arm falls when limp.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .common import ALL_JOINTS, ARM_JOINTS


class CalibrationMismatch(RuntimeError):
    pass


class Arm:
    def __init__(self, cfg, mode: str = "read"):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        assert mode in ("read", "control")
        self.cfg, self.mode = cfg, mode
        rc = SOFollowerRobotConfig(port=cfg.robot["port"], id=cfg.robot["id"], use_degrees=True,
                                   disable_torque_on_disconnect=False)
        self.robot = SOFollower(rc)
        self.bus = self.robot.bus
        self.connected = False
        self.torque_on = False
        self._last_cmd: np.ndarray | None = None

    # ------------------------------------------------------------------ connect
    def connect(self, check_calibration: bool = True):
        cal_file = Path(self.robot.calibration_fpath)
        if not cal_file.exists():
            raise CalibrationMismatch(f"calibration file {cal_file} not found - check robot.id in config.yaml")
        self.bus.connect()
        self.connected = True
        if check_calibration:
            self.check_calibration()
        if self.mode == "control":
            self._enable_safely()
        return self

    def check_calibration(self):
        """Compare the servos' stored offsets/limits with the LeRobot file. Read only."""
        stored = self.bus.read_calibration()
        bad = []
        for m, c in self.robot.calibration.items():
            s = stored[m]
            if (s.homing_offset, s.range_min, s.range_max) != (c.homing_offset, c.range_min, c.range_max):
                bad.append(f"{m}: servo ({s.homing_offset},{s.range_min},{s.range_max}) "
                           f"file ({c.homing_offset},{c.range_min},{c.range_max})")
        if bad:
            raise CalibrationMismatch(
                "The servos do not hold the calibration in "
                f"{self.robot.calibration_fpath}:\n  " + "\n  ".join(bad) +
                "\nNothing was written. Either run lerobot-calibrate for this id, or (if the file is right) "
                "write it to the servos with lerobot-calibrate and press ENTER to keep the file.")

    def _enable_safely(self):
        pos = self.bus.sync_read("Present_Position", normalize=False)
        self.bus.disable_torque()
        self.bus.sync_write("Goal_Position", pos, normalize=False)
        self.robot.configure()  # LeRobot defaults (P=16, I=0, D=0, gripper caps), enables torque
        s = self.cfg.safety
        for m in ARM_JOINTS:
            self.bus.write("Torque_Limit", m, int(s["torque_limit"]))
        self.bus.write("Torque_Limit", "gripper", int(s["gripper_torque_limit"]))
        self.torque_on = True
        q = self.read()
        self._last_cmd = q.copy()

    # ------------------------------------------------------------------ IO
    def read(self) -> np.ndarray:
        """[pan, lift, elbow, wrist_flex, wrist_roll] in deg + gripper 0..100."""
        d = self.bus.sync_read("Present_Position", num_retry=2)
        return np.array([d[j] for j in ALL_JOINTS], float)

    def read_avg(self, n=8) -> tuple[np.ndarray, float]:
        qs = np.array([self.read() for _ in range(n)])
        return qs.mean(0), float(np.abs(qs - qs.mean(0)).max())

    def read_health(self) -> dict:
        out = {}
        for reg in ("Present_Load", "Present_Temperature", "Present_Voltage", "Present_Current"):
            try:
                out[reg] = self.bus.sync_read(reg, normalize=False, num_retry=1)
            except Exception as e:  # a missed packet must not kill the loop
                out[reg] = None
                out.setdefault("errors", []).append(f"{reg}: {e}")
        return out

    def gripper_current_ma(self) -> float | None:
        try:
            v = self.bus.read("Present_Current", "gripper", normalize=False, num_retry=1)
            return abs(int(v)) * 6.5  # STS3215: 6.5 mA per unit
        except Exception:
            return None

    def send(self, q6: np.ndarray):
        """Raw send of 6 targets (deg, deg, ..., gripper 0..100). Safety clamps happen in Safety."""
        if self.mode != "control" or not self.torque_on:
            raise RuntimeError("Arm not in control mode / torque off")
        self.bus.sync_write("Goal_Position", {j: float(v) for j, v in zip(ALL_JOINTS, q6)})
        self._last_cmd = np.asarray(q6, float).copy()

    def hold(self):
        """Freeze where the arm is right now."""
        if self.mode == "control" and self.torque_on:
            q = self.read()
            self.send(q)
            return q

    def torque_off(self):
        self.bus.disable_torque()
        self.torque_on = False

    def disconnect(self, release_torque=False):
        if not self.connected:
            return
        try:
            if self.mode == "control":
                for m in ALL_JOINTS:  # restore the register default (also reset by a power cycle)
                    try:
                        self.bus.write("Torque_Limit", m, 1000)
                    except Exception:
                        pass
            if release_torque:
                self.bus.disable_torque()
        finally:
            self.bus.disconnect(disable_torque=False)
            self.connected = False


def calibration_file(robot_id: str) -> Path:
    return Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{robot_id}.json"


def calibration_summary(robot_id: str) -> str:
    cal = json.loads(calibration_file(robot_id).read_text())
    return ", ".join(f"{k}:{v['range_min']}-{v['range_max']}" for k, v in cal.items())
