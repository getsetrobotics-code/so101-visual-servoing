"""Safety layer: workspace box, joint limits, speed/accel limits, load/temperature/voltage watch,
keyboard e-stop, and the slow safe-home routine. Every joint command goes through Safety.filter()."""
from __future__ import annotations

import select
import sys
import termios
import threading
import time
import tty

import numpy as np

from .common import ARM_JOINTS, now


class EStop(Exception):
    pass


class KeyboardEStop:
    """SPACE / ESC / q in the terminal (or the OpenCV window via .trigger) = e-stop.
    Other keys are queued for the caller (h = home, x = exit, c = continue)."""

    def __init__(self):
        self.triggered = False
        self.reason = ""
        self.keys: list[str] = []
        self._stop = False
        self._old = None
        if sys.stdin.isatty():
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            if self._paused:
                time.sleep(0.05)
                continue
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r and not self._paused:
                self.key(sys.stdin.read(1))

    _paused = False

    def ask(self, msg: str) -> str:
        """Line input while the key thread is paused (otherwise it would eat the characters)."""
        if self._old is None:
            return input(msg)
        self._paused = True
        time.sleep(0.1)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)
        try:
            return input(msg)
        finally:
            tty.setcbreak(sys.stdin.fileno())
            self._paused = False

    def key(self, ch: str):
        if ch in (" ", "\x1b", "q"):
            self.trigger(f"key {ch!r}")
        else:
            self.keys.append(ch)

    def trigger(self, reason: str):
        if not self.triggered:
            print(f"\n[E-STOP] {reason}", flush=True)
        self.triggered, self.reason = True, reason

    def reset(self):
        self.triggered, self.reason = False, ""

    def pop_key(self):
        return self.keys.pop(0) if self.keys else None

    def close(self):
        self._stop = True
        if self._old is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)


class Safety:
    def __init__(self, cfg, kin, table_z: float):
        s = cfg.safety
        from .common import TablePlane

        self.cfg, self.kin, self.table_z = cfg, kin, table_z
        try:
            self.table = TablePlane(cfg)
        except FileNotFoundError:
            self.table = lambda xy: table_z
        self.x_range, self.y_range = s["x_range"], s["y_range"]
        self.min_above = s["min_above_table_m"]
        self.z_min = table_z + s["min_above_table_m"]
        self.z_max = s["z_max"]
        self.dt = 1.0 / cfg.control["rate_hz"]
        self.vmax = s["max_joint_speed_dps"]
        self.amax = s["max_joint_accel_dps2"]
        self.load_limit = s["load_limit_pct"] * 10  # register is 0.1 %
        self.load_s = s["load_limit_s"]
        self.temp_limit = s["temp_limit_c"]
        self.vmin = s["min_voltage_v"]
        self.grip_lim_ma = s["gripper_current_limit_ma"]
        self._v_prev = np.zeros(5)
        self._load_since: dict[str, float] = {}
        self._hot: dict[str, int] = {}
        self._last_health = 0.0

    # ------------------------------------------------------------------ targets
    def clamp_tcp(self, p) -> tuple[np.ndarray, bool]:
        q = np.array(p, float)
        q[0] = np.clip(q[0], *self.x_range)
        q[1] = np.clip(q[1], *self.y_range)
        q[2] = np.clip(q[2], self.table(q[:2]) + self.min_above, self.z_max)
        return q, bool(np.any(np.abs(q - p) > 1e-6))

    # ------------------------------------------------------------------ joints
    def filter(self, q_cmd5, q_prev5) -> np.ndarray:
        """Joint limits + per-tick speed and acceleration limits."""
        q = np.clip(np.asarray(q_cmd5, float), self.kin.lim[:, 0], self.kin.lim[:, 1])
        v = (q - q_prev5) / self.dt
        dv = np.clip(v - self._v_prev, -self.amax * self.dt, self.amax * self.dt)
        v = np.clip(self._v_prev + dv, -self.vmax, self.vmax)
        self._v_prev = v
        return q_prev5 + v * self.dt

    def reset_motion(self):
        self._v_prev = np.zeros(5)

    # ------------------------------------------------------------------ health
    def check_health(self, arm, estop: KeyboardEStop, every_s=0.25):
        t = now()
        if t - self._last_health < every_s:
            return
        self._last_health = t
        h = arm.read_health()
        load = h.get("Present_Load") or {}
        for m in ARM_JOINTS:
            v = abs(int(load.get(m, 0)))
            if v > self.load_limit:
                self._load_since.setdefault(m, t)
                if t - self._load_since[m] > self.load_s:
                    estop.trigger(f"{m} load {v / 10:.0f}% for >{self.load_s}s (collision / blocked?)")
            else:
                self._load_since.pop(m, None)
        temp = h.get("Present_Temperature") or {}
        for m, v in temp.items():
            # The STS3215 cuts out by itself at 70 C, so readings above 75 C are corrupted replies
            # (seen on these arms: single reads of 92-150 C). A real overheat must persist for 3 checks.
            if 0 < v <= 75 and v > self.temp_limit:
                self._hot[m] = self._hot.get(m, 0) + 1
                if self._hot[m] >= 3:
                    estop.trigger(f"{m} temperature {v} C > {self.temp_limit} C (3 reads in a row)")
            else:
                self._hot[m] = 0
        volt = h.get("Present_Voltage") or {}
        vals = [v / 10 for v in volt.values() if v]
        if vals and np.median(vals) < self.vmin:
            estop.trigger(f"supply voltage {np.median(vals):.1f} V < {self.vmin} V")

    def gripper_over_current(self, arm) -> bool:
        ma = arm.gripper_current_ma()
        return ma is not None and ma > self.grip_lim_ma


def move_joints(arm, safety: Safety, estop: KeyboardEStop, q_goal6, speed_dps: float, rate_hz=30,
                allow_estop=True) -> bool:
    """Slow joint-space move (cosine profile). Returns False if e-stopped (arm then holds)."""
    q0 = arm.read()
    q_goal6 = np.asarray(q_goal6, float).copy()
    q_goal6[:5] = np.clip(q_goal6[:5], safety.kin.lim[:, 0], safety.kin.lim[:, 1])
    dist = np.max(np.abs(q_goal6[:5] - q0[:5]))
    T = max(dist / speed_dps, abs(q_goal6[5] - q0[5]) / 40.0, 0.5)
    n = int(T * rate_hz)
    t_next = now()
    for i in range(1, n + 1):
        if allow_estop and estop.triggered:
            arm.hold()
            return False
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)
        arm.send(q0 + (q_goal6 - q0) * s)
        safety.check_health(arm, estop)
        t_next += 1.0 / rate_hz
        time.sleep(max(0.0, t_next - now()))
    safety.reset_motion()
    return True


def safe_home(arm, kin, safety: Safety, estop: KeyboardEStop, cfg) -> bool:
    """Lift straight up if near the table, then go slowly to the home pose."""
    print("[safe-home] going home slowly ...", flush=True)
    q = arm.read()
    T = kin.fk(q[:5])
    if T[2, 3] < safety.table(T[:2, 3]) + 0.06:
        p = T[:3, 3].copy()
        p[2] = safety.table(p[:2]) + 0.08
        p, _ = safety.clamp_tcp(p)
        q_up, res, _ = kin.ik_topdown(q[:5], p, kin.tcp_yaw(T), max_tilt_deg=60)
        if res < 0.01:
            if not move_joints(arm, safety, estop, np.r_[q_up, q[5]], cfg.safety["home_speed_dps"]):
                return False
    home = np.r_[cfg.robot["home_q_deg"], cfg.robot["home_gripper"]]
    ok = move_joints(arm, safety, estop, home, cfg.safety["home_speed_dps"])
    print("[safe-home] done" if ok else "[safe-home] interrupted - holding", flush=True)
    return ok
