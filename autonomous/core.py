"""Shared plumbing for the autonomous mode: config merge, cameras, the arm, table model, servo helpers."""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from pbvs.camera import Camera  # noqa: E402
from pbvs.common import Cfg, load_yaml, now, resolve, save_yaml, topdown_R, wrap  # noqa: E402

STATE = HERE / "state"
LOGS = HERE / "logs"


_LOCK = None


def single_instance(what: str):
    """Only one program may use the arm and cameras at a time (bus packets would interleave)."""
    import fcntl
    import os

    global _LOCK
    _LOCK = open("/tmp/so101_pbvs.lock", "a+")
    try:
        fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        _LOCK.seek(0)
        raise SystemExit(f"another so101_pbvs program is already using the arm/cameras ({_LOCK.read().strip()}); "
                         "stop it first")
    _LOCK.seek(0)
    _LOCK.truncate()
    _LOCK.write(f"pid {os.getpid()}: {what}")
    _LOCK.flush()


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(path: str | None = None) -> Cfg:
    base = yaml.safe_load(open(ROOT / "config" / "config.yaml"))
    over = yaml.safe_load(open(path or HERE / "config.yaml"))
    return Cfg(_merge(base, over))


def load_setup() -> dict | None:
    return load_yaml(STATE / "setup.yaml")


def open_cameras(cfg, wrist=True):
    top = Camera(Cfg({"camera": dict(cfg.camera)}))
    wr = Camera(Cfg({"camera": dict(cfg.wrist_camera)})) if wrist else None
    return top, wr


class Table:
    """Table height from the touch-downs made during --setup (plane fit), or a fallback."""

    def __init__(self, points=None, fallback=-0.10):
        self.points = [np.asarray(p, float) for p in (points or [])]
        self.fallback = fallback
        self.offset = 0.0

    def add(self, p):
        self.points.append(np.asarray(p, float))

    @property
    def plane(self):
        if len(self.points) < 3:
            return None
        P = np.array(self.points)
        A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
        return np.linalg.lstsq(A, P[:, 2], rcond=None)[0]

    def __call__(self, xy) -> float:
        pl = self.plane
        if pl is not None:
            return float(pl[0] * xy[0] + pl[1] * xy[1] + pl[2]) + self.offset
        if self.points:
            return float(np.mean([p[2] for p in self.points])) + self.offset
        return self.fallback

    def save(self, path):
        pl = self.plane
        z = [p[2] for p in self.points]
        save_yaml(path, dict(table_z=float(np.mean(z)), plane=[float(v) for v in pl] if pl is not None else None,
                             spread_mm=float(np.ptp(z) * 1000), points=[p.tolist() for p in self.points]))


def load_table(cfg) -> Table:
    t = load_yaml(cfg.calibration["table"])
    if t is None:
        raise FileNotFoundError("no autonomous/state/table.yaml - run  python autonomous/run.py --setup  first")
    tab = Table(t.get("points"))
    tab.offset = float(cfg.calibration.get("table_z_offset_m", 0.0))
    return tab


def natural_yaw(xy) -> float:
    """Tool yaw that needs no wrist roll at this spot (tool x roughly along -radial)."""
    return math.atan2(xy[1], xy[0])


class Mover:
    """30 Hz PBVS servo to Cartesian targets, with e-stop/health checks, used by setup and run."""

    def __init__(self, cfg, arm, kin, safety, estop, pbvs, viewer=None):
        self.cfg, self.arm, self.kin, self.safety, self.estop, self.pbvs = cfg, arm, kin, safety, estop, pbvs
        self.dt = 1.0 / cfg.control["rate_hz"]
        self.viewer = viewer
        self.grip = float(arm.read()[5])
        self.q = arm.read()
        self.last_info = {}

    def sync(self):
        self.q = self.arm.read()
        self.pbvs.reset(self.q)

    def tcp(self):
        T = self.kin.fk(self.q[:5])
        return T[:3, 3].copy(), self.kin.tcp_yaw(T)

    def idle(self):
        """Hold still (last commands stay), watch e-stop/health, refresh the view."""
        if self.estop.triggered:
            self.arm.hold()
            raise EStopHold(self.estop.reason)
        self.q = self.arm.read()
        self.safety.check_health(self.arm, self.estop)
        if self.viewer:
            self.viewer()

    def tick(self, target, yaw, vmax, tilt=3.0, grip=None):
        """One control step. Returns info dict (or raises EStopHold)."""
        if self.estop.triggered:
            self.arm.hold()
            raise EStopHold(self.estop.reason)
        self.q = self.arm.read()
        self.safety.check_health(self.arm, self.estop)
        if grip is not None:
            self.grip = grip
        q5, info = self.pbvs.step(self.q, np.asarray(target, float), yaw, vmax, tilt)
        if q5 is None:
            info["unreachable"] = True
            self.arm.send(np.r_[self.pbvs.q_cmd, self.grip])
        else:
            self.arm.send(np.r_[q5, self.grip])
        self.last_info = info
        if self.viewer:
            self.viewer()
        return info

    def go(self, target, yaw, vmax=None, tilt=3.0, tol=0.004, settle=0.25, timeout=15.0, grip=None, check=None,
           yaw_tol_deg=2.0):
        """Servo until within tol (and yaw_tol) for settle s. check(info) may return a string to abort."""
        vmax = vmax or self.cfg.control["v_max"]
        t0, ok_since = now(), None
        while now() - t0 < timeout:
            ts = now()
            info = self.tick(target, yaw, vmax, tilt, grip)
            if info.get("unreachable"):
                return "unreachable"
            if check is not None:
                why = check(info)
                if why:
                    return why
            if info["e_pos"] < tol and abs(math.degrees(info["e_yaw"])) < yaw_tol_deg:
                ok_since = ok_since or now()
                if now() - ok_since >= settle:
                    return "ok"
            else:
                ok_since = None
            time.sleep(max(0.0, self.dt - (now() - ts)))
        return "timeout"

    def gripper(self, value, seconds=0.7, stop_on_current=True):
        """Ramp the gripper while holding the arm still. Returns final reading."""
        g0 = float(self.arm.read()[5])
        t0 = now()
        p, yaw = self.tcp()
        while now() - t0 < seconds + 0.3:
            s = min(1.0, (now() - t0) / seconds)
            g = g0 + (value - g0) * s
            if stop_on_current and value < g0 and self.safety.gripper_over_current(self.arm):
                g = float(self.q[5]) - 1.0
                self.grip = g
                break
            self.grip = g
            ts = now()
            self.tick(p, yaw, 0.02)
            time.sleep(max(0.0, self.dt - (now() - ts)))
        for _ in range(8):
            ts = now()
            self.tick(p, yaw, 0.02)
            time.sleep(max(0.0, self.dt - (now() - ts)))
        return float(self.arm.read()[5])


class EStopHold(Exception):
    pass


def side_by_side(top_bgr, wrist_bgr, top_lines=(), wrist_lines=(), h=480):
    def fit(img):
        if img is None:
            return np.zeros((h, int(h * 4 / 3), 3), np.uint8)
        return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
    a, b = fit(top_bgr), fit(wrist_bgr)
    for img, lines in ((a, top_lines), (b, wrist_lines)):
        for i, ln in enumerate(lines):
            cv2.putText(img, ln, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, ln, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([a, b])
