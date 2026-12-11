"""Config loading, small geometry helpers, camera model (K, distortion, T_base_cam)."""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = ARM_JOINTS + ["gripper"]


# ----------------------------------------------------------------------------- config
class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v


def resolve(p: str | Path) -> Path:
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path = "config/config.yaml") -> Cfg:
    with open(resolve(path)) as f:
        return Cfg(yaml.safe_load(f))


def load_yaml(path) -> dict | None:
    p = resolve(path)
    if not p.exists():
        return None
    with open(p) as f:
        return yaml.safe_load(f)


def save_yaml(path, data: dict) -> Path:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        f.write(f"# written by so101_pbvs {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        yaml.safe_dump(data, f, sort_keys=False)
    return p


# ----------------------------------------------------------------------------- rotations
def rotz(a_rad: float) -> np.ndarray:
    c, s = math.cos(a_rad), math.sin(a_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# Tool orientation for a top-down grasp with yaw 0: tool z down, tool x along -base x
# (this is what the SO-101 URDF gives at wrist_flex = 90 deg, everything else 0).
R_DOWN = np.diag([-1.0, 1.0, -1.0])


def topdown_R(yaw_rad: float) -> np.ndarray:
    return rotz(yaw_rad) @ R_DOWN


def tool_yaw(R: np.ndarray) -> float:
    """Yaw of a (roughly) top-down tool orientation, inverse of topdown_R."""
    return math.atan2(-R[1, 0], -R[0, 0])


def wrap(a: float, period: float = 2 * math.pi) -> float:
    """Wrap to [-period/2, period/2)."""
    return (a + period / 2) % period - period / 2


def nearest_equivalent(target: float, ref: float, period: float) -> float:
    """target + k*period closest to ref."""
    return ref + wrap(target - ref, period)


def make_T(R=None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


# ----------------------------------------------------------------------------- camera model
@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]  # (w, h)
    T_base_cam: np.ndarray | None = None  # camera pose in robot base frame

    @classmethod
    def load(cls, cfg: Cfg, need_extrinsics: bool = True, frame_size: tuple[int, int] | None = None):
        intr = load_yaml(cfg.calibration["intrinsics"])
        if intr is None:
            raise FileNotFoundError("No intrinsics - run calibrate_intrinsics.py first")
        K = np.array(intr["K"], float)
        dist = np.array(intr["dist"], float).reshape(-1)
        size = (int(intr["width"]), int(intr["height"]))
        if frame_size and tuple(frame_size) != size:
            sx, sy = frame_size[0] / size[0], frame_size[1] / size[1]
            K = K.copy()
            K[0] *= sx
            K[1] *= sy
            print(f"[camera] intrinsics were calibrated at {size}, scaled to {frame_size}")
            size = tuple(frame_size)
        T = None
        ext = load_yaml(cfg.calibration["extrinsics"])
        if ext is not None:
            T = np.array(ext["T_base_cam"], float)
        elif need_extrinsics:
            raise FileNotFoundError("No extrinsics - run calibrate_extrinsics.py first")
        return cls(K, dist, size, T)

    # --- pixel <-> base frame
    def pixel_ray(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """Ray (origin, unit direction) in the base frame through undistorted pixel(s) uv (N,2)."""
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        n = cv2.undistortPoints(uv, self.K, self.dist).reshape(-1, 2)
        d_cam = np.column_stack([n, np.ones(len(n))])
        R, t = self.T_base_cam[:3, :3], self.T_base_cam[:3, 3]
        d = d_cam @ R.T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return t, d

    def backproject_to_z(self, uv, z: float) -> np.ndarray:
        """Intersect pixel ray(s) with the horizontal plane z (base frame). Returns (N,3)."""
        o, d = self.pixel_ray(uv)
        s = (z - o[2]) / np.where(np.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
        return o + d * s[:, None]

    def project(self, P_base) -> np.ndarray:
        """Project base-frame points (N,3) to pixels (N,2)."""
        P = np.asarray(P_base, float).reshape(-1, 3)
        T_cb = inv_T(self.T_base_cam)
        rvec, _ = cv2.Rodrigues(T_cb[:3, :3])
        uv, _ = cv2.projectPoints(P, rvec, T_cb[:3, 3], self.K, self.dist)
        return uv.reshape(-1, 2)

    def in_front(self, P_base) -> np.ndarray:
        P = np.asarray(P_base, float).reshape(-1, 3)
        T_cb = inv_T(self.T_base_cam)
        return (P @ T_cb[:3, :3].T + T_cb[:3, 3])[:, 2] > 0.01


class TablePlane:
    """Table height as a function of (x, y) in the base frame: the plane fitted by calibrate_table.py
    (it also absorbs a slowly varying FK height error), or the mean height if use_plane is off."""

    def __init__(self, cfg: Cfg):
        t = load_yaml(cfg.calibration["table"])
        if t is None:
            raise FileNotFoundError("No table.yaml - run calibrate_table.py first")
        self.mean = float(t["table_z"])
        self.plane = t.get("plane")
        self.use_plane = bool(cfg.calibration.get("table_use_plane", True)) and self.plane is not None
        self.offset = float(cfg.calibration.get("table_z_offset_m", 0.0))

    def __call__(self, xy) -> float:
        if not self.use_plane:
            return self.mean + self.offset
        ax, ay, c = self.plane
        return float(ax * xy[0] + ay * xy[1] + c) + self.offset


def table_z(cfg: Cfg) -> float:
    t = load_yaml(cfg.calibration["table"])
    if t is None:
        raise FileNotFoundError("No table.yaml - run calibrate_table.py first")
    return float(t["table_z"])


def now() -> float:
    return time.monotonic()
