"""cuMotion robot model for the SO-101 follower.

cuMotion takes the kinematics from a URDF and the collision geometry / c-space / limits from an
XRDF.  The URDF shipped with the arm has stale joint limits and references STL meshes that are not
needed for planning, so this module writes a copy with the calibrated limits (the same intersection
as ``pbvs.kinematics``) and without visual/collision meshes.  The XRDF (``cumotion_mode/so101.xrdf``) is
generated once from the real collision meshes by ``cumotion_mode/tools/make_xrdf.py``.

LeRobot uses degrees (0 = middle of the calibrated range) and cuMotion uses radians; all conversion
happens here so the rest of the package can stay in the project's degree convention.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from pbvs.common import ARM_JOINTS, ROOT, resolve

try:
    import cumotion
except ImportError:  # give the caller a clear message instead of a traceback
    cumotion = None


class CumotionUnavailable(RuntimeError):
    pass


def _limits_from_calibration(robot_id: str) -> dict[str, tuple[float, float]] | None:
    if not robot_id:
        return None
    f = (Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{robot_id}.json")
    if not f.exists():
        return None
    try:
        from pbvs.kinematics import calibrated_limits_deg
        return calibrated_limits_deg(robot_id)
    except Exception:
        return None


def write_cumotion_urdf(cfg) -> Path:
    """Write config/so101_cumotion.urdf: kinematics + calibrated limits, no meshes."""
    src = resolve(cfg.cumotion.get("urdf") or cfg.robot["urdf"])
    dst = ROOT / "config" / "so101_cumotion.urdf"
    margin = float(cfg.cumotion.get("joint_margin_deg", cfg.safety.get("joint_margin_deg", 4.0)))
    robot_id = cfg.cumotion.get("calibration_id", cfg.robot.get("id", ""))
    cal = _limits_from_calibration(str(robot_id))
    if cal is None:
        print(f"[cumotion] no calibration for robot id {robot_id!r}; using the URDF joint limits")

    tree = ET.parse(src)
    root = tree.getroot()
    parent = {child: parent for parent in root.iter() for child in parent}
    for el in list(root.iter()):
        if el.tag in ("visual", "collision") and el in parent:
            parent[el].remove(el)
    for el in list(root.findall("transmission")):
        root.remove(el)

    vel = np.deg2rad(float(cfg.cumotion.get("joint_velocity_dps", 45.0)))
    for joint in root.findall("joint"):
        name = joint.get("name")
        limit = joint.find("limit")
        if limit is None or name not in ARM_JOINTS:
            continue
        lo = np.rad2deg(float(limit.get("lower", -np.pi)))
        hi = np.rad2deg(float(limit.get("upper", np.pi)))
        if cal is not None and name in cal:
            lo, hi = max(lo, cal[name][0]), min(hi, cal[name][1])
        lo, hi = lo + margin, hi - margin
        if lo >= hi:  # a very narrow calibrated range: keep the middle of the URDF range
            mid = 0.5 * (lo + hi)
            lo, hi = mid - 0.5, mid + 0.5
        limit.set("lower", f"{np.deg2rad(lo):.8f}")
        limit.set("upper", f"{np.deg2rad(hi):.8f}")
        limit.set("velocity", f"{vel:.8f}")
        limit.set("effort", "10")

    dst.parent.mkdir(parents=True, exist_ok=True)
    body = ET.tostring(root, encoding="unicode")
    text = '<?xml version="1.0" encoding="utf-8"?>\n' + body + "\n"
    if not dst.exists() or dst.read_text() != text:
        dst.write_text(text)
    return dst


class So101Cumotion:
    """The SO-101 as cuMotion sees it, plus degree/radian helpers."""

    def __init__(self, cfg, verbose: bool = True):
        if cumotion is None:
            raise CumotionUnavailable(
                "the cuMotion Python package is not installed - run tools/install_cumotion.sh")
        self.cfg = cfg
        self.urdf_path = write_cumotion_urdf(cfg)
        self.xrdf_path = resolve(cfg.cumotion["xrdf"])
        if not self.xrdf_path.exists():
            raise FileNotFoundError(f"{self.xrdf_path} is missing - run cumotion_mode/tools/make_xrdf.py")
        self.desc = cumotion.load_robot_from_file(self.xrdf_path, self.urdf_path)
        self.kin = self.desc.kinematics()
        self.joint_names = [self.desc.cspace_coord_name(i) for i in range(self.desc.num_cspace_coords())]
        if self.joint_names != ARM_JOINTS:
            raise RuntimeError(f"XRDF c-space {self.joint_names} does not match {ARM_JOINTS}")
        self.tool_frame = self.desc.tool_frame_names()[0]
        self.q_default = self.desc.default_cspace_configuration()
        self.lim = np.array([[self.kin.cspace_coord_limits(i).lower,
                              self.kin.cspace_coord_limits(i).upper]
                             for i in range(len(ARM_JOINTS))])
        if verbose:
            lo = np.round(np.rad2deg(self.lim[:, 0]), 1)
            hi = np.round(np.rad2deg(self.lim[:, 1]), 1)
            print(f"[cumotion] robot ready: {self.urdf_path.name} + {self.xrdf_path.name}, "
                  f"tool {self.tool_frame}, limits " + ", ".join(f"{j} [{a}, {b}]" for j, a, b in zip(ARM_JOINTS, lo, hi)))

    # ------------------------------------------------------------------ conversions
    @staticmethod
    def to_rad(q_deg) -> np.ndarray:
        return np.deg2rad(np.asarray(q_deg, float)[:5])

    @staticmethod
    def to_deg(q_rad) -> np.ndarray:
        return np.rad2deg(np.asarray(q_rad, float)[:5])

    def clip(self, q_deg) -> np.ndarray:
        lohi = np.rad2deg(self.lim)
        return np.clip(np.asarray(q_deg, float)[:5], lohi[:, 0], lohi[:, 1])

    def within_limits(self, q_deg) -> bool:
        q = self.to_rad(q_deg)
        return bool(np.all(q >= self.lim[:, 0] - 1e-6) and np.all(q <= self.lim[:, 1] + 1e-6))

    # ------------------------------------------------------------------ geometry
    def fk(self, q_deg) -> np.ndarray:
        """Tool-frame pose (4x4) in the base frame for LeRobot joint degrees."""
        T = np.eye(4)
        T[:3, :3] = self.kin.orientation(self.to_rad(q_deg), self.tool_frame).matrix()
        T[:3, 3] = self.kin.position(self.to_rad(q_deg), self.tool_frame)
        return T

    def pose(self, T) -> "cumotion.Pose3":
        return cumotion.Pose3(cumotion.Rotation3.from_matrix(np.asarray(T, float)[:3, :3]),
                              np.asarray(T, float)[:3, 3])

    def rotation(self, R) -> "cumotion.Rotation3":
        return cumotion.Rotation3.from_matrix(np.asarray(R, float))
