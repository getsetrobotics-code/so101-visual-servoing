"""Everything about the target object comes from its CAD file (objects.object_mesh):
height, footprint, which side the jaws close across, yaw symmetry, grasp height, and whether it
fits in the gripper. Swap the STL (and the text query) to pick a different object.

Assumption: the STL's +z is "up" when the object rests on the table (true for cube_25mm.stl).

SO-101 jaw geometry (from so101_new_calib.urdf): the moving jaw swings open along tool -x; the TCP
(gripper_frame_link) is where the jaws meet when closed = the fixed jaw's inner face. So the jaws close
along tool x, and with robot.fixed_jaw_at_tcp the TCP goes half the object width to the fixed-jaw side
of the object centre: TCP = centre + x_tool * width/2.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .common import topdown_R
from .perception import load_stl


class ObjectModel:
    def __init__(self, cfg):
        o, r = cfg.objects, cfg.robot
        units = o.get("object_mesh_units", "auto")
        raw = load_stl(o["object_mesh"], "m")
        if units == "auto":
            units = "mm" if np.ptp(raw, axis=0).max() > 1.0 else "m"
        self.units = units
        self.pts = raw * (0.001 if units == "mm" else 1.0)
        self.size = np.ptp(self.pts, axis=0)
        self.height = float(self.size[2])
        # footprint: minimum-area rectangle of the CAD projected on the table
        (_, _), (a, b), ang = cv2.minAreaRect((self.pts[:, :2] * 1e5).astype(np.float32))
        a, b = a / 1e5, b / 1e5
        self.width, self.length = float(min(a, b)), float(max(a, b))
        # direction (CAD frame) along which the jaws must close = across the narrow side
        ang = math.radians(ang)
        self.close_dir_yaw = ang if a <= b else ang + math.pi / 2
        sym = o.get("object_symmetry_deg", "auto")
        if sym == "auto":
            sym = 90.0 if (self.length - self.width) / self.length < 0.05 else 180.0
        self.sym_deg = float(sym)
        self.sym = math.radians(self.sym_deg)
        # tool yaws giving the same grasp repeat every 180 deg (either jaw on either face),
        # every 90 deg for a square footprint
        self.tool_period = math.pi / 2 if self.sym_deg <= 90.0 else math.pi
        depth = min(self.height * o.get("grasp_height_frac", 0.5), o.get("max_grasp_depth_m", 0.03))
        self.grasp_z_rel = self.height - depth  # TCP height above the table when grasping
        self.fixed_jaw_at_tcp = bool(r.get("fixed_jaw_at_tcp", True))
        self.max_width = float(r.get("gripper_max_width_m", 0.06))
        self.clearance = float(r.get("gripper_clearance_m", 0.01))

    def describe(self) -> str:
        return (f"object {self.size[0] * 1000:.1f} x {self.size[1] * 1000:.1f} x {self.size[2] * 1000:.1f} mm "
                f"(STL units {self.units}), grasp across {self.width * 1000:.1f} mm, yaw symmetry {self.sym_deg:.0f} deg, "
                f"TCP {self.grasp_z_rel * 1000:.1f} mm above the table at the grasp")

    def fits_gripper(self) -> tuple[bool, str]:
        need = self.width + self.clearance
        if need > self.max_width:
            return False, (f"object is {self.width * 1000:.0f} mm across its narrow side; with "
                           f"{self.clearance * 1000:.0f} mm clearance that exceeds robot.gripper_max_width_m "
                           f"{self.max_width * 1000:.0f} mm")
        return True, ""

    def tool_yaw_for(self, obj_yaw: float) -> float:
        """Tool yaw (jaws closing along tool x) for an object at obj_yaw (one of the equivalents)."""
        return obj_yaw + self.close_dir_yaw

    def tcp_xy(self, obj_xy, tool_yaw: float) -> np.ndarray:
        """Where the TCP goes in x, y for this object centre and tool yaw."""
        if not self.fixed_jaw_at_tcp:
            return np.asarray(obj_xy, float)[:2].copy()
        x_tool = topdown_R(tool_yaw)[:, 0]
        return np.asarray(obj_xy, float)[:2] + x_tool[:2] * self.width / 2
