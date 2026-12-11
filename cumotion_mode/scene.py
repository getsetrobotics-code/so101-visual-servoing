"""cuMotion world: the table, the cube and the orange tray as cuboid obstacles.

The overhead camera supplies the cube and tray poses every frame; the wrist camera refines the
cube pose during the final approach.  Updating an obstacle is ``world.set_pose`` plus
``world_view.update()`` - no planner reconstruction is needed.
"""
from __future__ import annotations

import numpy as np

try:
    import cumotion
except ImportError:
    cumotion = None


def yaw_R(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Scene:
    def __init__(self, cfg, robot, table_z: float, pad_m: float = 0.002):
        if cumotion is None:
            raise RuntimeError("cumotion is not installed")
        self.cfg, self.robot, self.table_z, self.pad = cfg, robot, float(table_z), float(pad_m)
        self.world = cumotion.create_world()
        self.view = self.world.add_world_view()
        self._obstacles = []  # keep the Obstacle objects alive alongside their handles
        self.inspector = cumotion.create_robot_world_inspector(robot.desc, self.view)

        s = cfg.safety
        th = float(cfg.cumotion.get("table_thickness_m", 0.04))
        side = [float(s["x_range"][1] - s["x_range"][0]) + 0.6,
                float(s["y_range"][1] - s["y_range"][0]) + 0.6, th]
        centre = [0.5 * (s["x_range"][0] + s["x_range"][1]),
                  0.5 * (s["y_range"][0] + s["y_range"][1]), self.table_z - th / 2]
        self._table = self._box(side, centre, 0.0, "table")
        self._cube = None
        self._cube_size = None
        self._cube_on = False
        self._tray = None
        self._tray_on = False
        self._dirty = False
        self.update()

    # ------------------------------------------------------------------ primitives
    def _box(self, size, centre, yaw=0.0, name="obstacle"):
        o = cumotion.create_obstacle(cumotion.Obstacle.Type.CUBOID)
        o.set_attribute(cumotion.Obstacle.Attribute.SIDE_LENGTHS, np.asarray(size, float))
        pose = cumotion.Pose3(cumotion.Rotation3.from_matrix(yaw_R(yaw)), np.asarray(centre, float))
        handle = self.world.add_obstacle(o, pose)
        self._obstacles.append(o)  # the handle does not keep the Python obstacle object alive
        return handle

    def update(self):
        self.view.update()
        self._dirty = False

    # ------------------------------------------------------------------ dynamic objects
    def set_cube(self, pose4, size=None):
        """pose4 = [x, y, z_centre, yaw]; size = [length, width, height] (m)."""
        if cumotion is None:
            return
        p = np.asarray(pose4, float).ravel()
        if size is None:
            size = [self.cfg.cumotion.get("cube_size_m", 0.025)] * 2 + [self.cfg.cumotion.get("cube_height_m", 0.025)]
        size = np.asarray(size, float) + self.pad
        if self._cube is None or self._cube_size is None or np.max(np.abs(size - self._cube_size)) > 1e-6:
            if self._cube is not None:
                self.world.remove_obstacle(self._cube)
            self._cube = self._box(size, [p[0], p[1], p[2]], p[3], "cube")
            self._cube_size = size
            self._cube_on = True
        else:
            self.world.set_pose(self._cube, cumotion.Pose3(cumotion.Rotation3.from_matrix(yaw_R(p[3])),
                                                            np.array([p[0], p[1], p[2]])))
        self._dirty = True

    def set_tray(self, centre_xy, dims=None, rim_h=None, yaw=0.0):
        """centre_xy in the base frame, dims = [length, width] of the outer footprint, rim_h above table."""
        if cumotion is None:
            return
        if dims is None:
            dims = self.cfg.cumotion.get("tray_size_m", [0.16, 0.16])
        w, l = float(min(dims[0], dims[1])), float(max(dims[0], dims[1]))
        h = float(rim_h if rim_h is not None else self.cfg.objects.get("tray_height_m", 0.035))
        size = np.array([l + self.pad, w + self.pad, h], float)
        centre = [float(centre_xy[0]), float(centre_xy[1]), self.table_z + h / 2]
        if self._tray is None:
            self._tray = self._box(size, centre, yaw, "tray")
            self._tray_dims = (w, l, h)
            self._tray_on = True
        else:
            # rebuild only when the footprint changed materially, otherwise just move it
            if abs(size[0] - self._tray_dims[1]) > 0.005 or abs(size[1] - self._tray_dims[0]) > 0.005 \
                    or abs(h - self._tray_dims[2]) > 0.005:
                self.world.remove_obstacle(self._tray)
                self._tray = self._box(size, centre, yaw, "tray")
                self._tray_dims = (w, l, h)
                self._tray_on = True
            else:
                self.world.set_pose(self._tray, cumotion.Pose3(cumotion.Rotation3.from_matrix(yaw_R(yaw)),
                                                               np.array(centre)))
        self._dirty = True

    def enable_cube(self, on: bool):
        if self._cube is not None and cumotion is not None and bool(on) != self._cube_on:
            (self.world.enable_obstacle if on else self.world.disable_obstacle)(self._cube)
            self._cube_on = bool(on)
            self._dirty = True

    def enable_tray(self, on: bool):
        if self._tray is not None and cumotion is not None and bool(on) != self._tray_on:
            (self.world.enable_obstacle if on else self.world.disable_obstacle)(self._tray)
            self._tray_on = bool(on)
            self._dirty = True

    def cube_handle(self):
        return self._cube

    # ------------------------------------------------------------------ queries
    def in_collision(self, q_deg) -> bool:
        if self._dirty:
            self.update()
        return bool(self.inspector.in_collision_with_obstacle(self.robot.to_rad(q_deg)))

    def plan_collisions(self, trajectory, samples: int = 80) -> int:
        """Number of sampled configurations along a cumotion.Trajectory that hit the world."""
        if self._dirty:
            self.update()
        d = trajectory.domain()
        bad = 0
        for t in np.linspace(d.lower, d.upper, samples):
            if self.inspector.in_collision_with_obstacle(trajectory.eval(t)):
                bad += 1
        return bad
