#!/usr/bin/env python3
"""Hardware-free checks: FK/IK round trip over the workspace and the CAD silhouette pose fit on
synthetic masks (camera placed like an oblique overhead mount). Prints errors and timings."""
import math
import time

import _path  # noqa: F401
import cv2
import numpy as np

from pbvs.common import CameraModel, load_config, make_T
from pbvs.kinematics import Kinematics
from pbvs.objectmodel import ObjectModel
from pbvs.perception import CubePoseFitter

cfg = load_config()
rng = np.random.default_rng(0)

# --- IK round trip
kin = Kinematics(cfg)
s = cfg.safety
worst, fails, tilted, ts = 0.0, 0, 0, []
for _ in range(200):
    p = np.array([rng.uniform(*s["x_range"]), rng.uniform(*s["y_range"]), rng.uniform(0.01, 0.15)])
    yaw = rng.uniform(-math.pi / 4, math.pi / 4)
    t = time.perf_counter()
    q, res, tilt = kin.ik_topdown([0, -60, 60, 75, 0], p, yaw, max_tilt_deg=45)
    ts.append(time.perf_counter() - t)
    if res > 0.002:
        fails += 1
    elif tilt > 3:
        tilted += 1
    else:
        worst = max(worst, res)
print(f"IK: {200 - fails}/200 reachable (of which {tilted} only tilted <= 45 deg) in the box up to z 0.15, worst residual {worst * 1000:.2f} mm, "
      f"{np.mean(ts) * 1000:.2f} ms per solve")

# --- silhouette fit on synthetic data
K = np.array([[900, 0, 640], [0, 900, 352], [0, 0, 1.0]])
cam_pos = np.array([0.05, -0.35, 0.55])
look = np.array([0.22, 0.0, 0.0])
z = look - cam_pos
z /= np.linalg.norm(z)
x = np.cross(z, [0, 0, 1.0])
x /= np.linalg.norm(x)
y = np.cross(z, x)
cam = CameraModel(K, np.zeros(5), (1280, 704), make_T(np.column_stack([x, y, z]), cam_pos))
obj = ObjectModel(cfg)
print(obj.describe(), "| fits gripper:", obj.fits_gripper())
fit = CubePoseFitter(cam, obj.pts, 0.0, obj.sym_deg)
errs, yerrs, cent_errs, ts = [], [], [], []
for _ in range(30):
    gt = np.array([rng.uniform(0.12, 0.3), rng.uniform(-0.2, 0.2), rng.uniform(-math.pi / 4, math.pi / 4)])
    m = np.zeros((704, 1280), np.uint8)
    cv2.fillPoly(m, [fit._poly(*gt).astype(np.int32)], 1)
    t = time.perf_counter()
    pose, iou = fit.fit(m)
    ts.append(time.perf_counter() - t)
    errs.append(np.linalg.norm(pose[:2] - gt[:2]))
    yerrs.append(abs(math.degrees(((pose[3] - gt[2]) + obj.sym / 2) % obj.sym - obj.sym / 2)))
    M = cv2.moments(m)  # naive: mask centroid back-projected to the top face
    c = cam.backproject_to_z([[M["m10"] / M["m00"], M["m01"] / M["m00"]]], fit.h)[0]
    cent_errs.append(np.linalg.norm(c[:2] - gt[:2]))
print(f"silhouette fit: xy error mean {np.mean(errs) * 1000:.2f} mm max {np.max(errs) * 1000:.2f} mm, "
      f"yaw error mean {np.mean(yerrs):.2f} deg max {np.max(yerrs):.2f} deg, {np.mean(ts) * 1000:.0f} ms")
print(f"(naive mask-centroid on the top plane would be off by {np.mean(cent_errs) * 1000:.1f} mm on average)")
