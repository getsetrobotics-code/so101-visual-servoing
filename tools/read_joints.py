#!/usr/bin/env python3
"""READ-ONLY live readout: joint angles (LeRobot degrees), gripper 0..100, TCP from FK, gripper current,
loads, temperatures. Nothing is written to the servos (torque state is left as it is).
Use it to measure home_q_deg / search_q_deg / gripper_open / gripper_closed / gripper_empty_below and
gripper_current_limit_ma (move the arm by hand with torque off, e.g. after calibrate_table.py)."""
import argparse
import time

import _path  # noqa: F401
import numpy as np

from pbvs.common import ALL_JOINTS, load_config
from pbvs.kinematics import Kinematics
from pbvs.robot import Arm

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/config.yaml")
ap.add_argument("--hz", type=float, default=4)
a = ap.parse_args()
cfg = load_config(a.config)
kin = Kinematics(cfg, joint_margin_deg=0.0)
arm = Arm(cfg, "read").connect()
print("torque:", arm.bus.sync_read("Torque_Enable", normalize=False))
print("joint limits used (deg, calibrated range):", {j: tuple(np.round(l, 1)) for j, l in zip(ALL_JOINTS, kin.lim)})
try:
    while True:
        q = arm.read()
        T = kin.fk(q[:5])
        h = arm.read_health()
        cur = h.get("Present_Current") or {}
        load = h.get("Present_Load") or {}
        temp = h.get("Present_Temperature") or {}
        print(f"q [{', '.join(f'{v:7.1f}' for v in q[:5])}]  grip {q[5]:5.1f}  "
              f"TCP x {T[0, 3]:.3f} y {T[1, 3]:.3f} z {T[2, 3]:.3f} yaw {np.degrees(kin.tcp_yaw(T)):6.1f}  "
              f"grip_I {abs(int(cur.get('gripper', 0))) * 6.5:4.0f} mA  "
              f"load% {[round(abs(int(load.get(j, 0))) / 10) for j in ALL_JOINTS]}  "
              f"temp {[temp.get(j) for j in ALL_JOINTS]}", flush=True)
        time.sleep(1 / a.hz)
except KeyboardInterrupt:
    pass
finally:
    arm.disconnect()
