#!/usr/bin/env python3
"""Table height in the robot base frame by touching the table with the TCP (torque off, by hand).

Close the jaws, hold the gripper POINTING STRAIGHT DOWN, and touch the table lightly with the
closed jaw tips (= gripper_frame_link, the TCP) at >= 6 spots spread over the whole workspace
(near/far, left/right), ENTER at each. A tilted gripper touches with a different point and spoils it.  Type  d  + ENTER when done.  A plane is fitted: table_z is the height
used everywhere, the tilt tells you whether the table (or the arm's base) is level.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from pbvs.common import load_config, save_yaml
from pbvs.kinematics import Kinematics
from pbvs.robot import Arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    kin = Kinematics(cfg, joint_margin_deg=0.0)
    arm = Arm(cfg, "read").connect()
    print("Torque will be switched OFF. Hold the arm, type  off  + ENTER: ", end="", flush=True)
    if input().strip().lower() != "off":
        arm.disconnect()
        return 1
    arm.torque_off()
    pts = []
    try:
        while True:
            s = input(f"[{len(pts)} points] touch the table with the TCP, ENTER = record, d = done: ").strip().lower()
            if s == "d":
                break
            q, jitter = arm.read_avg(10)
            if jitter > 0.5:
                print(f"  arm moving ({jitter:.2f} deg) - hold still and retry")
                continue
            T = kin.fk(q[:5])
            p = T[:3, 3]
            tilt = np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1)))
            if tilt > 15:
                print(f"  gripper tilted {tilt:.0f} deg from vertical - point it straight down and retry")
                continue
            pts.append(p)
            print(f"  TCP x {p[0]:.4f}  y {p[1]:.4f}  z {p[2]:.4f} m  (gripper tilt {tilt:.0f} deg)")
        if len(pts) < 3:
            print("need >= 3 points")
            return 1
        P = np.array(pts)
        A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
        (ax, ay, c), *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        resid = P[:, 2] - A @ [ax, ay, c]
        tilt = np.degrees(np.arctan(np.hypot(ax, ay)))
        tz = float(np.mean(P[:, 2]))
        print(f"\ntable_z = {tz:.4f} m (mean), spread {np.ptp(P[:, 2]) * 1000:.1f} mm, "
              f"plane tilt {tilt:.2f} deg, fit residual {np.abs(resid).max() * 1000:.1f} mm")
        if tilt > 1.0 or np.ptp(P[:, 2]) > 0.006:
            print("WARNING: > 1 deg / > 6 mm spread. Either the table is not level relative to the arm base, the"
                  " TCP was not touching, or FK is off (calibration). The code assumes a flat, level table.")
        p = save_yaml(cfg.calibration["table"], dict(table_z=tz, plane=[float(ax), float(ay), float(c)],
                                                    tilt_deg=float(tilt), points=P.tolist()))
        print(f"saved {p}")
    finally:
        print("The arm is LIMP (torque off). Rest it on the table.")
        arm.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
