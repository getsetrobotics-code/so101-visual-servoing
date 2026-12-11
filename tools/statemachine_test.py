#!/usr/bin/env python3
"""Logic test of the PBVS state machine with a stand-in arm (first-order servo lag + gravity sag,
gripper blocked by a cube) and fixed perception. Checks the code paths run to DONE and the retry on
an empty grasp. No hardware is touched. Not a simulation of the real arm's dynamics."""
import math
import types

import _path  # noqa: F401
import numpy as np

from pbvs import controller as C
from pbvs.common import load_config
from pbvs.kinematics import Kinematics
from pbvs.objectmodel import ObjectModel
from pbvs.perception import PerceptionResult
from pbvs.safety import KeyboardEStop, Safety


class FakeArm:
    mode, torque_on, connected = "control", True, True

    def __init__(self, q0, block_at=20.0):
        self.q = np.array(q0, float)
        self.goal = self.q.copy()
        self.block_at = block_at
        self.sent = 0

    def read(self):
        a = 0.35
        self.q[:5] += a * (self.goal[:5] - self.q[:5])
        self.q[1] += 0.3 * a  # sag: lift lags slightly
        g = self.q[5] + a * (self.goal[5] - self.q[5])
        self.q[5] = max(g, self.block_at) if self.block_at is not None else g
        return self.q.copy()

    def send(self, q6):
        self.goal = np.array(q6, float)
        self.sent += 1

    def hold(self):
        self.goal = self.q.copy()

    def read_health(self):
        return {}

    def gripper_current_ma(self):
        return 100.0


def run(block_at, cube_stays=False):
    cfg = load_config()
    cfg["control"]["timeouts_s"] = {k: v for k, v in cfg["control"]["timeouts_s"].items()}
    kin = Kinematics(cfg)
    safety = Safety(cfg, kin, 0.0)
    arm = FakeArm(np.r_[cfg.robot["search_q_deg"], cfg.robot["search_gripper"]], block_at)
    res = PerceptionResult(cube=np.array([0.20, 0.06, 0.01, math.radians(25)]), tray=np.array([0.17, -0.12, 0.075]),
                           lost=0, cube_px=np.array([600, 400]))
    pth = types.SimpleNamespace(latest=res, frame=None,
                                p=types.SimpleNamespace(filter=types.SimpleNamespace(reset=lambda: None),
                                                        allow_redetect=True, obj=ObjectModel(cfg)))
    estop = KeyboardEStop()
    C.time.sleep = lambda s: None  # run as fast as possible
    import pbvs.safety as S
    S.time.sleep = lambda s: None
    cfg["control"]["max_retries"] = 2
    task = C.PickPlace(cfg, arm, kin, safety, estop, pth, None, None, None, log_dir="logs/test")
    orig_goto = task.goto

    def goto(s, why=""):  # the cube leaves the table with the gripper (unless cube_stays)
        if s == "LIFT" and not cube_stays:
            res.cube = None
        if s == "SEARCH":
            res.cube = np.array([0.20, 0.06, 0.01, math.radians(25)])
        orig_goto(s, why)

    task.goto = goto
    ok = task.run()
    estop.close()
    return ok, task, arm


for block, stays, expect in ((20.0, False, True), (None, False, False), (20.0, True, False)):
    ok, task, arm = run(block, stays)
    print(f"gripper blocked at {block}, cube stays {stays}: run() -> {ok} (expected {expect}), final state {task.state}, "
          f"attempts {task.attempt}, {arm.sent} commands, log {task.log_path}")
    assert ok == expect
print("state machine test passed")
