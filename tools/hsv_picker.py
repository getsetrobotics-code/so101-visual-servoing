#!/usr/bin/env python3
"""Click on the cube (or the gripper sticker) in the live image to print its HSV and a suggested
range for config.yaml (perception.object_hsv_lo/hi or gripper_marker.hsv_lo/hi). q to quit."""
import _path  # noqa: F401
import cv2
import numpy as np

from pbvs.camera import Camera
from pbvs.common import load_config

cfg = load_config()
cam = Camera(cfg)
samples = []
state = {"img": None}


def on_mouse(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN and state["img"] is not None:
        hsv = cv2.cvtColor(state["img"][max(0, y - 3):y + 4, max(0, x - 3):x + 4], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        samples.extend(hsv.tolist())
        s = np.array(samples)
        lo = np.maximum([0, 0, 0], np.percentile(s, 5, 0) - [4, 40, 40]).astype(int)
        hi = np.minimum([179, 255, 255], np.percentile(s, 95, 0) + [4, 40, 40]).astype(int)
        print(f"pixel ({x},{y}) HSV {hsv.mean(0).astype(int).tolist()}  -> suggested lo {lo.tolist()} hi {hi.tolist()}")


cv2.namedWindow("hsv picker (click, r = reset, q = quit)", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("hsv picker (click, r = reset, q = quit)", on_mouse)
idx = -1
while True:
    f = cam.wait_new(idx)
    idx = f.idx
    state["img"] = f.bgr
    cv2.imshow("hsv picker (click, r = reset, q = quit)", f.bgr)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("r"):
        samples.clear()
cam.close()
