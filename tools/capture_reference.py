#!/usr/bin/env python3
"""Grab a frame from the overhead camera and crop the object -> assets/object.jpg (OWLv2 image query).
Drag a tight box around the object, ENTER/SPACE to accept, c to cancel."""
import _path  # noqa: F401
import cv2

from pbvs.camera import Camera
from pbvs.common import load_config, resolve

cfg = load_config()
cam = Camera(cfg)
f = cam.wait_new(-1, 3.0)
for _ in range(10):  # let auto-exposure settle
    f = cam.wait_new(f.idx, 1.0)
cam.close()
x, y, w, h = cv2.selectROI("drag a box around the object", f.bgr, showCrosshair=True)
cv2.destroyAllWindows()
if w and h:
    pad = max(4, int(0.15 * max(w, h)))
    crop = f.bgr[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    out = resolve(cfg.objects["object_image"])
    cv2.imwrite(str(out), crop)
    print(f"saved {out} ({crop.shape[1]}x{crop.shape[0]})")
