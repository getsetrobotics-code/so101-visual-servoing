"""Threaded camera grabber. RGB via V4L2 (OpenCV); RGB-D via pyrealsense2 only when --use-depth."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class Frame:
    def __init__(self, bgr, t, idx, depth_m=None):
        self.bgr, self.t, self.idx, self.depth_m = bgr, t, idx, depth_m


class V4L2Camera:
    def __init__(self, device, width, height, fps, fourcc="MJPG"):
        dev = device if not str(device).isdigit() else int(device)
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera {device} opened but gives no frames")
        self.size = (f.shape[1], f.shape[0])
        self.has_depth = False

    def read(self):
        ok, f = self.cap.read()
        return (f, None) if ok else (None, None)

    def close(self):
        self.cap.release()


class RealSenseCamera:
    """RGB + depth aligned to colour (D4xx). Only used with --use-depth."""

    def __init__(self, width, height, fps, serial="", dmin=0.15, dmax=1.5):
        import pyrealsense2 as rs  # noqa: import here, optional dependency

        self.rs = rs
        self.pipe = rs.pipeline()
        c = rs.config()
        if serial:
            c.enable_device(serial)
        c.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        c.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        prof = self.pipe.start(c)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.dmin, self.dmax = dmin, dmax
        self.size = (width, height)
        self.has_depth = True
        # NB: the RealSense colour intrinsics could replace calibrate_intrinsics; we still use intrinsics.yaml.

    def read(self):
        fs = self.align.process(self.pipe.wait_for_frames(2000))
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            return None, None
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.scale
        depth[(depth < self.dmin) | (depth > self.dmax)] = 0
        return np.asanyarray(c.get_data()).copy(), depth

    def close(self):
        self.pipe.stop()


class Camera:
    """Background thread keeps only the newest frame (no stale-frame latency)."""

    def __init__(self, cfg, use_depth=False):
        c = cfg.camera
        if use_depth:
            self.dev = RealSenseCamera(c["width"], c["height"], c["fps"], c.get("realsense_serial", ""),
                                       c.get("depth_min_m", 0.15), c.get("depth_max_m", 1.5))
        else:
            self.dev = V4L2Camera(c["device"], c["width"], c["height"], c["fps"], c.get("fourcc", "MJPG"))
        self.size = self.dev.size
        self.has_depth = self.dev.has_depth
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: Frame | None = None
        self._idx = 0
        self._stop = False
        self._fps = 0.0
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        n, t0 = 0, time.monotonic()
        while not self._stop:
            bgr, depth = self.dev.read()
            if bgr is None:
                time.sleep(0.01)
                continue
            with self._cond:
                self._idx += 1
                self._frame = Frame(bgr, time.monotonic(), self._idx, depth)
                self._cond.notify_all()
            n += 1
            if time.monotonic() - t0 > 2:
                self._fps, n, t0 = n / (time.monotonic() - t0), 0, time.monotonic()

    @property
    def fps(self):
        return self._fps

    def latest(self) -> Frame | None:
        with self._lock:
            return self._frame

    def wait_new(self, last_idx: int, timeout=1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None and self._frame.idx != last_idx, timeout)
            return self._frame

    def close(self):
        self._stop = True
        self._th.join(timeout=1)
        self.dev.close()
