"""Overlay drawing for dry-run / run views."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .common import CameraModel


def draw_axes(img, cam: CameraModel, T, length=0.03, thick=2):
    P = np.array([T[:3, 3], *(T[:3, 3] + T[:3, i] * length for i in range(3))])
    if not cam.in_front(P).all():
        return
    uv = cam.project(P).astype(int)
    for i, col in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(img, tuple(uv[0]), tuple(uv[i + 1]), col, thick)


def draw_cube(img, cam, fitter, pose, color=(0, 255, 255)):
    if pose is None:
        return
    x, y, z, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    poly = fitter._poly(x, y, yaw).astype(np.int32)
    cv2.polylines(img, [poly], True, color, 2)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [x, y, z + fitter.h / 2]
    draw_axes(img, cam, T, 0.025)


def draw_point(img, cam, p, color, label="", r=6):
    if p is None or not cam.in_front(p).all():
        return
    uv = cam.project(p)[0].astype(int)
    cv2.circle(img, tuple(uv), r, color, 2)
    if label:
        cv2.putText(img, label, (uv[0] + 8, uv[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_table_grid(img, cam, table_z, xr, yr, step=0.05):
    for x in np.arange(xr[0], xr[1] + 1e-6, step):
        P = np.array([[x, yr[0], table_z], [x, yr[1], table_z]])
        if cam.in_front(P).all():
            a, b = cam.project(P).astype(int)
            cv2.line(img, tuple(a), tuple(b), (90, 90, 90), 1)
    for y in np.arange(yr[0], yr[1] + 1e-6, step):
        P = np.array([[xr[0], y, table_z], [xr[1], y, table_z]])
        if cam.in_front(P).all():
            a, b = cam.project(P).astype(int)
            cv2.line(img, tuple(a), tuple(b), (90, 90, 90), 1)


def text_block(img, lines, org=(10, 22), color=(255, 255, 255)):
    for i, ln in enumerate(lines):
        y = org[1] + 20 * i
        cv2.putText(img, ln, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, ln, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def overlay(frame_bgr, cam, perception, res, kin=None, q=None, targets=None, lines=()):
    img = frame_bgr.copy()
    if res.cube_mask is not None:
        img[res.cube_mask > 0] = (0.5 * img[res.cube_mask > 0] + [0, 90, 0]).astype(np.uint8)
    for b in res.boxes[:5]:
        x1, y1, x2, y2 = [int(v) for v in b[0]]
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 0), 1)
    s = perception.cfg.safety
    draw_table_grid(img, cam, perception.table_z, s["x_range"], s["y_range"])
    draw_cube(img, cam, perception.fitter, res.cube, (0, 0, 255) if res.frozen else (0, 255, 255))
    if res.tray_box is not None:
        x1, y1, x2, y2 = [int(v) for v in res.tray_box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
    draw_point(img, cam, res.tray, (255, 0, 255), "drop")
    if res.marker_px is not None:
        cv2.drawMarker(img, tuple(res.marker_px.astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
    if kin is not None and q is not None:
        T = kin.fk(q[:5])
        draw_axes(img, cam, T, 0.04, 2)
        draw_point(img, cam, T[:3, 3], (255, 255, 255), "tcp", 4)
    for name, p in (targets or {}).items():
        draw_point(img, cam, p, (0, 165, 255), name, 5)
    text_block(img, list(lines))
    return img
