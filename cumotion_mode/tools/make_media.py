#!/usr/bin/env python3
"""Generate the images and video used by cumotion_mode/README.md (no hardware needed).

The 3D scene and the animation are built from a real cuMotion plan for the same table, cube and
tray geometry the mode uses, so they show the actual planned segments next to the PBVS-servoed
ones.  Run from the project root:

    python cumotion_mode/tools/make_media.py

Writes to cumotion_mode/media/: pipeline.png, state_machine.png, layout.png, timeline.png,
cycle.png, cycle.gif, cycle.mp4.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (str(ROOT), str(ROOT / "autonomous"), str(ROOT / "pointcloud")):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from cumotion_mode.run import T_down, load_cfg, tool_yaw_candidates  # noqa: E402

C_PLAN = "#1f6feb"      # cuMotion plan
C_SERVO = "#e8890c"     # PBVS / placo servo
C_CUBE = "#2e9e5b"
C_TRAY = "#8b5cf6"
C_TABLE = "#c9ced6"
C_ARM = "#26313d"
C_MUTED = "#6b7280"

# the scene used for the plan (values observed on the real setup)
CUBE_XY = np.array([0.168, 0.098])
CUBE_YAW = -0.55
TRAY_XY = np.array([0.236, 0.017])
TRAY_DIMS = (0.062, 0.065)
TRAY_RIM = 0.0215
CUBE_SIZE = 0.025


# --------------------------------------------------------------------------- URDF forward kinematics
def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / max(np.linalg.norm(axis), 1e-12)
    c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    x, y, z = a
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


class UrdfArm:
    """Minimal chain FK from the SO-101 URDF, for drawing only (validated against cuMotion's FK)."""

    CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
             "gripper_frame_joint"]

    def __init__(self, path: Path):
        root = ET.parse(path).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            o, a = j.find("origin"), j.find("axis")
            xyz = np.array([float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()])
            rpy = np.array([float(v) for v in (o.get("rpy") if o is not None else "0 0 0").split()])
            self.joints[j.get("name")] = dict(
                xyz=xyz, rpy=rpy,
                axis=np.array([float(v) for v in (a.get("xyz") if a is not None else "0 0 1").split()]),
                child=j.find("child").get("link"))
        self.links = ["base_link"] + [self.joints[n]["child"] for n in self.CHAIN]

    def frames(self, q_deg) -> dict[str, np.ndarray]:
        T = np.eye(4)
        out = {"base_link": T.copy()}
        for i, name in enumerate(self.CHAIN):
            j = self.joints[name]
            G = np.eye(4)
            G[:3, :3], G[:3, 3] = _rpy(*j["rpy"]), j["xyz"]
            J = np.eye(4)
            if name != "gripper_frame_joint":
                J[:3, :3] = _axis_rot(j["axis"], math.radians(float(q_deg[i])))
            T = T @ G @ J
            out[j["child"]] = T.copy()
        return out

    def points(self, q_deg) -> np.ndarray:
        f = self.frames(q_deg)
        return np.array([f[l][:3, 3] for l in self.links])


# --------------------------------------------------------------------------- drawing helpers
def box_segments(center, size, yaw=0.0):
    sx, sy, sz = size
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    pts = (signs * [sx / 2, sy / 2, sz / 2]) @ R.T + np.asarray(center, float)
    idx = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    return [(pts[a], pts[b]) for a, b in idx], pts


def add_box_artists(ax, center, size, yaw=0.0, color=C_CUBE, lw=1.2):
    segs, _ = box_segments(center, size, yaw)
    return [ax.plot(*zip(a, b), color=color, lw=lw)[0] for a, b in segs]


def draw_tray(ax, center, dims, rim, color=C_TRAY):
    cx, cy = center
    x0, x1 = cx - dims[0] / 2, cx + dims[0] / 2
    y0, y1 = cy - dims[1] / 2, cy + dims[1] / 2
    for (xa, ya), (xb, yb) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                               ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        for z in (0.0, rim):
            ax.plot([xa, xb], [ya, yb], [z, z], color=color, lw=1.1, alpha=0.9)
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ax.plot([x, x], [y, y], [0.0, rim], color=color, lw=1.1, alpha=0.9)


def draw_table(ax, table_z, x=(-0.02, 0.34), y=(-0.18, 0.20)):
    ax.plot_surface(np.array([[x[0], x[1]], [x[0], x[1]]]),
                    np.array([[y[0], y[0]], [y[1], y[1]]]),
                    np.full((2, 2), table_z), color=C_TABLE, alpha=0.55, linewidth=0)


def segment_paths(frames):
    out, cur, key = [], [], None
    for f in frames:
        k = (f["label"], f["kind"])
        if key is not None and k != key:
            out.append((key[0], key[1], np.array(cur)))
            cur = []
        key, cur = k, cur + [f["tcp"]]
    if cur:
        out.append((key[0], key[1], np.array(cur)))
    return out


# --------------------------------------------------------------------------- the plan
def ik(kin, yaw, seed, p, tilt):
    q, _, _ = kin.ik_topdown(np.asarray(seed, float)[:5], np.asarray(p, float), yaw, max_tilt_deg=tilt)
    return np.asarray(q, float)[:5]


def build_plan(cfg):
    from cumotion_mode.planner import Planner
    from cumotion_mode.robot import So101Cumotion
    from cumotion_mode.scene import Scene
    from pbvs.common import TablePlane
    from pbvs.kinematics import Kinematics
    from pbvs.objectmodel import ObjectModel

    table, obj = TablePlane(cfg), ObjectModel(cfg)
    robot = So101Cumotion(cfg)
    scene = Scene(cfg, robot, table.mean, cfg.cumotion.get("object_pad_m", 0.002))
    planner = Planner(cfg, robot, scene)
    kin = Kinematics(cfg)

    cube = np.array([CUBE_XY[0], CUBE_XY[1], table(CUBE_XY) + obj.height / 2, CUBE_YAW])
    scene.set_cube(cube, [obj.length, obj.width, obj.height])
    scene.set_tray(TRAY_XY, TRAY_DIMS, TRAY_RIM, 0.0)
    scene.enable_cube(True)
    scene.enable_tray(True)
    scene.update()

    q0 = np.array(cfg.robot["home_q_deg"], float)
    yaw = tool_yaw_candidates(obj, CUBE_YAW, kin.tcp_yaw(kin.fk(q0)))[0]
    z_pre = table(CUBE_XY) + obj.height + float(cfg.auto.get("hover_above_m", cfg.control["pregrasp_height_m"]))
    z_lift = table(CUBE_XY) + obj.height + float(cfg.control["lift_height_m"])
    z_transit = table(TRAY_XY) + float(cfg.cumotion.tasks["transit_tcp_above_table_m"])
    z_place = table(TRAY_XY) + TRAY_RIM + float(cfg.control["place_clear_m"]) + obj.height
    z_drop = table(TRAY_XY) + TRAY_RIM + float(cfg.perception["drop_height_m"]) + obj.grasp_z_rel
    tcp_cube = obj.tcp_xy(CUBE_XY, yaw)
    tcp_tray = obj.tcp_xy(TRAY_XY, yaw)
    grasp_p = np.r_[tcp_cube, table(CUBE_XY) + obj.grasp_z_rel]

    plans, plan_ms = {}, {}

    def timed(name, fn):
        t = time.perf_counter()
        plan, _ = fn()
        plan_ms[name] = (time.perf_counter() - t) * 1000
        return plan

    plan = timed("pregrasp", lambda: planner.plan_pose(q0, T_down(np.r_[tcp_cube, z_pre], yaw), "pregrasp",
                                                       orientation="terminal"))
    plans["pregrasp"] = plan
    q = plan.q_end_deg
    scene.enable_cube(False)
    scene.update()
    plan = timed("lift", lambda: planner.plan_pose(q, T_down(np.r_[tcp_cube, z_lift], yaw), "lift"))
    plans["lift"] = plan
    q = plan.q_end_deg
    plan = timed("transit", lambda: planner.plan_pose(q, T_down(np.r_[tcp_tray, z_transit], yaw), "transit",
                                                      orientation="none"))
    plans["transit"] = plan
    q_transit = np.asarray(plan.q_end_deg, float)

    # the PBVS-servoed tail, as joint positions (top-down IK), so the retreat plan starts where the
    # arm really is after the release
    q_place = ik(kin, yaw, q_transit, np.r_[tcp_tray, z_place], 45.0)
    q_drop = ik(kin, yaw, q_place, np.r_[tcp_tray, z_drop], 45.0)
    q_climb = ik(kin, yaw, q_drop, np.r_[tcp_tray, z_drop + 0.09], 60.0)

    scene.set_cube([TRAY_XY[0], TRAY_XY[1], z_drop - obj.grasp_z_rel + obj.height / 2, yaw])
    scene.enable_tray(False)
    scene.enable_cube(True)
    scene.update()
    plan = timed("retreat", lambda: planner.plan_joint(q_climb, np.array(cfg.robot["search_q_deg"], float),
                                                       "retreat"))
    if plan is not None:
        plans["retreat"] = plan

    return dict(cfg=cfg, robot=robot, kin=kin, obj=obj, table=table, scene=scene, planner=planner,
                q0=q0, q_transit=q_transit, q_place=q_place, q_drop=q_drop, q_climb=q_climb,
                yaw=yaw, cube=cube, tcp_cube=tcp_cube, tcp_tray=tcp_tray, grasp_p=grasp_p,
                z_pre=z_pre, z_lift=z_lift, z_transit=z_transit, z_place=z_place, z_drop=z_drop,
                plans=plans, plan_ms=plan_ms)


def build_frames(info, fps=12):
    robot, kin, obj, yaw = info["robot"], info["kin"], info["obj"], info["yaw"]
    frames = []

    def add(q, label, kind, seg, cube_mode):
        T = robot.fk(np.asarray(q, float)[:5])
        frames.append(dict(q=np.asarray(q, float)[:5].copy(), tcp=T[:3, 3].copy(), R=T[:3, :3].copy(),
                           label=label, kind=kind, seg=seg, cube=cube_mode))

    def hold(q, n, label, kind, seg, cube_mode):
        for _ in range(n):
            add(q, label, kind, seg, cube_mode)

    def planned(plan, label, seg, cube_mode):
        if plan is None:
            return
        d = plan.trajectory.domain()
        lo, hi = d.lower, d.upper
        n = max(8, int(plan.duration * fps))
        for t in np.linspace(lo, hi, n):
            add(robot.to_deg(plan.trajectory.eval(t)), label, "plan", seg, cube_mode)

    def servo(q_start, p_end, label, seg, tilt, cube_mode, n=20):
        q = np.asarray(q_start, float)[:5].copy()
        p0 = robot.fk(q)[:3, 3].copy()
        for s in np.linspace(0.0, 1.0, n):
            q = ik(kin, yaw, q, p0 + (np.asarray(p_end, float) - p0) * s, tilt)
            add(q, label, "servo", seg, cube_mode)
        return q

    plans = info["plans"]
    q = info["q0"]
    hold(q, 12, "home / search pose", "plan", "home", "pick")
    planned(plans["pregrasp"], "approach (cuMotion)", "pregrasp", "pick")
    q = np.asarray(plans["pregrasp"].q_end_deg, float)
    hold(q, 6, "wrist align + descend", "servo", "align", "pick")
    q = servo(q, info["grasp_p"], "descend (PBVS)", "descend", 3.0, "pick")
    hold(q, 8, "grasp", "servo", "grasp", "held")
    planned(plans["lift"], "lift (cuMotion)", "lift", "held")
    planned(plans["transit"], "transfer (cuMotion)", "transit", "held")
    q = servo(info["q_transit"], np.r_[info["tcp_tray"], info["z_place"]], "pre-place (PBVS)", "pre_place",
              45.0, "held", n=16)
    q = servo(q, np.r_[info["tcp_tray"], info["z_drop"]], "drop (PBVS)", "drop", 45.0, "held", n=12)
    hold(q, 10, "release", "servo", "release", "tray")
    q = servo(q, np.r_[info["tcp_tray"], info["z_drop"] + 0.09], "release retreat (PBVS)", "climb",
              60.0, "tray", n=10)
    planned(plans["retreat"], "retreat (cuMotion)", "retreat", "tray")
    return frames, segment_paths(frames)


# --------------------------------------------------------------------------- diagrams
def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, title, body="", face="#ffffff", edge="#9aa3af"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=face, edgecolor=edge, lw=1.3))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10.3, weight="bold")
        if body:
            ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=8.4, linespacing=1.4)

    def arrow(x0, y0, x1, y1, color="#374151"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                     lw=1.4, color=color, shrinkA=2, shrinkB=2))

    box(0.2, 3.5, 2.3, 1.5, "Cameras", "overhead Intel F450\nRGB + monocular depth\nwrist Ausha webcam", face="#f3f4f6")
    box(3.05, 3.5, 2.55, 1.5, "Perception", "cube + tray pose\nfrom the overhead cloud\nwrist pixel residual")
    box(6.15, 3.5, 2.5, 1.5, "Collision world", "table, cube, tray\nSO-101 XRDF spheres", face="#eef4ff", edge=C_PLAN)
    box(9.3, 3.5, 3.65, 1.5, "cuMotion TrajectoryOptimizer",
        "collision-free, optimal-time\nvelocity / accel / jerk limited", face="#e8f1ff", edge=C_PLAN)
    arrow(2.5, 4.25, 3.05, 4.25)
    arrow(5.6, 4.25, 6.15, 4.25)
    arrow(8.65, 4.25, 9.3, 4.25)

    box(9.3, 1.2, 3.65, 1.6, "Execution", "time-scaled playback through\npbvs/safety.py: limits, load\nwatch, e-stop",
        face="#fff7ed", edge=C_SERVO)
    arrow(11.1, 3.5, 11.1, 2.8, color=C_PLAN)

    box(3.05, 1.2, 5.55, 1.6, "PBVS + placo IK (object-relative servo)",
        "wrist centring, descent, grasp, pre-place, drop\nneeds the cube as a free object, so it is not an\nobstacle while grasped",
        face="#fff7ed", edge=C_SERVO)
    arrow(9.3, 1.85, 8.6, 1.85, color=C_SERVO)
    box(0.2, 1.2, 2.3, 1.6, "Robot", "Feetech STS3215 bus\n5-DOF SO-101 follower", face="#f3f4f6")
    arrow(3.05, 1.85, 2.5, 1.85, color=C_SERVO)

    ax.add_patch(Rectangle((0.2, 0.5), 0.45, 0.12, facecolor=C_PLAN, edgecolor="none"))
    ax.text(0.75, 0.56, "planned by cuMotion", color=C_PLAN, fontsize=10, weight="bold", va="center")
    ax.add_patch(Rectangle((3.75, 0.5), 0.45, 0.12, facecolor=C_SERVO, edgecolor="none"))
    ax.text(4.3, 0.56, "servoed by PBVS / placo (grasp and place)", color=C_SERVO, fontsize=10,
            weight="bold", va="center")
    ax.text(9.3, 0.56, "the wrist camera closes the loop\nonly for the last centimetres", color=C_MUTED,
            fontsize=8.6, style="italic", va="center")
    ax.set_title("cuMotion mode: who plans what", fontsize=14, weight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_state_machine(path):
    states = [("WATCH", "plan"), ("APPROACH", "plan"), ("ALIGN", "servo"), ("DESCEND", "servo"),
              ("GRASP", "servo"), ("LIFT", "plan"), ("TRANSPORT", "plan"), ("PRE_PLACE", "servo"),
              ("DESCEND_PLACE", "servo"), ("RELEASE", "servo"), ("RETREAT", "plan")]
    fig, ax = plt.subplots(figsize=(13.4, 4.6))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(0.2, 4.5)
    ax.axis("off")
    w, h = 1.55, 0.72
    xs = [0.3 + i * 2.22 for i in range(6)]
    pos = {}
    for i, (name, kind) in enumerate(states):
        x, y = (xs[i], 3.05) if i < 6 else (xs[11 - i], 1.15)  # snake: row 2 runs right to left
        pos[name] = (x, y)
        face, edge = ("#e8f1ff", C_PLAN) if kind == "plan" else ("#fff7ed", C_SERVO)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1",
                                    facecolor=face, edgecolor=edge, lw=1.5))
        ax.text(x + w / 2, y + h / 2 + 0.1, name, ha="center", va="center", fontsize=9.2, weight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.17, "cuMotion" if kind == "plan" else "PBVS servo",
                ha="center", va="center", fontsize=7.5, color=edge, weight="bold")

    def arrow(a, b, rad=0.0, ls="-", color="#4b5563"):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        if abs(y0 - y1) < 1e-6:
            if x1 > x0:
                p0, p1 = (x0 + w, y0 + h / 2), (x1, y1 + h / 2)
            else:
                p0, p1 = (x0, y0 + h / 2), (x1 + w, y1 + h / 2)
        elif y1 > y0:                      # going up a row (RETREAT -> WATCH)
            p0, p1 = (x0 + w / 2, y0 + h), (x1 + w / 2, y1)
        else:                              # going down a row (LIFT -> TRANSPORT)
            p0, p1 = (x0 + w / 2, y0), (x1 + w / 2, y1 + h)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13, lw=1.3,
                                     color=color, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3))

    for i in range(5):
        arrow(states[i][0], states[i + 1][0])
    arrow("LIFT", "TRANSPORT")          # down the right side
    for i in range(6, 10):
        arrow(states[i][0], states[i + 1][0])
    arrow("RETREAT", "WATCH", rad=-0.18, ls=(0, (4, 3)), color=C_MUTED)
    ax.text(7.0, 0.55, "the dashed return is the next cycle: RETREAT folds the arm away and WATCH waits for a cube",
            fontsize=8.4, color=C_MUTED, ha="center", style="italic")
    ax.set_title("State machine: blue steps are cuMotion plans, orange steps are PBVS/placo servo",
                 fontsize=13, weight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_layout(path):
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ax.set_aspect("equal")
    ax.set_xlim(-0.10, 0.36)
    ax.set_ylim(-0.16, 0.26)
    ax.add_patch(Rectangle((0.08, -0.13), 0.22, 0.30, facecolor="#f3f4f6", edgecolor="#9aa3af", lw=1.0))
    ax.text(0.19, -0.148, "table / calibrated workspace", ha="center", fontsize=8.5, color=C_MUTED)
    ax.add_patch(Circle((0, 0), 0.30, fill=False, ec="#c3c8d0", ls=(0, (2, 3)), lw=1.0))
    ax.text(0.235, -0.075, "arm reach (r = 0.30 m)", ha="center", fontsize=8, color=C_MUTED)
    ax.add_patch(Circle((0, 0), 0.045, facecolor="#e5e7eb", edgecolor=C_ARM, lw=1.0))
    ax.plot([0], [0], marker="o", ms=5, color=C_ARM)
    ax.text(0.0, -0.058, "SO-101 base", ha="center", fontsize=9, weight="bold")

    ax.add_patch(Circle(CUBE_XY, 0.014, facecolor=C_CUBE, edgecolor="none", alpha=0.85))
    ax.text(CUBE_XY[0], CUBE_XY[1] - 0.034, "cube\n(overhead cloud)", ha="center", fontsize=8.2, color=C_CUBE)
    ax.add_patch(Rectangle(TRAY_XY - np.array(TRAY_DIMS) / 2, *TRAY_DIMS, facecolor="none",
                           edgecolor=C_TRAY, lw=1.6))
    ax.text(TRAY_XY[0], TRAY_XY[1] + 0.042, "tray\n(overhead cloud)", ha="center", fontsize=8.2, color=C_TRAY)

    cam = np.array([-0.036, 0.157])
    ax.plot(*cam, marker="s", ms=11, color=C_PLAN)
    ax.text(cam[0] - 0.012, cam[1] + 0.022, "overhead Intel F450\nFOV over the table", ha="left",
            fontsize=8.2, color=C_PLAN)
    for tx, ty in ((0.08, -0.13), (0.30, -0.13), (0.30, 0.17), (0.08, 0.17)):
        ax.plot([cam[0], tx], [cam[1], ty], color=C_PLAN, lw=0.8, alpha=0.45, ls=(0, (3, 3)))
    ax.plot([0.168, cam[0]], [0.098, cam[1]], color=C_MUTED, lw=1.0, ls=(0, (1, 2)))

    ax.annotate("wrist webcam\n(on the gripper; last-centimetre servo)", xy=(0.17, 0.07),
                xytext=(0.045, -0.10), fontsize=8.2, color=C_SERVO,
                arrowprops=dict(arrowstyle="-|>", color=C_SERVO, lw=1.0, ls=(0, (4, 3))))
    ax.set_title("Two cameras, two jobs", fontsize=14, weight="bold", loc="left")
    ax.set_xlabel("x (m, base frame)")
    ax.set_ylabel("y (m, base frame)")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_timeline(path, info):
    plans = info["plans"]
    servo_s = {"descend": 1.6, "grasp": 0.9, "pre_place": 1.6, "drop": 1.2, "climb": 0.7}
    rows = [("approach", "pregrasp", plans["pregrasp"], "plan"),
            ("wrist align + descend", "descend", None, "servo"),
            ("grasp", "grasp", None, "servo"),
            ("lift", "lift", plans["lift"], "plan"),
            ("transfer", "transit", plans["transit"], "plan"),
            ("pre-place", "pre_place", None, "servo"),
            ("drop", "drop", None, "servo"),
            ("release retreat", "climb", None, "servo"),
            ("retreat", "retreat", plans["retreat"], "plan")]
    scale = float(info["cfg"].cumotion.get("trajectory_time_scale", 1.15))
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    y, t0 = 0.0, 0.0
    for label, key, plan, kind in rows:
        dur = plan.duration * scale if plan is not None else servo_s[key]
        color = C_PLAN if kind == "plan" else C_SERVO
        ax.barh(y, dur, left=t0, height=0.55, color=color, alpha=0.88, edgecolor="none")
        note = f"{dur:.2f} s"
        if plan is not None:
            note += f"   (planned in {info['plan_ms'].get(key, 0):.0f} ms)"
        ax.text(t0 + dur + 0.08, y, note, va="center", fontsize=8.6, color="#374151")
        ax.text(-0.08, y, label, va="center", ha="right", fontsize=9.0)
        t0 += dur
        y -= 1.0
    ax.set_yticks([])
    ax.set_xlim(0, t0 + 2.1)
    ax.set_xlabel("time (s; cuMotion plans are slowed by trajectory_time_scale)")
    ax.set_title("One pick-and-place cycle: planned vs servoed", fontsize=13, weight="bold", loc="left")
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_PLAN, label="cuMotion plan"),
                       Patch(color=C_SERVO, label="PBVS / placo servo")],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_cycle(path, info, frames, paths):
    """Top view and side view of the same cycle: where the arm goes and how high."""
    from matplotlib.lines import Line2D
    table_z = float(info["table"].mean)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))

    # ---- top view (x-y)
    ax1.set_aspect("equal")
    ax1.add_patch(Rectangle((0.08, -0.13), 0.22, 0.30, facecolor="#f6f7f9", edgecolor="#9aa3af", lw=0.9))
    ax1.add_patch(Circle(CUBE_XY, 0.013, facecolor=C_CUBE, edgecolor="none", alpha=0.9))
    ax1.add_patch(Rectangle(TRAY_XY - np.array(TRAY_DIMS) / 2, *TRAY_DIMS, facecolor="none",
                            edgecolor=C_TRAY, lw=1.8))
    for label, kind, pts in paths:
        col = C_PLAN if kind == "plan" else C_SERVO
        ax1.plot(pts[:, 0], pts[:, 1], color=col, lw=2.4 if kind == "plan" else 1.8,
                 ls="-" if kind == "plan" else (0, (3, 2)), alpha=0.95)
    ax1.annotate("cube", CUBE_XY + [0.0, 0.024], fontsize=9, color=C_CUBE, ha="center")
    ax1.annotate("tray", TRAY_XY + [0.0, 0.050], fontsize=9, color=C_TRAY, ha="center")
    ax1.plot([0], [0], marker="o", ms=8, color=C_ARM)
    ax1.text(0.0, -0.028, "arm base", fontsize=8.6, ha="center", color=C_ARM)
    ax1.set_xlim(0.08, 0.30)
    ax1.set_ylim(-0.06, 0.17)
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("top view", fontsize=11.5, loc="left", weight="bold")
    ax1.grid(alpha=0.15)

    # ---- side view (x-z)
    ax2.axhline(table_z, color="#9aa3af", lw=1.4)
    ax2.fill_between([0.08, 0.30], table_z - 0.012, table_z, color="#eceff3", zorder=0)
    ax2.add_patch(Rectangle((CUBE_XY[0] - CUBE_SIZE / 2, table_z), CUBE_SIZE, CUBE_SIZE,
                            facecolor=C_CUBE, edgecolor="none", alpha=0.8))
    tx = TRAY_XY[0] - TRAY_DIMS[0] / 2
    ax2.add_patch(Rectangle((tx, table_z), TRAY_DIMS[0], TRAY_RIM, facecolor="none", edgecolor=C_TRAY, lw=1.4))
    for label, kind, pts in paths:
        col = C_PLAN if kind == "plan" else C_SERVO
        ax2.plot(pts[:, 0], pts[:, 2], color=col, lw=2.4 if kind == "plan" else 1.8,
                 ls="-" if kind == "plan" else (0, (3, 2)), alpha=0.95)
    ax2.annotate("cube", (CUBE_XY[0], table_z + CUBE_SIZE), xytext=(-28, 4), textcoords="offset points",
                 fontsize=8.6, color=C_CUBE)
    ax2.annotate("tray rim", (TRAY_XY[0], table_z + TRAY_RIM), xytext=(-46, 10), textcoords="offset points",
                 fontsize=8.6, color=C_TRAY)
    ax2.set_xlim(0.08, 0.30)
    ax2.set_ylim(table_z - 0.012, table_z + 0.105)
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("z (m)")
    ax2.set_title("side view: the heights cuMotion plans to", fontsize=11.5, loc="left", weight="bold")
    ax2.grid(alpha=0.15)
    ax2.spines[["top", "right"]].set_visible(False)

    def above(z, xy):
        return 1000.0 * (float(z) - float(info["table"](xy)))

    handles = [Line2D([0], [0], color=C_PLAN, lw=2.6, label="cuMotion plan"),
               Line2D([0], [0], color=C_SERVO, lw=2.0, ls=(0, (3, 2)), label="PBVS / placo servo")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle("One cycle: approach, lift, transfer, place and retreat", fontsize=13.5, weight="bold", x=0.01,
                 ha="left")
    fig.text(0.01, 0.03,
             f"TCP height above the table: pre-grasp {above(info['z_pre'], CUBE_XY):.0f} mm, "
             f"lift {above(info['z_lift'], CUBE_XY):.0f} mm, transfer {above(info['z_transit'], TRAY_XY):.0f} mm, "
             f"pre-place {above(info['z_place'], TRAY_XY):.0f} mm, drop {above(info['z_drop'], TRAY_XY):.0f} mm",
             fontsize=8.6, color=C_MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_animation(info, frames, paths, out_dir, fps=12):
    table_z = float(info["table"].mean)
    fig = plt.figure(figsize=(7.6, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    draw_table(ax, table_z)
    ax.set_xlim(0.085, 0.30)
    ax.set_ylim(-0.06, 0.175)
    ax.set_zlim(table_z - 0.008, 0.135)
    ax.set_box_aspect((1.45, 1.1, 0.72))
    ax.view_init(elev=26, azim=-100)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")

    for label, kind, pts in paths:
        col = C_PLAN if kind == "plan" else C_SERVO
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=2.0 if kind == "plan" else 1.5,
                ls="-" if kind == "plan" else (0, (3, 2)), alpha=0.9)
    draw_tray(ax, TRAY_XY, TRAY_DIMS, TRAY_RIM)
    pick_artists = add_box_artists(ax, np.r_[CUBE_XY, table_z + CUBE_SIZE / 2], (CUBE_SIZE,) * 3, CUBE_YAW)
    tray_artists = add_box_artists(ax, np.r_[TRAY_XY, table_z + CUBE_SIZE / 2], (CUBE_SIZE,) * 3, 0.0)

    gripper, = ax.plot([], [], [], color=C_ARM, lw=2.4, solid_capstyle="round")
    trail, = ax.plot([], [], [], color="#111827", lw=2.6, alpha=0.75)
    tcp_all = np.array([f["tcp"] for f in frames])
    held_dot, = ax.plot([], [], [], "s", color=C_CUBE, ms=8)
    title = ax.text2D(0.02, 0.96, "", transform=ax.transAxes, fontsize=10.0, weight="bold")
    fig.tight_layout()

    def upd(i):
        f = frames[i]
        # stylised two-finger gripper at the TCP (the arm itself is not drawn here); the fixed jaw
        # is at the TCP and the moving jaw one cube width away, so the cube sits between them
        p, R = f["tcp"], f["R"]
        x, z = R[:, 0] * 0.028, R[:, 2] * 0.024
        pts = np.array([p, p + z, p - x + z, p - x])
        gripper.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        trail.set_data_3d(tcp_all[:i + 1, 0], tcp_all[:i + 1, 1], tcp_all[:i + 1, 2])
        held = f["cube"] == "held"
        for a in pick_artists:
            a.set_visible(not held and f["cube"] == "pick")
        for a in tray_artists:
            a.set_visible(f["cube"] == "tray")
        if held:
            c = (f["tcp"] - f["R"][:, 0] * info["obj"].width / 2
                 + np.array([0, 0, info["obj"].height / 2 - info["obj"].grasp_z_rel]))
            held_dot.set_data_3d([c[0]], [c[1]], [c[2]])
        held_dot.set_visible(held)
        title.set_text(f"{f['label']}\n{'cuMotion plan' if f['kind'] == 'plan' else 'PBVS / placo servo'}")
        return gripper, trail, held_dot, title

    # GIF delays are stored in 1/100 s, so write every frame with the same rounded delay; the
    # stock writer varies it, which makes the repeated poses look like a stutter
    delay = max(1, round(100 / fps))
    images = []
    for i in range(len(frames)):
        upd(i)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        images.append(Image.fromarray(buf).convert("P", palette=Image.ADAPTIVE))
    images[0].save(out_dir / "cycle.gif", save_all=True, append_images=images[1:], duration=delay * 10,
                   loop=0, optimize=True)

    anim = FuncAnimation(fig, upd, frames=len(frames), interval=1000 / fps, blit=False)
    try:
        anim.save(out_dir / "cycle.mp4", writer=FFMpegWriter(fps=fps, bitrate=1800))
    except Exception as exc:
        print(f"[media] mp4 skipped: {exc}")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "cumotion_mode" / "media"))
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 13})

    cfg = load_cfg()
    info = build_plan(cfg)
    missing = [k for k, v in info["plans"].items() if v is None]
    if missing:
        print(f"[media] planning failed for {missing}; run --check first")
        return 1

    arm = UrdfArm(Path(cfg.cumotion["urdf"]).expanduser())
    for q in (np.array(cfg.robot["home_q_deg"], float), info["plans"]["pregrasp"].q_end_deg,
              info["plans"]["transit"].q_end_deg):
        d = np.linalg.norm(arm.frames(q)["gripper_frame_link"][:3, 3] - info["robot"].fk(q)[:3, 3])
        if d > 2e-3:
            print(f"[media] URDF drawing FK mismatch {d * 1000:.2f} mm")
            return 1

    frames, paths = build_frames(info, fps=args.fps)
    print(f"[media] {len(frames)} frames, {len(paths)} path segments, plan ms {info['plan_ms']}")

    fig_pipeline(out / "pipeline.png")
    fig_state_machine(out / "state_machine.png")
    fig_layout(out / "layout.png")
    fig_timeline(out / "timeline.png", info)
    fig_cycle(out / "cycle.png", info, frames, paths)
    if not args.no_video:
        fig_animation(info, frames, paths, out, fps=args.fps)
    print(f"[media] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
