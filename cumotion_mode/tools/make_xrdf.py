#!/usr/bin/env python3
"""Build the cuMotion XRDF (collision-sphere model) for the SO-101 from its URDF + STL meshes.

cuMotion needs two files for a robot: the URDF (kinematics) and an XRDF (collision spheres,
c-space, acceleration/jerk limits, tool frame).  The SO-101 URDF has no usable collision
primitive, so this script fits spheres to the real collision meshes with cuMotion's own
``generate_collision_spheres`` and writes the XRDF.

The generated XRDF is committed (``cumotion_mode/so101.xrdf``); run this only when the URDF or the
geometry changes.

    python cumotion_mode/tools/make_xrdf.py --urdf ~/Downloads/so101_vs/assets/so101_new_calib.urdf \
        --mesh-dir /tmp/so101_meshes --fetch --out cumotion_mode/so101.xrdf

Meshes are not committed.  ``--fetch`` downloads the missing SO-101 STLs from the upstream
SO-ARM100 repository (TheRobotStudio/SO-ARM100).
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

UPSTREAM = "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101/assets"

# joint order of LeRobot / the URDF chain (shoulder_pan -> wrist_roll)
CSPACE = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# the jaw is driven by the `gripper` joint, which is not in the c-space; its pose is not
# modelled (it changes with the opening), so it is left out of the collision geometry.
EXCLUDE_LINKS = {"moving_jaw_so101_v1_link"}


def rpy_R(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def read_stl(path: Path) -> np.ndarray:
    """Return triangles (n, 3, 3) from a binary or ASCII STL."""
    b = path.read_bytes()
    if len(b) >= 84:
        n = int(np.frombuffer(b, dtype="<u4", count=1, offset=80)[0])
        if 84 + n * 50 == len(b):
            rec = np.frombuffer(b, dtype=np.uint8, count=n * 50, offset=84).reshape(-1, 50)
            return rec[:, 12:48].copy().view(np.float32).reshape(-1, 3, 3).astype(np.float64)
    verts = []
    for line in b.decode("ascii", errors="ignore").splitlines():
        p = line.split()
        if len(p) == 4 and p[0] == "vertex":
            verts.append([float(v) for v in p[1:]])
    if not verts:
        raise ValueError(f"{path}: not a readable STL")
    return np.asarray(verts, float).reshape(-1, 3, 3)


def mesh_path(filename: str, urdf: Path, mesh_dir: Path) -> Path | None:
    """The URDF says e.g. 'assets/base.stl'; tolerate both layouts seen in the wild."""
    cands = [mesh_dir / Path(filename).name, urdf.parent / filename, urdf.parent.parent / filename,
             urdf.parent / Path(filename).name]
    for c in cands:
        if c.exists():
            return c
    return None


def fetch(name: str, mesh_dir: Path) -> Path:
    mesh_dir.mkdir(parents=True, exist_ok=True)
    dst = mesh_dir / Path(name).name
    if not dst.exists():
        print(f"  fetching {dst.name}")
        urllib.request.urlretrieve(f"{UPSTREAM}/{dst.name}", dst)
    return dst


def spheres_for_link(link: ET.Element, urdf: Path, mesh_dir: Path, fetch_missing: bool,
                     overshoot: float, max_spheres: int) -> list[tuple[np.ndarray, float]]:
    import cumotion

    out: list[tuple[np.ndarray, float]] = []
    for col in link.findall("collision"):
        mesh = col.find("geometry/mesh")
        if mesh is None:
            continue
        fn = mesh.get("filename", "")
        if not fn.lower().endswith(".stl"):
            print(f"  {link.get('name')}: skipping non-STL collision {fn}")
            continue
        path = mesh_path(fn, urdf, mesh_dir)
        if path is None and fetch_missing:
            path = fetch(fn, mesh_dir)
        if path is None:
            print(f"  {link.get('name')}: missing mesh {fn} (use --mesh-dir or --fetch)")
            continue
        tri = read_stl(path)
        if len(tri) == 0:
            continue
        o = col.find("origin")
        xyz, R = np.zeros(3), np.eye(3)
        if o is not None:
            xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
            R = rpy_R(*[float(v) for v in o.get("rpy", "0 0 0").split()])
        v = tri.reshape(-1, 3) @ R.T + xyz
        tri_idx = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
        ss = cumotion.generate_collision_spheres(v, tri_idx, max_overshoot=overshoot,
                                                 max_num_spheres=max_spheres)
        out.extend((np.asarray(s.center, float), float(s.radius)) for s in ss)
        print(f"  {link.get('name'):26s} {Path(fn).name:38s} tris {len(tri):6d} -> {len(ss):3d} spheres")
    # drop spheres fully contained in a larger one (cuMotion checks every sphere)
    keep: list[tuple[np.ndarray, float]] = []
    for c, r in sorted(out, key=lambda z: -z[1]):
        if any(np.linalg.norm(c - c2) + r <= r2 + 1e-6 for c2, r2 in keep):
            continue
        keep.append((c, r))
    return keep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", default="~/Downloads/so101_vs/assets/so101_new_calib.urdf")
    ap.add_argument("--mesh-dir", default="~/.cache/so101_cumotion_meshes")
    ap.add_argument("--fetch", action="store_true", help="download missing STLs from SO-ARM100")
    ap.add_argument("--out", default="cumotion_mode/so101.xrdf")
    ap.add_argument("--overshoot", type=float, default=0.008, help="max sphere overshoot (m)")
    ap.add_argument("--max-spheres", type=int, default=100, help="per collision mesh")
    ap.add_argument("--accel-dps2", type=float, default=180.0)
    ap.add_argument("--jerk-dps3", type=float, default=1800.0)
    ap.add_argument("--home-deg", default="0,-95,92,78,0",
                    help="default c-space position, LeRobot degrees")
    args = ap.parse_args()

    urdf = Path(os.path.expanduser(args.urdf)).resolve()
    mesh_dir = Path(os.path.expanduser(args.mesh_dir))
    out = Path(args.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parents[2] / out

    try:
        import cumotion  # noqa: F401
    except ImportError:
        print("cumotion is not installed - run tools/install_cumotion.sh first", file=sys.stderr)
        return 1

    print(f"URDF {urdf}\nmeshes {mesh_dir}")
    root = ET.parse(urdf).getroot()
    spheres: dict[str, list[tuple[np.ndarray, float]]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if name in EXCLUDE_LINKS:
            continue
        ss = spheres_for_link(link, urdf, mesh_dir, args.fetch, args.overshoot, args.max_spheres)
        if ss:
            spheres[name] = ss
            print(f"  {name:26s} {len(ss)} spheres after thinning")

    home = np.deg2rad([float(v) for v in args.home_deg.split(",")])
    accel = np.deg2rad(args.accel_dps2)
    jerk = np.deg2rad(args.jerk_dps3)
    lines = [
        "# SO-101 collision model for cuMotion - generated by cumotion_mode/tools/make_xrdf.py.",
        "# Sphere sets are fitted to the SO-ARM100 collision STLs (max overshoot "
        f"{args.overshoot * 1000:.0f} mm).",
        "# Self-collision is not specified: the sphere model is too conservative for the folded",
        "# home pose; the joint-limit/load safety layer in pbvs/safety.py covers self collisions.",
        "format: xrdf",
        "format_version: 1.0",
        "",
        "modifiers:",
        '  - set_base_frame: "base_link"',
        "",
        "default_joint_positions:",
    ]
    for j, v in zip(CSPACE, home):
        lines.append(f"  {j}: {v:.6f}")
    lines += [
        "",
        "cspace:",
        "  joint_names:",
    ]
    lines += [f'    - "{j}"' for j in CSPACE]
    lines += [
        f"  acceleration_limits: [{', '.join(f'{accel:.6f}' for _ in CSPACE)}]",
        f"  jerk_limits: [{', '.join(f'{jerk:.6f}' for _ in CSPACE)}]",
        "",
        'tool_frames: ["gripper_frame_link"]',
        "",
        "collision:",
        '  geometry: "so101_collision"',
        "  buffer_distance:",
        "    base_link: -0.003   # the base sits on the table; it may touch/penetrate it slightly",
        "",
        "geometry:",
        "  so101_collision:",
        "    spheres:",
    ]
    for link, ss in spheres.items():
        lines.append(f'      "{link}":')
        for c, r in ss:
            lines.append(f"        - center: [{c[0]:.6f}, {c[1]:.6f}, {c[2]:.6f}]")
            lines.append(f"          radius: {r:.6f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} kB, {sum(len(v) for v in spheres.values())} spheres)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
