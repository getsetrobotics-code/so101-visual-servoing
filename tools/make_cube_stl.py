#!/usr/bin/env python3
"""Write assets/cube.stl (binary, mm) for a cube of the given edge length if you have no CAD file."""
import argparse
import struct

import _path  # noqa: F401
import numpy as np

from pbvs.common import load_config, resolve

ap = argparse.ArgumentParser()
ap.add_argument("--size-mm", type=float, required=True, help="edge length in mm")
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = load_config()
s = a.size_mm
out = resolve(a.out or f"assets/cube_{s:g}mm.stl")
v = np.array([[x, y, z] for x in (0, s) for y in (0, s) for z in (0, s)], float)
faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
tris = [(f[0], f[1], f[2]) for f in faces] + [(f[0], f[2], f[3]) for f in faces]
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "wb") as fh:
    fh.write(b"so101_pbvs cube".ljust(80, b" "))
    fh.write(struct.pack("<I", len(tris)))
    for t in tris:
        p = v[list(t)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= np.linalg.norm(n)
        fh.write(struct.pack("<12fH", *n, *p.ravel(), 0))
print(f"wrote {out}: {s:.1f} mm cube - point objects.object_mesh at it")
