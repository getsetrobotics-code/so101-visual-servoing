#!/usr/bin/env python3
"""Point-cloud visual servoing: the autonomous pick-and-place with the top camera turned into a metric
point cloud (monocular depth on the RGB F450, scaled by the known table).

  python pointcloud/run.py --watch     cameras + point cloud, arm read-only (s = save a .ply snapshot)
  python pointcloud/run.py --run       pick and place, the cube may be moved at any time

Needs the autonomous setup (python autonomous/run.py --setup) - nothing else.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "autonomous"))
sys.path.insert(0, str(HERE.parent))

import yaml  # noqa: E402

import core  # noqa: E402
import run as auto  # noqa: E402  (autonomous/run.py)
from pbvs.common import Cfg  # noqa: E402
from pc_vision import CloudThread, PointCloudVision, save_ply  # noqa: E402


def load_cfg():
    base = yaml.safe_load(open(core.ROOT / "config" / "config.yaml"))
    a = yaml.safe_load(open(core.HERE / "config.yaml"))
    p = yaml.safe_load(open(HERE / "config.yaml"))
    return Cfg(core._merge(core._merge(base, a), p))


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--watch", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg()
    core.single_instance("pointcloud " + ("watch" if args.watch else "run"))
    logs = HERE / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    auto.LOGS = logs
    auto.TOP_VISION, auto.TOP_THREAD = PointCloudVision, CloudThread
    orig_init = auto.Runtime.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)

        def snap():
            r = self.topth.latest
            if r.points is not None:
                p = logs / f"cloud_{time.strftime('%Y%m%d_%H%M%S')}.ply"
                save_ply(p, r.points, r.point_h)
                print(f"[cloud] saved {p} ({len(r.points)} points)")
        self.on_save = snap

    auto.Runtime.__init__ = init
    return auto.watch(cfg, args) if args.watch else auto.run(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
