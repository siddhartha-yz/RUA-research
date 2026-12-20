"""Collect RGB and jaw width at the third request of successful training rollouts."""

import argparse, json
from pathlib import Path
import numpy as np
from coverage_colors import linear
from world import make_env, initialize, views


def main(a):
    linear()
    a.out.mkdir(exist_ok=True)
    rows = {
        r["i"]: r
        for r in json.loads((a.root / "input/pairs.json").read_text())
        if r["i"] >= 100
    }
    env = previous = None
    try:
        for i, r in sorted(rows.items(), key=lambda q: q[1]["task"]):
            dest = a.out / f"{i:03d}.npz"
            if dest.exists():
                continue
            f = a.folder / f"{i:03d}_go_20261219.json"
            d = json.loads(f.read_text())
            assert d["success"] and d["requests"][1]["code"] == d["goal"]
            k = d["requests"][2]["at"]
            with np.load(f.with_suffix(".npz")) as z:
                pos = z["path"][k]
                h = z["poses"][k]
            if previous != r["task"]:
                if env is not None:
                    env.close()
                previous = r["task"]
                env = make_env(previous, 10, True)
            rgb = views(initialize(env, pos))[::-1].copy()
            np.savez(dest, rgb=rgb, gap=1000 * (h[7] - h[8]), object=d["goal"])
    finally:
        if env is not None:
            env.close()
    print(len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
