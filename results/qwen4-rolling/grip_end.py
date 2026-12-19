"""Render terminal third-person views for the local-only episode viewer."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from grip_grid import NAMES, physical
from tail_goals import restore
from world import make_env


def run(a):
    rows = [
        v
        for v in json.loads((a.inp / "pairs.json").read_text())
        if v["suite"] == "libero_object"
    ]
    env = None
    task = None
    a.dest.mkdir(exist_ok=True, parents=True)
    try:
        for r in sorted(rows, key=lambda r: (r["task"], r["i"])):
            i = r["i"]
            base = a.grid / f"{i:03d}"
            if not all((base / k / "complete.json").exists() for k in NAMES):
                assert a.partial
                continue
            if all((a.dest / f"w{i:03d}_{j}.jpg").is_file() for j in range(4)):
                continue
            if task != r["task"]:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, True)
            for j, k in enumerate(NAMES):
                dst = a.dest / f"w{i:03d}_{j}.jpg"
                with np.load(base / k / "sim.npz", allow_pickle=False) as z:
                    path = z["motion"][::5]
                verdict = physical(env, r["object"], path)
                restore(env, path[-1])
                image = env.sim.render(width=400, height=400, camera_name="agentview")
                Image.fromarray(image[::-1].copy()).save(dst, quality=92, subsampling=0)
                print(i, j, verdict["outcome"], flush=True)
    finally:
        if env is not None:
            env.close()
    if not a.partial:
        assert len(list(a.dest.glob("w*.jpg"))) == 92


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "grid", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--partial", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
