"""Save the exact initial RGB of the three recorded controls, no annotations."""

import argparse, json, hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from coverage_colors import linear
from world import make_env, initialize, views
from orders import SCENES


def run(a):
    linear()
    rows = {r["i"]: r for r in json.loads((a.root / "input/pairs.json").read_text())}
    a.out.mkdir(exist_ok=True)
    for i in SCENES:
        r = rows[i]
        env = make_env(r["task"], 10, True)
        try:
            with np.load(a.root / f"input/pairs/{i:03d}.npz") as d:
                env.seed(2026)
                env.reset()
                x = views(initialize(env, d["sim"][-1], d["pre"][-10:]))[::-1].copy()
            with np.load(a.reference / f"{i:03d}_go_20261219.npz") as f:
                assert hashlib.sha256(x.tobytes()).hexdigest() == f["views"][0]
            Image.fromarray(x).save(a.out / f"{i:03d}.png")
            print(i, "verified", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "reference", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
