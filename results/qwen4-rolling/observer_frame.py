"""Restore the butter fork for a language-only observation. No policy is called."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from world import initialize, make_env, views


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--runs", type=Path, default=Path("reaction"))
    p.add_argument("--image", type=Path, required=True)
    a = p.parse_args()
    it = json.loads(a.plan.read_text())[15]
    assert it["task"] == "libero_object/t06"
    with np.load(a.data / it["folder"] / "physics" / (it["key"] + "_physics.npz")) as s:
        pos = s["sim"][-1]
        prior = s["pre_actions"][-10:]
    env = make_env(it["task"], 10, True)
    try:
        env.seed(2026)
        env.reset()
        rgb = views(initialize(env, pos, prior))[::-1].copy()
    finally:
        env.close()
    paths = sorted(a.runs.glob("015_*_policy.npz"))
    assert len(paths) == 8
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == z["digests"][0]
    Image.fromarray(rgb).save(a.image)
    print("Verified fork image against all eight controller inputs")


if __name__ == "__main__":
    main()
