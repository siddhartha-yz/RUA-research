"""Recover the shared RGB pair, before the first learned action, for each prepared fork."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from world import initialize, make_env, views


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    items = json.loads(a.plan.read_text())
    assert len(items) == 24
    a.out.mkdir(parents=True, exist_ok=False)
    task = env = None
    try:
        for i, it in enumerate(items):
            if task != it["task"]:
                if env is not None:
                    env.close()
                env = None
                task = it["task"]
                env = make_env(task, 10, True)
            with np.load(
                a.data / it["folder"] / "physics" / (it["key"] + "_physics.npz")
            ) as z:
                pos = z["sim"][-1]
                past = z["pre_actions"][-10:]
            env.seed(2026)
            env.reset()
            rgb = views(initialize(env, pos, past))[::-1].copy()
            Image.fromarray(rgb).save(a.out / f"{i:03d}.png")
            print("FRAME", i, flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
