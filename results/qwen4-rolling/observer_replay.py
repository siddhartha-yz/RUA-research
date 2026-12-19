"""Reproduce the actual images for three butter recordings. Reject a single pixel mismatch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from world import initialize, make_env, state, views


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--folder", type=Path, default=Path("word_motion"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    it = json.loads(a.plan.read_text())[15]
    assert it["task"] == "libero_object/t06"
    with np.load(a.data / it["folder"] / "physics" / (it["key"] + "_physics.npz")) as z:
        pos = z["sim"][-1]
        past = z["pre_actions"][-10:]
    a.out.mkdir(parents=True, exist_ok=False)
    env = make_env(it["task"], 10, True)
    try:
        for name in ("recorded", "direct", "alone_direct"):
            env.seed(2026)
            env.reset()
            obs = initialize(env, pos, past)
            dest = a.out / name
            dest.mkdir()
            with np.load(
                a.folder / ("015_" + name + "_policy.npz"), allow_pickle=False
            ) as z:
                poses = z["states"]
                checks = z["digests"]
                act = z["actions"]
            assert len(checks) == len(act) == len(poses) == 60
            for j, c in enumerate(act):
                raw = views(obs)[::-1].copy()
                assert np.array_equal(state(obs), poses[j]), (name, j, "pose mismatch")
                assert hashlib.sha256(raw.tobytes()).hexdigest() == checks[j], (
                    name,
                    j,
                    "pixel mismatch",
                )
                Image.fromarray(raw).save(dest / f"{j:03d}.png", compress_level=1)
                obs, *_ = env.step(c.astype(np.float64))
            print("MATCH", name, len(act), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
