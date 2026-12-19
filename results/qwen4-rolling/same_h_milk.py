"""Re-render the 130 action-input pairs of views in the immediate milk intervention."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from world import initialize, make_env, state, views


def replay(data, plan, folder, out):
    item = json.loads(plan.read_text())[16]
    assert item["task"] == "libero_object/t07"
    with np.load(
        data / item["folder"] / "physics" / (item["key"] + "_physics.npz"),
        allow_pickle=False,
    ) as z:
        pos = z["sim"][-1]
        past = z["pre_actions"][-10:]
    with np.load(folder / "016_now_policy.npz", allow_pickle=False) as z:
        poses = z["states"]
        checks = z["digests"]
        commands = z["actions"]
        assert z["words"].all() and len(commands) == len(checks) == len(poses) == 130
    out.mkdir(exist_ok=False, parents=True)
    env = make_env(item["task"], 10, True)
    try:
        env.seed(2026)
        env.reset()
        obs = initialize(env, pos, past)
        for j, c in enumerate(commands):
            raw = views(obs)[::-1].copy()
            assert np.array_equal(state(obs), poses[j]), (j, "state")
            assert hashlib.sha256(raw.tobytes()).hexdigest() == checks[j], (j, "image")
            Image.fromarray(raw).save(out / f"{j:03d}.png", compress_level=1)
            obs, *_ = env.step(c.astype(np.float64))
        print("Verified states and images", len(commands))
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "plan", "folder", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    replay(a.data, a.plan, a.folder, a.out)
