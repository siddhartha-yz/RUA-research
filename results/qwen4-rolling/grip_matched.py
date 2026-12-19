"""Render the other demonstration at the elapsed time of the original release.
The demonstration files are private. Only pictures and instructions reach Qwen4.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def render(a, rows):
    from tail_goals import finger_contact, touches
    from world import initialize, make_env, state, views

    env = None
    task = None
    a.match.mkdir(parents=True, exist_ok=True)
    try:
        for r in sorted(rows, key=lambda r: r["task"]):
            i = r["i"]
            j = r["ticks"][0]
            dst = a.match / f"{i:03d}.npz"
            if dst.exists():
                continue
            if task != r["task"]:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, True)
            env.seed(2026)
            env.reset()
            with np.load(a.inp / "pairs" / f"{i:03d}.npz", allow_pickle=False) as pair:
                obs = initialize(env, pair["sim"][-1], pair["pre"][-10:])
                assert (pair["a1"][: j + 1, 6] == 1).all()
                commands = pair["a1"][:j]
            imgs = []
            poses = []
            contact = []
            for k in range(j + 1):
                imgs.append(views(obs)[::-1].copy())
                poses.append(state(obs))
                contact.append(finger_contact(touches(env, r["object"])))
                if k < j:
                    obs, *_ = env.step(commands[k].astype(float).copy())
            with np.load(a.frames / f"{i:03d}_0.npz", allow_pickle=False) as z:
                assert np.array_equal(imgs[0], z["rgb"][10 - j]), i
                assert np.array_equal(poses[0], z["poses"][0]), i
            np.savez_compressed(dst, rgb=imgs, poses=poses, contact=contact)
            print(i, j, sum(contact), contact[-1], flush=True)
    finally:
        if env is not None:
            env.close()
    assert len(list(a.match.glob("*.npz"))) == 23


def encode(a, rows):
    from PIL import Image

    from encode import pack_unfiltered
    from grip_query import Client, texts

    client = Client(a)
    try:
        for r in rows:
            i = r["i"]
            with np.load(a.match / f"{i:03d}.npz", allow_pickle=False) as z:
                for k, rgb in enumerate(z["rgb"]):
                    if not k:
                        continue
                    img = pack_unfiltered(Image.fromarray(rgb))
                    for t, text in enumerate(texts(r)[:2]):
                        client.run(f"d{i:03d}_{t}_{k}", img, r["initial"], text)
            print(i, len(client.seen), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["render", "encode"])
    for ky in ("inp", "match", "frames", "capture", "out", "model"):
        p.add_argument("--" + ky, type=Path, required=ky in ("inp", "match"))
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = [
        q
        for q in json.loads((a.inp / "pairs.json").read_text())
        if q["suite"] == "libero_object"
    ]
    assert len(rows) == 23
    (render if a.job == "render" else encode)(a, rows)
