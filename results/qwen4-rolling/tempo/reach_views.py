"""Randomized initial views for a position auxiliary loss. No action labels.

Use simulator positions as training labels only. They are not actor inputs.
Only resets from the original training domain, no official evaluation starts.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from demos import pixels
from pose import varying
from scene import BOTTLE, BOWL, PLATE, Table, frozen

OBJECTS = (BOWL, BOTTLE, PLATE, "cream_cheese_1")


def front(t):
    im = t.sim.render(width=256, height=256, camera_name="agentview")
    assert im.shape == (256, 256, 3)
    return pixels({"agentview_image": im, "robot0_eye_in_hand_image": im})[0]


def grid(t, rng, n):
    slots = np.stack([t.snapshot()[t.joints[s]] for s in OBJECTS])
    ix = np.array([t.joints[s].start - 1 for s in OBJECTS])
    pair = np.triu_indices(4, 1)
    radii = np.array([0.049, 0.037, 0.069, 0.048])
    for i in range(n):
        for _ in range(200):
            if i % 3 == 0:
                cand = slots[rng.permutation(4), :2] + rng.uniform(
                    -0.046, 0.046, (4, 2)
                )
            elif i % 3 == 1:
                cand = slots[:, :2] + rng.uniform(-0.04, 0.04, (4, 2))
            else:
                cand = rng.uniform([-0.265, -0.142], [0.102, 0.163], (4, 2))
            delta = np.linalg.norm(cand[:, None] - cand[None], axis=-1)
            if np.any(delta[pair] < (radii[:, None] + radii[None, :])[pair]):
                continue
            t.sim.data.qpos[ix[:, None] + np.arange(2)] = cand
            t.sim.forward()
            if any(v.dist < -0.001 for v in t.sim.data.contact):
                continue
            break
        else:
            raise RuntimeError("check contact and spacing")
        xyz = np.c_[cand, slots[:, 2]]
        np.testing.assert_allclose(t.xyz(), xyz[:2], atol=1e-8)
        yield front(t), xyz[:3, :].astype("f")


def run(a):
    t = Table()
    out = a.out
    out.mkdir(exist_ok=True)
    try:
        for i in range(a.start, a.start + a.count):
            if i % a.workers != a.rank:
                continue
            path = out / f"{i:04d}.npz"
            if path.exists():
                continue
            seed = 47900 + i
            init = varying(t.train_start(seed), seed, 0.026, 26892)
            im = t.reset(init)
            left = pixels(im)[0]
            direct = front(t)
            diff = np.abs(direct.astype("f") - left)
            assert diff.mean() < 0.08, (float(diff.mean()), diff.max())
            rgb, xyz = zip(
                *grid(t, np.random.default_rng(711579 + i), a.per), strict=True
            )
            temp = path.with_suffix(".partial.npz")
            np.savez(
                temp,
                rgb=np.stack(rgb),
                xyz=np.stack(xyz),
                reset=frozen(init),
                error=float(diff.mean()),
            )
            temp.replace(path)
            print(
                i,
                len(rgb),
                round(float(diff.mean()), 5),
                hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                flush=True,
            )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--per", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
