"""Paired sensitivity analysis, after the four-noise result proved unstable.
All repeated draws on one example are kept together. They are not new trials.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import grip_actions
import grip_cross
from corpus import local_inputs
from evaluate import checkpoint
from experiment import noise_bank
from grip_actions import SEEDS
from policy import K

EXTRA = tuple(range(850000, 850128))
B = 8


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def milk(a):
    row = next(
        p for p in json.loads((a.inp / "pairs.json").read_text()) if p["original"] == 16
    )
    with np.load(a.inp / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False) as z:
        poses, pre = z["hist"], z["pre"]
        demos = [z["a0"][:4, :3], z["a1"][:4, :3]]
    with np.load(a.past, allow_pickle=False) as z:
        h0 = z["features"]
    with np.load(a.live / "live" / "policy.npz", allow_pickle=False) as z:
        states, actions = z["states"], z["actions"]
    hist = local_inputs(poses[-11:-1], poses[-12:-2], pre[-11:-1])
    obs = local_inputs(
        states[:5],
        np.vstack([poses[-2], states[:4]]),
        np.vstack([pre[-1], actions[:4]]),
    )
    h = []
    x = []
    ids = []
    for t in range(4):
        now = np.stack(
            [grip_actions.get(a.capture / f"m{j:03d}_{t}_raw.npy") for j in range(5)]
        )
        for u, last in enumerate(
            (actions[:4, :3], *demos, np.repeat(pre[-1:, :3], 4, axis=0))
        ):
            changed = obs.copy()
            changed[1:, 9:12] = last
            h.append(np.concatenate([h0, now]))
            x.append(np.concatenate([hist, changed]))
            ids.append([t, u])
    return np.array(ids), tensor(np.array(h)), tensor(np.array(x))


def expand(v):
    return v.repeat_interleave(B, dim=0)


def rollout(net, proj, local, bank):
    n, t = proj.shape[:2]
    c = expand(proj)
    x = expand(local)
    noise = bank.repeat(n, 1, 1)
    age = torch.zeros(n * B, device="cuda")
    buf = noise[:, :K]
    depth = torch.zeros(n * B, device="cuda", dtype=torch.long)
    for j in range(t):
        action, buf, depth = net.step(
            c[:, j], x[:, j], age, buf, depth, noise[:, K + j : K + j + 1]
        )
    return action[:, 6].reshape(n, B)


@torch.inference_mode()
def main(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()
    a.current_only = False
    ids, h, x = grip_actions.batch(a.inp, a.frames, a.capture, True)
    cids, ch, cx = grip_cross.collect(a)
    mids, mh, mx = milk(a)
    # The first site with original feedback occurs in both designs. Compare all
    # eleven observations and local robot states, before any model operation.
    lookup = {tuple(v): k for k, v in enumerate(ids)}
    pairs = [
        (j, lookup[i, 0, t]) for j, (i, s, t, m) in enumerate(cids) if not s and not m
    ]
    old, new = map(list, zip(*pairs, strict=True))
    assert (
        len(pairs) == 46
        and torch.equal(ch[old], h[new])
        and torch.equal(cx[old], x[new])
    )
    bank = torch.cat([noise_bank(1, "cuda", seed) for seed in EXTRA])
    n = len(ids)
    l = K + 1
    results = {}
    for seed in SEEDS:
        net = checkpoint(a.models / f"repair-{seed}/last.pt")
        proj = net.project(h.flatten(0, 1)).reshape(n, l, 9, -1)
        cproj = net.project(ch.flatten(0, 1)).reshape(len(cids), l, 9, -1)
        mproj = net.project(mh.flatten(0, 1)).reshape(len(mids), K + 5, 9, -1)
        per = {}

        def store(k, v, per=per):
            per.setdefault(k, []).append(v.cpu().numpy().copy())

        for b, draws in enumerate(bank.split(B)):
            store("roll", rollout(net, proj, x, draws))
            store("cross", rollout(net, cproj, cx, draws))
            store("milk", rollout(net, mproj, mx, draws))
            for name, pos in (("now", 0), ("aligned", K)):
                noise = draws[:, pos : pos + K].repeat(n, 1, 1)
                cold = net.full(
                    expand(proj[:, -1]),
                    expand(x[:, -1]),
                    torch.zeros(n * B, device="cuda"),
                    noise,
                )
                store(name, cold[:, 0, 6].reshape(n, B))
            if b % 4 == 3:
                print(seed, b + 1, round(time.monotonic() - start, 2), flush=True)
        for k, parts in per.items():
            results.setdefault(k, []).append(np.concatenate(parts, axis=1))
    results = {k: np.stack(v) for k, v in results.items()}
    for z in results.values():
        assert (
            z.shape[0] == 3
            and z.shape[-1] == 128
            and np.isfinite(z).all()
            and abs(z).max() <= 1
        )
    dif = np.abs(results["roll"][:, new] - results["cross"][:, old])
    print(
        "repeat max",
        dif.max(),
        "opposite signs",
        np.sum((results["roll"][:, new] < 0) != (results["cross"][:, old] < 0)),
    )
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, ids=ids, cids=cids, mids=mids, seeds=SEEDS, noise=EXTRA, **results
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for ky in ("inp", "frames", "match", "capture", "past", "live", "models", "out"):
        p.add_argument("--" + ky, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
