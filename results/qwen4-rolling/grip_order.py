"""Cross denoising order with time-varying conditioning, preserving common noise."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import checkpoint
from experiment import noise_bank
from grip_actions import SEEDS, batch
from grip_noise import EXTRA, B, expand, rollout
from policy import K


def together(net, proj, local, draws):
    n, t = proj.shape[:2]
    assert t == K + 1
    ages = torch.zeros(n * B, device="cuda")
    c = expand(proj)
    x = expand(local)
    noise = draws[:, K : 2 * K].repeat(n, 1, 1)
    for j in range(K):
        level = torch.full_like(noise[:, :, 0], j / K)
        noise = noise + net(c[:, 1 + j], x[:, 1 + j], ages, noise, level) / K
    return net.control(noise)[:, 0, 6].reshape(n, B)


def conditions(x):
    # Feature rows are projected independently for each time and row.
    now = x[:, -1:].expand_as(x)
    return x, now


@torch.inference_mode()
def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    ids, h, x = batch(a.inp, a.frames, a.capture, True)
    rows = [
        r
        for r in json.loads((a.inp / "pairs.json").read_text())
        if r["suite"] == "libero_object"
    ]
    selection = np.flatnonzero(np.isin(ids[:, 0], [r["i"] for r in rows]))
    subset = ids[selection]
    assert np.array_equal(
        subset, [[r["i"], s, t] for r in rows for s in (0, 1) for t in range(4)]
    )
    h = h[selection]
    x = x[selection]
    n = len(subset)
    assert n == 23 * 8 and all(r["ticks"][1] >= K for r in rows)
    bank = torch.cat([noise_bank(1, "cuda", seed) for seed in EXTRA])
    data = []
    start = time.monotonic()
    for seed in SEEDS:
        net = checkpoint(a.models / f"repair-{seed}/last.pt")
        hist, now = conditions(net.project(h.flatten(0, 1)).reshape(n, K + 1, 9, -1))
        arm, last = conditions(x)
        # mask bit 0 restores history of the VLM, bit 1 restores history of the arm.
        proj = torch.cat([now, hist, now, hist])
        local = torch.cat([last, last, arm, arm])
        proposals = []
        for sample in [together, rollout]:
            parts = [
                sample(net, proj, local, draws).cpu().numpy().copy()
                for draws in bank.split(B)
            ]
            proposals.append(np.concatenate(parts, 1).reshape(4, n, len(EXTRA)))
        data.append(proposals)
        print(seed, round(time.monotonic() - start, 2), flush=True)
    z = np.array(data).transpose(0, 3, 1, 2, 4)
    assert z.shape == (3, n, 2, 4, 128) and np.isfinite(z).all()
    with np.load(a.check, allow_pickle=False) as q:
        assert (
            np.array_equal(ids, q["ids"])
            and np.array_equal(EXTRA, q["noise"])
            and np.array_equal(SEEDS, q["seeds"])
        )
        checks = []
        for alg, mode, ref in [(0, 0, "aligned"), (1, 3, "roll")]:
            diff = np.abs(q[ref][:, selection] - z[:, :, alg, mode])
            signs = (q[ref][:, selection] < 0) != (z[:, :, alg, mode] < 0)
            print("repeated", ref, diff.max(), signs.sum())
            checks.append(diff.max())
            assert diff.max() < 1e-3 and not signs.any()
    for s in [0, 1]:
        for t in [0, 2]:
            subset_here = z[:, (subset[:, 1] == s) & (subset[:, 2] // 2 == t // 2)]
            results = (subset_here < 0).reshape(3, 23, 2, 2, 4, 128).mean((0, 1, 5))
            print(
                "site",
                s,
                "text",
                t,
                "original after delta",
                np.round(100 * np.stack([*results, results[1] - results[0]]), 1),
            )
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, ids=subset, values=z, seeds=SEEDS, noise=EXTRA, checks=checks
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "frames", "capture", "models", "check", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
