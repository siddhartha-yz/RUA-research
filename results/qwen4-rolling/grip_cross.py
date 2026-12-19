"""At the same elapsed time, separately swap utterance, measured path, and command feedback."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from corpus import local_inputs
from evaluate import checkpoint
from experiment import noise_bank
from grip_actions import NOISE, SEEDS, get
from grip_history import history_name
from policy import K


def collect(a):
    ids = []
    obs = []
    local = []
    rows = json.loads((a.inp / "pairs.json").read_text())
    for row in rows:
        if row["suite"] != "libero_object":
            continue
        j = row["ticks"][0]
        i = row["i"]
        with np.load(a.inp / "pairs" / f"{i:03d}.npz", allow_pickle=False) as z:
            hist = z["hist"]
            pre = z["pre"]
            old = z["a0"][:j]
            new = z["a1"][:j]
            assert (old[:, 6] == 1).all() and (new[:, 6] == 1).all()
            assert z["a0"][j, 6] < 0 < z["a1"][j, 6]
        with np.load(a.frames / f"{i:03d}_0.npz", allow_pickle=False) as z:
            original = z["poses"][: j + 1]
        with np.load(a.match / f"{i:03d}.npz", allow_pickle=False) as z:
            after = z["poses"]
            assert z["contact"][-1] and np.array_equal(original[0], after[0])
        for side, trajectory in enumerate((original, after)):
            states = np.vstack([hist[:-1], trajectory])
            index = np.arange(20 + j - K, 20 + j + 1)
            for t in range(2):
                h = []
                for k in range(K + 1):
                    time = j - K + k
                    if side and time > 0:
                        stem = f"d{i:03d}_{t}_{time}"
                    elif k == K:
                        stem = f"p{i:03d}_0_{t}"
                    else:
                        stem = history_name(i, 0, t, k, j)
                    h.append(get(a.capture / (stem + "_raw.npy")))
                for m in range(4):
                    commands = old.copy()
                    if m & 1:
                        commands[:, :3] = new[:, :3]
                    if m & 2:
                        commands[:, 3:6] = new[:, 3:6]
                    prior = np.vstack([pre, commands])
                    x = local_inputs(states[index], states[index - 1], prior[index - 1])
                    assert x.shape == (11, 19)
                    obs.append(h)
                    local.append(x)
                    ids.append([i, side, t, m])
    assert len(ids) == 23 * 16
    return (
        np.array(ids),
        torch.as_tensor(np.array(obs), device="cuda"),
        torch.as_tensor(np.array(local), device="cuda"),
    )


@torch.inference_mode()
def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    ids, h, x = collect(a)
    n = len(ids)
    b = len(NOISE)
    noise = torch.cat([noise_bank(1, "cuda", seed) for seed in NOISE]).repeat(n, 1, 1)
    local = x.repeat_interleave(b, dim=0)
    age = torch.zeros(n * b, device="cuda")
    results = []
    for seed in SEEDS:
        model = checkpoint(a.models / f"repair-{seed}/last.pt")
        c = (
            model.project(h.flatten(0, 1))
            .reshape(n, K + 1, 9, -1)
            .repeat_interleave(b, dim=0)
        )
        buf = noise[:, :K].clone()
        depth = torch.zeros(n * b, device="cuda", dtype=torch.long)
        for j in range(K + 1):
            pred, buf, depth = model.step(
                c[:, j], local[:, j], age, buf, depth, noise[:, K + j : K + j + 1]
            )
        results.append(pred.cpu().numpy().reshape(n, b, 7))
        print(seed, flush=True)
    results = np.stack(results)
    assert np.isfinite(results).all()
    with np.load(a.control, allow_pickle=False) as z:
        lookup = {
            tuple(k): v
            for k, v in zip(z["ids"], z["roll"].transpose(1, 0, 2, 3), strict=True)
        }
        same = [
            np.abs(results[:, m] - lookup[i, 0, t]).max()
            for m, (i, s, t, c) in enumerate(ids)
            if s == 0 and c == 0
        ]
    assert len(same) == 46 and max(same) < 1e-4, max(same)
    print("same input max difference", max(same))
    with a.out.open("xb") as f:
        np.savez_compressed(
            f, ids=ids, seeds=SEEDS, noise=NOISE, values=results, repeat=same
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inp", "match", "frames", "models", "control", "capture", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
