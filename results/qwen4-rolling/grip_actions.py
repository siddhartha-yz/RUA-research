"""Teacher-forced, paired command readouts. Only saved raw prefixes go to the expert."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from corpus import local_inputs
from evaluate import checkpoint
from experiment import noise_bank
from grip_history import history_name
from policy import K

SEEDS = (20261219, 20261220, 20261221)
NOISE = (18031, 62193, 72247, 91214)


def get(frame):
    h = np.load(frame, allow_pickle=False)
    assert h.shape == (9, 2048) and h.dtype == np.float32 and np.isfinite(h).all()
    return h


def batch(data, frames, cap, history):
    obs = []
    local = []
    ids = []
    for row in json.loads((data / "pairs.json").read_text()):
        i = row["i"]
        with np.load(data / "pairs" / f"{i:03d}.npz", allow_pickle=False) as pair:
            before = pair["hist"]
            pre = pair["pre"]
            assert before.shape == (21, 9) and pre.shape == (20, 7)
            for side, j in enumerate(row["ticks"]):
                # Physical states at t>=0 come from this replay, commands from the
                # actual demonstrator stream. Never feed the about-to-be-issued command.
                with np.load(frames / f"{i:03d}_{side}.npz", allow_pickle=False) as rec:
                    pose = np.vstack([before[:-1], rec["poses"]])
                actions = pair[f"a{side}"]
                assert (actions[:j, 6] > 0).all() and actions[j, 6] < 0
                prev = np.vstack([pre, actions[:j]])
                ix = np.arange(20 + j - K, 20 + j + 1)
                a = local_inputs(pose[ix], pose[ix - 1], prev[ix - 1])
                assert a.shape == (11, 19) and a[-1, 15] > 0
                for t in range(4 if row["suite"] == "libero_object" else 2):
                    tag = f"p{i:03d}_{side}_{t}"
                    stems = (
                        [history_name(i, side, t, k, j) for k in range(K)]
                        if history
                        else []
                    )
                    obs.append([get(cap / (s + "_raw.npy")) for s in stems + [tag]])
                    ids.append([i, side, t])
                    local.append(a if history else a[-1:])
    assert len(ids) == 276
    return (
        np.array(ids),
        torch.as_tensor(np.array(obs), device="cuda"),
        torch.as_tensor(np.array(local), device="cuda"),
    )


@torch.inference_mode()
def compare(a):
    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    ids, raw, local = batch(a.inp, a.frames, a.capture, not a.current_only)
    n, l = local.shape[:2]
    noise = torch.cat([noise_bank(1, "cuda", seed) for seed in NOISE]).repeat(n, 1, 1)
    repeat = len(NOISE)

    def copies(x):
        return x.repeat_interleave(repeat, dim=0)

    inputs = copies(local)
    age = torch.zeros(n * repeat, device="cuda")

    def rolling(model, c):
        x = noise[:, :K].clone()
        d = torch.zeros(n * repeat, device="cuda", dtype=torch.long)
        for r in range(K + 1):
            pred, x, d = model.step(
                c[:, r], inputs[:, r], age, x, d, noise[:, K + r : K + r + 1]
            )
        return pred

    out = {}

    def log(k, p):
        m = p.detach().cpu().numpy().reshape(n, repeat, 7)
        assert np.isfinite(m).all() and np.abs(m).max() <= 1
        out.setdefault(k, []).append(m)

    for seed in SEEDS:
        model = checkpoint(a.models / f"repair-{seed}/last.pt")
        c = copies(model.project(raw.flatten(0, 1)).reshape(n, l, 9, -1))
        log("now", model.full(c[:, -1], inputs[:, -1], age, noise[:, :K])[:, 0])
        if not a.current_only:
            log("roll", rolling(model, c))
            # Different sampling algorithms expose different slots from the same
            # random stream. Align the initial noise of each retained action as well.
            log(
                "aligned",
                model.full(c[:, -1], inputs[:, -1], age, noise[:, K : 2 * K])[:, 0],
            )
        print("done", seed, round(time.monotonic() - t0, 2), flush=True)
    with a.out.open("xb") as f:
        np.savez_compressed(f, ids=ids, seeds=SEEDS, noise=NOISE, **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for ky in ("inp", "frames", "capture", "models", "out"):
        p.add_argument("--" + ky, type=Path, required=True)
    p.add_argument("--current-only", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    compare(p.parse_args())
