"""Replay both requests on a frozen snapshot and save differences of translations.

The two commands are hypothetical alternatives, never a pair of online inputs.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import checkpoint
from experiment import noise_bank
from switch_probe import ARMS, DRAWS, SEEDS, examples, run_path


@torch.inference_mode()
def replay(features, train, stats):
    torch.backends.cuda.matmul.allow_tf32 = False
    name, sources, tensors = next(examples(features))
    assert name == "two_requests"
    c, local, age, y = tensors
    groups = sorted(set(sources))
    ix = np.array([groups.index(x) for x in sources])
    output = {}
    for arm_id, arm in enumerate(ARMS):
        blocks = []
        for seed_id, seed in enumerate(SEEDS):
            net = checkpoint(train / arm / f"repair-{seed}" / "last.pt")
            projected = net.project(c.flatten(0, 1)).reshape(len(c), 2, 9, -1)
            preds = []
            for draw in DRAWS:
                b, d = run_path(
                    net, projected, local, age, noise_bank(len(c), "cuda", draw), 0
                )
                preds.append((b[:, :3].double() - d[:, :3].double()).cpu().numpy())
            diff = np.stack(preds)
            if stats is not None:
                # Match unmodified serial replay, translation channels, no swap.
                dot = np.mean(np.sum(diff**2, axis=-1), axis=0)
                reference = stats["two_requests_sums"][arm_id, seed_id, 1, -1, :, 1]
                np.testing.assert_allclose(
                    np.bincount(ix, weights=dot), reference, rtol=1e-5, atol=1e-10
                )
            blocks.append(diff)
        output[arm] = np.stack(blocks)
    output["first"] = y[:, :, 0, :3].cpu().numpy()
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--stats", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("CUDA and assertions required")
    result = replay(
        args.features, args.train, np.load(args.stats) if args.stats else None
    )
    np.savez_compressed(args.out, **result)
    print(torch.__version__, torch.cuda.get_device_name(), result["full"].shape)
