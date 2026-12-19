"""Fixed-step resampling experiment using the same flow loss and initializer."""

import argparse
from pathlib import Path

import torch

from corpus import load
from tail_data import ARMS, SEEDS, Sample, timelines
from train import fit


def check_sample(bank):
    # Early-only fallback must consume the same random numbers and return all
    # the same tensors, including repair eligibility.
    sampler = Sample(bank, "early", SEEDS[0])
    torch.manual_seed(142)
    expected = bank.early.sample(512, True)
    torch.manual_seed(142)
    got = sampler.sample(512, True)
    for x, y in zip((*expected[:5], *expected[5]), (*got[:5], *got[5]), strict=True):
        assert torch.equal(x, y)
    # Inspect all possible end indices, even if not selected by a seed.
    last = bank.starts + bank.lengths - 1
    assert torch.equal(last.flatten()[:-1] + 1, bank.starts.flatten()[1:])
    assert last.flatten()[-1].item() + 1 == len(bank.target)
    assert (bank.lengths >= 19).all()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "pack": "pack",
        "tail": "tail",
        "out": "train_tail",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    ap.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.set_defaults(steps=2000, batch=128, lr=0.0006, check=250, save_last=True)
    a = ap.parse_args()
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = load(a.data, a.features, "dev", "cuda")
    bank = timelines(a, "train")
    assert set(bank.early.group).isdisjoint(dev.group)
    check_sample(bank)
    dest = a.out
    for arm in a.arms:
        a.out = dest / arm
        for seed in a.seeds:
            print("starting", arm, seed, flush=True)
            torch.cuda.reset_peak_memory_stats()
            train = bank.early if arm == "early" else Sample(bank, arm, seed)
            fit(a, train, dev, seed, "repair")


if __name__ == "__main__":
    main()
