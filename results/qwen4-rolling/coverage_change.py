"""Paired event sampling, with equal exposure to every demonstration and identical RNG traces."""

import argparse
from pathlib import Path

import numpy as np
import torch

from corpus import load
from coverage_fit import BATCH, train
from policy import Expert, K
from tail_data import SEEDS, Sample, timelines

TAGS = ("onset", "repair", "later")


class Change(Sample):
    def __init__(self, bank, seed, tag):
        super().__init__(bank, "full", seed)
        assert tag in TAGS
        self.tag = tag
        self.record = []

    def sample(self, size, correct=False):
        assert correct and size == BATCH
        d = self.bank
        orig = d.early
        device = self.c.device
        ix = torch.randint(0, len(self) * 3 * K, (size,), device=device)
        f, slot, t = ix // (3 * K), ix // K % 3, ix % K
        b = (slot - 1).clamp_min(0)
        u, v = torch.rand(2, size, generator=self.rng, device=device)
        old = (u * (d.lengths[f, b] - K + 1)).long()
        new = (slot != 0) & (old >= 3) & (v < 0.25)
        offset = torch.where(new, torch.full_like(old, int(self.tag == "later")), old)
        j = d.starts[f, b] + offset
        use = slot > 0
        context = torch.where(
            use[:, None, None], d.features[d.context[j]], orig.c[f, slot]
        )
        local = torch.where(use[:, None], d.local[j], orig.local[f, slot, t])
        age = torch.where(use, d.age[j], orig.age[f, slot, t])
        target = torch.where(
            use[:, None, None], d.target[j[:, None] + self.steps], orig.y[f, slot, t]
        )
        eligible = (slot == 2) & ((old if self.tag == "onset" else offset) < 3)
        extra = (orig.y[f, 1, offset.clamp_max(K - 1)], eligible)
        self.record.append((f, slot, torch.where(use, offset, t), eligible))
        return context, local, age, target, orig.valid[f, slot, t], extra

    def verify(self, f, slot, relative, repaired, v, roll):
        got_f, got_slot, got_relative, eligible = [
            torch.stack(q) for q in zip(*self.record, strict=True)
        ]
        assert torch.equal(got_f, f) and torch.equal(got_slot, slot)
        changed = (slot > 0) & (relative >= 3) & (v < 0.25)
        assert torch.equal(changed, got_relative != relative)
        assert (got_relative[changed] == int(self.tag == "later")).all()
        actual = eligible & (roll < 0.25)
        assert (actual[repaired]).all()
        if self.tag == "onset":
            assert torch.equal(actual, repaired)
        else:
            assert torch.equal(
                actual, repaired | (changed & (slot == 2) & (roll < 0.25))
            )
        return got_relative, actual


def model(root, tag, seed):
    assert tag in TAGS
    net = Expert().cuda()
    net.load_state_dict(
        torch.load(
            root / f"{tag}_{seed}" / "2000.pt", map_location="cuda", weights_only=True
        )
    )
    return net.eval()


def check(out, tag, seed):
    def counts(name):
        with np.load(
            out / f"{name}_{seed}" / "sample_2000.npz", allow_pickle=False
        ) as z:
            return z["counts"]

    base, r = counts("w160"), counts(tag)
    assert np.array_equal(base[:, :3].sum(2), r[:, :3].sum(2))
    assert np.array_equal(base[:, 0], r[:, 0])
    if tag == "onset":
        assert np.array_equal(base[:, 3], r[:, 3])
    if tag == "repair" and (out / f"onset_{seed}" / "done.json").exists():
        assert np.array_equal(counts("onset")[:, :3], r[:, :3])
    if tag == "later" and (out / f"repair_{seed}" / "done.json").exists():
        first = counts("repair")
        assert np.array_equal(first[:, :, 2:], r[:, :, 2:])
        assert np.array_equal(first[:, :, :2].sum(2), r[:, :, :2].sum(2))
        assert np.array_equal(first[:, :, 1], base[:, :, 1]) and np.array_equal(
            r[:, :, 0], base[:, :, 0]
        )


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    bank = timelines(a, "train")
    dev = load(a.data, a.features, "dev", "cuda")
    assert set(bank.early.group).isdisjoint(dev.group)
    for seed in a.seeds:
        for tag in a.tags:
            print("training", tag, seed, flush=True)
            train(bank, dev, 160, seed, a.out, None, sampler=Change(bank, seed, tag))
            check(a.out, tag, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "features", "pack", "tail", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--tags", nargs="+", choices=TAGS, default=TAGS)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
