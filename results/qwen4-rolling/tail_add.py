"""Secondary analysis. Keep each 128-example original draw and append 128 more.

The supplementary streams use their own pair, start, noise and flow time draws.
Both arms disable repair on the supplementary half only. The two losses have
equal weight and share a single backward pass, gradient clip and AdamW update.
"""

import argparse
from pathlib import Path

import torch

from corpus import load
from policy import K
from tail_data import SEEDS, timelines
from train import fit

ADDITIONS = ("repeat", "add")


class Extra:
    def __init__(self, bank, arm, seed):
        self.bank = bank
        self.arm = arm
        x = bank.early
        self.c, self.local, self.y, self.valid = x.c, x.local, x.y, x.valid
        self.device = x.c.device
        self.steps = torch.arange(K, device=self.device)
        self.sample = x.sample
        self.stream = (
            torch.Generator(device=self.device).manual_seed(seed + 847201).get_state()
        )
        assert arm in ADDITIONS and (bank.lengths >= 2 * K).all()

    def __len__(self):
        return len(self.bank.early)

    def extra_inputs(self, size):
        data = self.bank
        joint = torch.randint(0, 2 * len(self), (size,), device=self.device)
        f, b = joint // 2, joint % 2
        u = torch.rand(size, device=self.device)
        t = (
            (u * K).long()
            if self.arm == "repeat"
            else K + (u * (data.lengths[f, b] - 2 * K + 1)).long()
        )
        j = data.starts[f, b] + t
        # Every post-fork target in this archive was checked valid.
        return (
            data.features[data.context[j]],
            data.local[j],
            data.age[j],
            data.target[j[:, None] + self.steps],
            self.valid[f, b + 1, 0],
        )

    def supplement(self, model, size):
        # Restore the exact default generator stream, including the next draw
        # of original sample indices, after using the secondary stream.
        with torch.random.fork_rng(devices=[self.device]):
            torch.cuda.set_rng_state(self.stream, device=self.device)
            loss = model.loss(*self.extra_inputs(size))
            self.stream = torch.cuda.get_rng_state(device=self.device)
        return loss


def verify(bank):
    seed = SEEDS[0]
    torch.manual_seed(seed)
    before = torch.cuda.get_rng_state()
    expected = bank.early.sample(256, True)
    after = torch.cuda.get_rng_state()

    class Test:
        @staticmethod
        def loss(*xs):
            assert xs[0].shape == (256, 9, 2048) and xs[-1].all()
            return torch.rand(42, device=xs[0].device)

    for arm in ADDITIONS:
        extra = Extra(bank, arm, seed)
        torch.cuda.set_rng_state(before)
        got = extra.sample(256, True)
        assert all(
            torch.equal(x, y)
            for x, y in zip(
                (*got[:5], *got[5]), (*expected[:5], *expected[5]), strict=True
            )
        )
        extra.supplement(Test, 256)
        assert torch.equal(torch.cuda.get_rng_state(), after)
    # The old half of the extra sampler is identical to the corpus labels.
    torch.manual_seed(seed)
    data = Extra(bank, "repeat", seed).extra_inputs(512)
    torch.manual_seed(seed)
    joint = torch.randint(0, 2 * len(bank.early), (512,), device="cuda")
    f, b = joint // 2, joint % 2 + 1
    t = (torch.rand(512, device="cuda") * K).long()
    x = bank.early
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            data,
            (
                x.c[f, b],
                x.local[f, b, t],
                x.age[f, b, t],
                x.y[f, b, t],
                x.valid[f, b, t],
            ),
            strict=True,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "pack": "pack",
        "tail": "tail",
        "out": "train_extra",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.set_defaults(steps=2000, batch=128, check=250, lr=0.0006, save_last=True)
    a = p.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions")
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = load(a.data, a.features, "dev", "cuda")
    bank = timelines(a, "train")
    assert set(bank.early.group).isdisjoint(dev.group)
    verify(bank)
    dest = a.out
    for seed in SEEDS:
        for arm in ADDITIONS:
            print("supplement", arm, seed, flush=True)
            a.out = dest / arm
            torch.cuda.reset_peak_memory_stats()
            fit(a, Extra(bank, arm, seed), dev, seed, "repair")


if __name__ == "__main__":
    main()
