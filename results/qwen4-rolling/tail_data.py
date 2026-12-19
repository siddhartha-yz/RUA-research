"""Observed state at t predicts commands t .. t+9, with causal image selection."""

from dataclasses import dataclass

import numpy as np
import torch

from corpus import Batch, files, load, local_inputs
from policy import K

SEEDS = (20261219, 20261220, 20261221)
DRAWS = (18031, 62193, 72247, 91214)
ARMS = ("early", "full", "mix")


@dataclass
class Timelines:
    early: Batch
    starts: torch.Tensor
    lengths: torch.Tensor
    features: torch.Tensor
    context: torch.Tensor
    local: torch.Tensor
    age: torch.Tensor
    target: torch.Tensor
    flip: torch.Tensor
    active: torch.Tensor


def timelines(a, split, device="cuda"):
    early = load(a.data, a.features, split, device)
    first_c = early.c.cpu().numpy()
    first_x, first_age, first_y = [
        q[:, 1:].cpu().numpy() for q in (early.local, early.age, early.y)
    ]
    assert early.valid.all()
    starts, lengths, features, context, local, age, target, flip, active = (
        [] for _ in range(9)
    )
    offset = origin = 0
    for i, (path, group) in enumerate(files(a.data, split)):
        assert path.stem == early.keys[i] and group == early.group[i]
        for b in range(2):
            filename = f"{path.stem}_{b}.npz"
            with np.load(
                a.pack / path.parents[1].name / "rollouts" / filename,
                allow_pickle=False,
            ) as z:
                state, past, ticks, y = (z[k] for k in ("state", "past", "ticks", "a"))
                n = len(y)
                assert (
                    n >= 2 * K - 1
                    and z["mask"].all()
                    and len(state) == n + 2
                    and len(past) == n + 1
                )
                assert group == (str(z["task"]), int(z["demo"]))
                active.append(~np.isin(z["phase"], [b"hold", b"idle"]))
                flip.append(np.sign(past[1:, 6]) != np.sign(past[:-1, 6]))
            with np.load(a.tail / filename, allow_pickle=False) as z:
                more = z["h"]
            assert more.shape == (len(ticks) - 1, 9, 2048) and np.isfinite(more).all()
            x = local_inputs(state[1:-1], state[:-2], past[:-1])
            t = np.arange(n)
            indices = np.searchsorted(ticks, t, side="right") - 1
            assert indices.min() == 0 and indices.max() == len(more)
            lag = (t - ticks[indices]).astype(np.float32) / K
            assert (lag >= 0).all() and (lag < 1).all()
            assert np.array_equal(x[:K], first_x[i, b])
            assert np.array_equal(lag[:K], first_age[i, b])
            assert np.array_equal(
                y[np.arange(K)[:, None] + np.arange(K)], first_y[i, b]
            )
            starts.append(origin)
            lengths.append(n)
            features.extend([first_c[i, b + 1 : b + 2], more])
            context.append(indices + offset)
            local.append(x)
            age.append(lag)
            target.append(y)
            origin += n
            offset += len(ticks)

    def pair(v):
        return torch.as_tensor(v, device=device, dtype=torch.long).reshape(
            len(early), 2
        )

    def cat(v):
        return torch.as_tensor(np.concatenate(v), device=device)

    return Timelines(
        early,
        pair(starts),
        pair(lengths),
        *(cat(v) for v in (features, context, local, age, target, flip, active)),
    )


class Sample:
    """Same early statistics, prefix, pair and branch lottery in all three arms."""

    def __init__(self, bank, arm, seed):
        self.bank = bank
        # train.fit computes normalization on the same tensors as the first run.
        x = bank.early
        self.c, self.local, self.y, self.valid = x.c, x.local, x.y, x.valid
        self.p = {"early": 0.0, "full": 1.0, "mix": 0.5}[arm]
        self.steps = torch.arange(K, device=self.c.device)
        # Do not perturb the underlying global noise, dropout or optimizer streams.
        self.rng = torch.Generator(device=self.c.device).manual_seed(93200 + seed)

    def __len__(self):
        return len(self.bank.early)

    def sample(self, size, correct=False):
        data = self.bank
        orig = data.early
        device = self.c.device
        ix = torch.randint(0, len(self) * 3 * K, (size,), device=device)
        f, slot, t = ix // (3 * K), ix // K % 3, ix % K
        b = (slot - 1).clamp_min(0)
        u, v = torch.rand(2, size, generator=self.rng, device=device)
        offset = (u * (data.lengths[f, b] - K + 1)).long()
        use = (slot > 0) & (v < self.p)
        relative = torch.where(use, offset, t)
        j = data.starts[f, b] + relative
        c = torch.where(
            use[:, None, None], data.features[data.context[j]], orig.c[f, slot]
        )
        local = torch.where(use[:, None], data.local[j], orig.local[f, slot, t])
        age = torch.where(use, data.age[j], orig.age[f, slot, t])
        target = torch.where(
            use[:, None, None], data.target[j[:, None] + self.steps], orig.y[f, slot, t]
        )
        # All windows are valid. Limit the repair intervention to original scope.
        extra = None
        if correct:
            triggered = (slot == 2) & (relative < 3)
            extra = (orig.y[f, 1, relative.clamp_max(K - 1)], triggered)
        return c, local, age, target, orig.valid[f, slot, t], extra
