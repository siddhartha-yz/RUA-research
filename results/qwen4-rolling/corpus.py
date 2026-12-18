"""Group-preserving splits and strictly causal policy features for the action readout."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from policy import K
from selection import split


def local_inputs(state, prev_state, prev_command):
    return np.concatenate(
        [state, prev_command, state[..., :3] - prev_state[..., :3]], -1
    ).astype("float32")


def examples(path):
    # Model inputs do not contain identifiers, event or simulation metadata.
    with np.load(path, allow_pickle=False) as z:
        target = z["target"].astype(np.float32)
        valid = z["valid"]
        state = z["paths"]
        actual = z["actual"]
        pre = z["past_state"]
        old = z["past"]
        lag = int(z["ktick"]) - int(z["btick"])
        assert pre.shape == (21, 9) and old.shape == (20, 7)
        assert np.array_equal(state[0, 0], state[1, 0])
        assert np.array_equal(pre[-1], state[0, 0])
        assert valid[:, :10].all() and lag >= K
        inputs = []
        supervision = []
        masks = []
        for j in range(2):
            inputs.append(
                local_inputs(
                    state[j, :10],
                    np.concatenate([pre[-2:-1], state[j, :9]]),
                    np.concatenate([old[-1:], actual[j, :9]]),
                )
            )
            supervision.append(np.stack([target[j, t : t + K] for t in range(K)]))
            masks.append(np.stack([valid[j, t : t + K] for t in range(K)]))
        assert np.array_equal(inputs[0][0], inputs[1][0])
        # Before k follow the common prefix and the reference continuation.
        # The other branch's future never becomes an input at any earlier instant.
        pre_local = local_inputs(pre[-11:-1], pre[-12:-2], old[-11:-1])
        ref = np.concatenate([old[-K:], target[0, :K]])
        pre_y = np.stack([ref[t : t + K] for t in range(K)]).astype(np.float32)
        y = np.stack([pre_y, *supervision])
        masks = np.stack([np.ones((K, K), bool), *masks])
        local = np.stack([pre_local, *inputs])
        age = (
            np.stack([np.arange(lag - K, lag), np.arange(K), np.arange(K)]).astype(
                np.float32
            )
            / K
        )
        return {"local": local, "age": age, "y": y, "valid": masks}


@dataclass
class Batch:
    keys: list
    group: list
    c: torch.Tensor
    local: torch.Tensor
    age: torch.Tensor
    y: torch.Tensor
    valid: torch.Tensor

    def __len__(self):
        return len(self.keys)

    def sample(self, size, correct=False):
        n = len(self) * 3 * K
        ix = torch.randint(0, n, (size,), device=self.c.device)
        f = ix // (3 * K)
        slot = ix // K % 3
        t = ix % K
        # Optional stress training only for matched histories at the switch.
        if correct:
            triggered = (slot == 2) & (t < 3)
            old = self.y[f, 1, t]
            extra = (old, triggered)
        else:
            extra = None
        return (
            self.c[f, slot],
            self.local[f, slot, t],
            self.age[f, slot, t],
            self.y[f, slot, t],
            self.valid[f, slot, t],
            extra,
        )


def files(root, split_name):
    for path in sorted(Path(root).glob("train-*/targets/*.npz")):
        with np.load(path, allow_pickle=False) as z:
            task, demo = str(z["task"]), int(z["demo"])
        if split(task, demo) == split_name:
            yield path, (task, demo)


def load(root, features, split_name, device, partial=False):
    keys, groups, c, items = [], [], [], []
    for path, group in files(root, split_name):
        feature = Path(features) / path.name
        if not feature.exists() and partial:
            continue
        with np.load(feature, allow_pickle=False) as f:
            a = f["features"]
        assert a.shape == (3, 9, 2048) and np.isfinite(a).all()
        keys.append(path.stem)
        groups.append(group)
        c.append(a)
        items.append(examples(path))
    if not partial:
        assert (
            len(keys)
            == {"train": 453, "dev": 58, "test": 130, "novel": 118}[split_name]
        )
        assert len(groups) == len(set(keys))
    data = {
        k: torch.as_tensor(np.stack([x[k] for x in items]), device=device)
        for k in items[0]
    }
    data["c"] = torch.as_tensor(np.stack(c), device=device)
    return Batch(keys, groups, **data)
