"""Same complete data and seed schedules; load RGB once for paired fits."""

import copy
from pathlib import Path

import torch
from student_train import arguments, data, train


def ordinary(cache, meta):
    n = cache["regular_size"]
    assert len(cache["pixels"]) == n + meta["recovery_samples"]
    z = {
        k: (t[:n] if k != "early_index" else t)
        for k, t in cache.items()
        if torch.is_tensor(t)
    }
    assert z["early_index"].max().item() < n
    clear = {
        k: v
        for k, v in meta.items()
        if not k.startswith("recovery_")
        and k not in ("span", "begin_case", "corrective")
    }
    clear["samples"] = n
    return z, clear


def repeat(a):
    assert a.corrections and a.require_replay and a.initial and a.bs == 128
    assert a.corrective == 0.25 and not a.language_samples
    torch.set_num_threads(2)
    full = data(a)
    base = ordinary(*full)
    for mode in a.runs.split(","):
        name, idx = mode.split("-")
        i = int(idx)
        b = copy.copy(a)
        b.seed = a.seed + i - 1
        b.dest = Path(f"{a.dest}_{name}_{i}")
        assert name in ("new", "plain", "partial")
        if name == "partial":
            b.blind_count = 16
        if name == "plain":
            b.corrections = None
        train(b, base if name == "plain" else full)


if __name__ == "__main__":
    p = arguments()
    p.add_argument(
        "--runs", default="new-2,plain-3,new-3,partial-1,partial-2,partial-3"
    )
    repeat(p.parse_args())
