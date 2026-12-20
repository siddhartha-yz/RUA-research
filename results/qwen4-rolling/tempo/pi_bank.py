"""A reproducible sample of exactly the same action examples for the additional OpenPI baseline.

The 18 legal pairs and all 432 training instructions are from bag_tasks. No
motion for a held-out pair, test text, or post hoc correction is included.
Each minibatch can sample the first and second halves equally. This preparatory
program deliberately does not depend on the OpenPI runtime.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from bag_data import sequence
from bag_tasks import TRAIN, train


def inventory(root, extra, fit):
    info = json.loads(fit.read_bytes())
    a, b = info["start"], info["end"] + 1
    assert (a, b) == (21500, 21644)
    data = list(sequence(root, extra, a, b))
    rng = np.random.default_rng(info["seed"] + 11)
    rng.shuffle(data)
    avail = np.cumsum([r[-1] for r in data]) <= 410000
    seq = sorted(data[: int(avail.sum())])
    assert sum(t[-1] for t in seq) == 409979 == info["samples"]
    assert len(seq) == info["episodes"] == 3254
    assert Counter(f"{kind}/{f.stem}" for f, kind, _, _ in seq) == info["counts"]
    return seq


def prep(a):
    seq = inventory(a.root, a.extra, a.fit)
    prompts = train()
    rng = np.random.default_rng(a.seed)
    messages = defaultdict(list)
    for i, v in enumerate(prompts):
        messages[v["code"]].append(i)
    assert sorted(messages) == sorted(TRAIN) and all(
        len(x) == 24 for x in messages.values()
    )
    n = a.each * 2
    a.dest.mkdir(parents=True, exist_ok=False)
    maps = {}
    for k, shape, dtype in (
        ("image", (2, 128, 128, 3), "u1"),
        ("hand", (9,), "d"),
        ("controls", (10, 7), "f"),
        ("mask", (10,), "u1"),
        ("message", (), "i4"),
        ("source", (2,), "i4"),
    ):
        maps[k] = np.lib.format.open_memmap(
            a.dest / f"{k}.npy", mode="w+", dtype=dtype, shape=(n, *shape)
        )
    by_file = defaultdict(list)
    for group in (0, 1):
        members = [i for i, row in enumerate(seq) if (row[1] == "two") == bool(group)]
        lengths = np.cumsum([seq[i][-1] for i in members])
        assert int(lengths[-1]) == [141013, 268966][group]
        positions = rng.integers(lengths[-1], size=a.each)
        files = np.searchsorted(lengths, positions, side="right")
        for i, (idx, pos) in enumerate(zip(files, positions, strict=True)):
            offset = pos - (lengths[idx - 1] if idx else 0)
            by_file[members[idx]].append((i + group * a.each, int(offset)))
    digest = hashlib.sha256()
    for index, (f, kind, labels, size) in enumerate(seq):
        digest.update(f"{f!s}-{size}\n".encode())
        if index not in by_file:
            continue
        code = "".join(map(str, labels))
        options = [c for c in TRAIN if c.startswith(code)]
        assert len(options) == (1 if kind == "two" else 3)
        take, at = map(np.array, zip(*by_file[index], strict=True))
        assert min(at) >= 0 and max(at) < size
        with np.load(f.with_suffix(".npz")) as z:
            rgb = z["rgb"]
            h = z["hand"]
            u = z["actions"]
            assert len(h) == len(rgb) == len(u) >= size
            win = at[:, None] + np.arange(10)
            maps["controls"][take] = u[win.clip(0, size - 1)]
            maps["mask"][take] = win < size
            maps["image"][take] = rgb[at]
            maps["hand"][take] = h[at]
            maps["source"][take] = np.c_[np.full(len(at), index), at]
        for row in take:
            choice = options[int(rng.integers(len(options)))]
            maps["message"][row] = messages[choice][int(rng.integers(24))]
        if index % 250 == 0:
            print(index, len(seq), flush=True)
    for m in maps.values():
        m.flush()
    counts = Counter(prompts[int(i)]["code"] for i in maps["message"])
    assert set(counts) == set(TRAIN) and np.isfinite(maps["controls"]).all()
    meta = {
        "bank": n,
        "each": a.each,
        "seed": a.seed,
        "eligible": 409979,
        "paths": digest.hexdigest()[:16],
        "episodes": len(by_file),
        "examples": len(np.unique(maps["source"], axis=0)),
        "pairs": counts,
        "prompts": len(np.unique(maps["message"])),
        "valid": int(maps["mask"].sum()),
    }
    for k in ("message", "source", "controls", "mask", "hand"):
        meta[k + "_hash"] = hashlib.sha256(maps[k].tobytes()).hexdigest()[:16]
    print(meta, flush=True)
    (a.dest / "bank.json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path("room-flat"))
    p.add_argument("--extra", type=Path, default=Path("bag-singles"))
    p.add_argument("--fit", type=Path, default=Path("bagfit3/read/fit.json"))
    p.add_argument("--each", type=int, default=32768)
    p.add_argument("--seed", type=int, default=599117)
    prep(p.parse_args())
