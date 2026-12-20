"""Construct RGB-conditioned supervision only for actions a teacher executed after a branch."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scene import frozen
from student import GAIN, LENGTH, OBJECT, SIZE, known, proprio


def manifest(directory, start, count, span, audited=False):
    assert count > 0 and span > 0
    directory = Path(directory)
    cases = {}
    available = Counter()
    records = []
    for f in sorted(directory.glob("*/*/*/[01234].json")):
        if not start <= int(f.parent.name) < start + count:
            continue
        r = json.loads(f.read_bytes())
        k, j, y = r["at"], r["case"], r["goal"]
        assert f == directory / r["mode"] / f"t{k}" / str(j) / f"{y}.json"
        assert 0 < k < r["steps"] and not r["native"]
        info = (r["start"], r["initial"], r["prefix"], k, r["mode"], r["seed"])
        prev, labels = cases.setdefault(j, (info, set()))
        assert prev == info and y not in labels
        labels.add(y)
        if audited:
            q = json.loads((Path("audit") / f).read_bytes())
            assert (
                q["verified"]
                and q["success"] == r["success"]
                and q["goal"] == y
                and q["steps"] == r["steps"]
            )
        if r["success"]:
            assert r["stable"][y] == r["steps"]
            n = min(r["steps"] - k, span)
            records.append((f.with_suffix(".npz"), r, n))
            available[y] += 1
    assert set(cases) == set(range(start, start + count)) and all(
        len(y) == 5 for _, y in cases.values()
    )
    return records, {
        "recovery_episodes": len(records),
        "recovery_labels": [available[i] for i in range(5)],
        "recovery_samples": sum(n for _, _, n in records),
        "recovery_prefixes": count,
        "begin_case": start,
        "span": span,
    }


def subset(f, r, n):
    k, y = r["at"], r["goal"]
    # Previous action and previous proprioception come from the executed prefix.
    # There are no teacher actions before k. The first supervised target is command k.
    with np.load(f) as z:
        state = z["states"]
        act = z["actions"].astype("f")
        hand = z["hand"]
        flags = z["checks"]
        assert frozen(state[: k + 1])[:16] == r["prefix"] and flags[-1, 9 + y]
        assert len(act) == len(hand) == r["steps"] == len(state) - 1 and k + n <= len(
            act
        )
        image = z["rgb"][k : k + n]
    past = slice(k - 1, k + n - 1)
    now = slice(k, k + n)
    t = state[now]
    xyz = np.concatenate((t[:, 10:13], t[:, 24:27], t[:, 31:34]), axis=1)
    grip = act[:, 6] > 0
    indx = (k + np.arange(n))[:, None] + np.arange(LENGTH)
    mask = indx < len(act)
    assert indx.min() == k and mask[:, 0].all()
    targets = np.c_[act[:, :6] / GAIN, grip][indx.clip(0, len(act) - 1)]
    obj = int(y >= 3)
    lift = int(np.flatnonzero(flags[:, 2 + obj])[0]) + 1
    result = {
        "x": proprio(hand[now], hand[past], act[past]),
        "c": np.tile(known(y), (n, 1)),
        "action": targets,
        "mask": mask,
        "xyz": (xyz - OBJECT) / SIZE,
        "phase": np.c_[flags[now, obj], flags[now, 2 + obj], grip[now]],
        "until": lift - k - np.arange(n),
        # The normal early pool never samples these rows. In a separately
        # selected condition, only pre-lift corrections may hide the site.
        "early": np.zeros(n, dtype=bool),
    }
    assert all(np.isfinite(v).all() for v in result.values())
    return result, image
