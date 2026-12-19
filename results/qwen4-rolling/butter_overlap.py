"""Audit the selected fork against the training pool without exporting text or state."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from selection import split


def load(root, folder, row):
    base = root / folder
    key = row["id"]
    with np.load(base / "targets" / (key + ".npz"), allow_pickle=False) as z:
        group = (str(z["task"]), int(z["demo"]))
        prior_ms = 100 * (int(z["ktick"]) - int(z["btick"]))
    return group, prior_ms


def state(root, folder, row):
    with np.load(
        root / folder / "physics" / (row["id"] + "_physics.npz"), allow_pickle=False
    ) as z:
        # Omit simulator time. Compare the stored values, not rounded coordinates.
        return z["sim"][-1, 1:]


def counts(pool, ref):
    original = [r["initial"] for r in pool]
    updates = [r["new"] for r in pool]
    return {
        "pairs": len(pool),
        "original_matches": original.count(ref["initial"]),
        "update_matches": updates.count(ref["new"]),
        "both_match": sum(
            s == ref["initial"] and t == ref["new"]
            for s, t in zip(original, updates, strict=True)
        ),
        "new_prompts_as_updates": [
            updates.count(t)
            for t in ("Put the butter in the basket.", "Put the butter on the floor.")
        ],
        "new_prompts_as_originals": [
            original.count(t)
            for t in ("Put the butter in the basket.", "Put the butter on the floor.")
        ],
    }


def audit(root, plan):
    assert (
        hashlib.sha256(plan.read_bytes()).hexdigest()
        == "598ce79561cd77fc239ed11b9a7261fe06eba6da13bf321d02734923347a71aa"
    )
    target = json.loads(plan.read_text())[15]
    ref = next(
        r
        for r in json.loads(
            (root / target["folder"] / "observations/inputs.json").read_text()
        )
        if r["id"] == target["key"]
    )
    group, prior = load(root, target["folder"], ref)
    assert split(*group) == "test" and group[0] == "libero_object/t06"
    start = state(root, target["folder"], ref)
    same = equal = 0
    train = []
    subset = []
    for f in sorted(root.glob("train-*/observations/inputs.json")):
        folder = f.parents[1].name
        for r in json.loads(f.read_text()):
            g, _ = load(root, folder, r)
            if split(*g) != "train":
                continue
            train.append(r)
            same += int(group == g)
            if g[0] == group[0]:
                subset.append(r)
                equal += int(np.array_equal(start, state(root, folder, r)))
    assert len(train) == 453 and not same
    return {
        "initial_prior_age_ms": prior,
        "train_same_task_demo": same,
        "train_same_task_identical_fork_excluding_time": equal,
        "train": counts(train, ref),
        "train_same_task": counts(subset, ref),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--plan", type=Path, default=Path("plan.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.write_text(
        json.dumps(audit(a.data, a.plan), indent=2, allow_nan=False) + "\n"
    )
