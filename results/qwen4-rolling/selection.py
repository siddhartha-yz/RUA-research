"""Fixed rollout selection without consulting actions or model outputs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def split(task, demo):
    if task.endswith(("/t03", "/t07")):
        return "novel"
    raw = f"{task}:{demo}:20261219".encode()
    value = int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") % 10
    return "test" if value < 2 else "dev" if value == 2 else "train"


def selected(root, which, number):
    candidates = defaultdict(list)
    for item in sorted(Path(root).glob("train-*/targets/*.npz")):
        with np.load(item, allow_pickle=False) as q:
            task, demo = str(q["task"]), int(q["demo"])
        if split(task, demo) != which:
            continue
        k = hashlib.sha256(f"{item.stem}/wall/20261219".encode()).hexdigest()
        candidates[task.split("/")[0]].append((k, task, demo, item))
    assert len(candidates) == 4
    samples = []
    for suite, collection in sorted(candidates.items()):
        groups = set()
        for rank, task, demo, item in sorted(collection):
            if (task, demo) in groups:
                continue
            groups.add((task, demo))
            samples.append(
                {
                    "key": item.stem,
                    "folder": item.parent.parent.name,
                    "task": task,
                    "split": which,
                    "suite": suite,
                    "order": rank[:16],
                }
            )
            if len(groups) == number:
                break
        assert len(groups) == number
    return samples


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--sets", nargs="+", default=["test", "novel"])
    ap.add_argument("--number", type=int, default=3)
    args = ap.parse_args()
    rows = [row for name in args.sets for row in selected(args.data, name, args.number)]
    print(json.dumps(sorted(rows, key=lambda x: (x["task"], x["order"])), indent=2))
