"""Re-match published LoopQ rows on LIBERO-Plus. Read only the public JSONL data files."""

import argparse
import hashlib
import json
from pathlib import Path

FILES = {
    "groot_n17/full_precision": "e033dbf11113eddf11ddf940b96ab4c0bf265a5e36bcecddb6e897b1eb8ad7f0",
    "groot_n17/qtip": "ee110d3b822f9675019c440b378e8c27a3caa6cb0325929edeea76149c3c12e6",
    "groot_n17/closed_loop_calibration": "b528a8d53dddc55fa9352aa24d07551468ec14ec35e3209f6ac59e3e00daba86",
    "groot_n17/loopq": "bded559408c3d46d15fac0947e0ed34508bf798a2c9c8bef2a036b55eea3ed5b",
    "pi05/full_precision": "321fe658ed356b5ab8b6d9346e684ac22ffbe6a83ed75bf385f6ec92e754fac1",
    "pi05/closed_loop_calibration": "209453de3c078587bf4e3374867c7f35c92def531cb07651cede123e35fabfd8",
}
FIELDS = (
    "suite",
    "task",
    "name",
    "episode",
    "seed",
    "noise_seed",
    "base_task",
    "category",
    "difficulty_level",
)


def parse(root, name):
    p = root / (name + ".jsonl")
    b = p.read_bytes()
    if hashlib.sha256(b).hexdigest() != FILES[name]:
        raise ValueError("File differs from the revision used for comparison")
    rows = [json.loads(l) for l in b.splitlines() if l.strip()]
    assert len(rows) == len({(r["suite"], r["task"]) for r in rows}) == 1000
    assert all(isinstance(r["success"], bool) for r in rows)
    assert sum(r["category"] == "Camera Viewpoints" for r in rows) == 500
    return {tuple(x[f] for f in FIELDS): x["success"] for x in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="results/libero_plus from the revision in coverage_literature.md",
    )
    a = parser.parse_args()
    results = {k: parse(a.root, k) for k in FILES}
    for m in ("groot_n17", "pi05"):
        rows = {k.split("/")[1]: v for k, v in results.items() if k.split("/")[0] == m}
        print(m, {k: sum(v.values()) for k, v in rows.items()})
        for left, right in (
            ("loopq", "full_precision"),
            ("loopq", "closed_loop_calibration"),
            ("closed_loop_calibration", "qtip"),
            ("closed_loop_calibration", "full_precision"),
        ):
            if left not in rows or right not in rows:
                continue
            x, y = rows[left], rows[right]
            assert x.keys() == y.keys()
            gained = sum(x[k] and not y[k] for k in x)
            lost = sum(y[k] and not x[k] for k in x)
            assert gained - lost == sum(x.values()) - sum(y.values())
            print(
                left,
                "vs",
                right,
                "gained",
                gained,
                "lost",
                lost,
                "changed",
                gained + lost,
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    main()
