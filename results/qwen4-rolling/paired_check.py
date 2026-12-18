"""Matched input/token checks for the causal two-frame patch experiment, on dev only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from encode import Encoder
from parity import compare, rows
from timing import dist


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=58)
    a = p.parse_args()
    enc = Encoder(a.model)
    assert enc.compact
    enc.unfiltered = True
    items = list(rows(a.data))[: a.limit * 3]
    with np.load(a.ref) as z:
        ref = z["x"][: len(items)]
        tags = z["tags"][: len(items)]
    equal = []
    forward = []
    reverse = []
    single = []
    costs = {k: [] for k in ["current", "pair", "duplicated", "reversed"]}
    positions = []
    for j in range(0, len(items), 3):
        for k in range(j, j + 3):
            im, x, y = items[k]
            assert (
                hashlib.sha256(
                    im.tobytes() + x.encode() + b"\0" + y.encode()
                ).hexdigest()
                == tags[k]
            )
            h, cost = enc.get((im, im), x, y)
            costs["duplicated"].append(cost["total"])
            equal.append(h)
            if not np.array_equal(h, ref[k]):
                raise ValueError(f"Duplicate disagrees with reference, case {k}")
        a0 = items[j][0]
        im, x, y = items[j + 2]
        assert not np.array_equal(a0, im)
        records = {}
        for name, data in [("current", im), ("pair", (a0, im)), ("reversed", (im, a0))]:
            h, ms = enc.get(data, x, y)
            costs[name].append(ms["total"])
            records[name] = (h, ms["n"])
        assert len({z[1] for z in records.values()}) == 1
        positions.append(records["pair"][1])
        single.append(records["current"][0])
        forward.append(records["pair"][0])
        reverse.append(records["reversed"][0])
        if j % 30 == 0:
            print("verified", j // 3 + 1, positions[-1], flush=True)
    report = {
        "families": len(positions),
        "visual_positions": 72,
        "min_max_total_positions": [min(positions), max(positions)],
        "duplicate_vs_single_reference": compare(np.stack(equal), ref),
        "current_vs_single_reference": compare(np.stack(single), ref[2::3]),
        "pair_vs_current": compare(np.stack(forward), np.stack(single)),
        "forward_vs_reversed": compare(np.stack(forward), np.stack(reverse)),
        "cost_including_cold_ms": {k: dist(v) for k, v in costs.items()},
    }
    assert report["current_vs_single_reference"]["maxabs"] == 0
    assert (
        report["forward_vs_reversed"]["exact_rows"] == 0
        and report["pair_vs_current"]["exact_rows"] == 0
    )
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
