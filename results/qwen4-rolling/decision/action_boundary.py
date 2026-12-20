"""Compare when a label is requested, used, and reflected in Cartesian commands."""

import argparse
import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from math import isfinite

ROOT = Path(__file__).resolve().parent / "results"


def orders():
    with gzip.open(ROOT / "orders_first.json.gz", "rt") as f:
        return {r["label"]: r for r in json.load(f) if r["label"].startswith("overlap")}


def extract(folder, records):
    import numpy as np

    windows = {}
    starts = {}
    for name, r in records.items():
        raw = folder / f"{r['i']:03d}_{name}_{r['seed']}.npz"
        event = r["events"][1]
        start, used = event["required"], event["used"]
        with np.load(raw, allow_pickle=False) as data:
            cmd = data["cmd"]
            prefix = (cmd[:start], data["poses"][: start + 1], data["path"][: start + 1])
            previous = starts.setdefault(r["i"], prefix)
            assert all(np.array_equal(x, y) for x, y in zip(prefix, previous))
            first = used + int(np.flatnonzero((cmd[used:, :2] != 0).any(axis=1))[0])
            assert np.isfinite(cmd[start : first + 1]).all()
            windows[name] = dict(start=start, cmd=cmd[start : first + 1].tolist())
    return windows


def difference(a, b, channels):
    for offset, (x, y) in enumerate(zip(a, b)):
        if any(x[k] != y[k] for k in channels):
            return offset
    return None


def check(records, windows):
    assert set(records) == set(windows) and len(records) == 12
    early = defaultdict(list)
    print("run scene goal success required observed used first_xy")
    for key in sorted(records):
        r = records[key]
        e = r["events"][1]
        start, used = e["required"], e["used"]
        assert e["plan"] and e["code"] == r["goal"]
        assert used == max(start, e["observed"]) == r["actions"][1]["t"]
        w = windows[key]
        cmd, wait = w["cmd"], used - start
        assert w["start"] == start and wait >= 0
        assert all(len(u) == 7 and all(isfinite(x) for x in u) for u in cmd)
        assert all(not any(u[:6]) for u in cmd[:wait])
        first = next(i for i, u in enumerate(cmd) if any(u[:2]))
        assert first == len(cmd) - 1 and first - wait == 7
        assert all(u[2] > 0 for u in cmd[wait:first])
        print(key, r["i"], r["goal"], int(r["audit"]["success"]), start,
              e["observed"], used, start + first)
        if not wait:
            early[r["i"]].append(key)

    counts = [0, 0, 0]
    print("pair first_different_7d first_different_xyz first_different_xy both_succeeded")
    for runs in early.values():
        for left, right in combinations(runs, 2):
            a, b = records[left], records[right]
            if a["goal"] == b["goal"]:
                continue
            start = windows[left]["start"]
            assert start == windows[right]["start"]
            x, y = windows[left]["cmd"], windows[right]["cmd"]
            whole = difference(x, y, range(7))
            xyz = difference(x, y, range(3))
            xy = difference(x, y, range(2))
            assert xy == 7 and whole in (0, 7)
            if whole == 0:
                assert [k for k in range(7) if x[0][k] != y[0][k]] == [3, 4, 5]
                assert xyz == 6
            else:
                assert xyz == 7
            success = a["audit"]["success"] and b["audit"]["success"]
            print(left, right, start + whole, start + xyz, start + xy, int(success))
            counts[0] += 1
            counts[1] += whole == 7
            counts[2] += success
    assert counts == [9, 1, 3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, help="optional private orders_first directory")
    args = parser.parse_args()
    rows = orders()
    if args.raw:
        data = extract(args.raw, rows)
        print(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")))
    else:
        check(rows, json.loads((ROOT / "action_boundary.json").read_text()))
