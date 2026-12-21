"""Check equality of motor history through the end of the common pickup."""

import argparse
import json
from pathlib import Path

import numpy as np
from pro_stats import compare
from reach_records import collect
from report import get, q
from scene import frozen

from extract import read, save

NAMES = ("original", "tracked", "world", "original_world")


def make(root, folder, live):
    rows = collect(root, live, Path("proQ/aligned"), folder, "swap", NAMES)
    for group in zip(*(rows[name] for name in NAMES), strict=True):
        prefixes = []
        for r in group:
            path = folder / r["mode"] / r["family"] / f"{r['case']:03d}"
            d = read((root / path).with_suffix(".json"))
            card = d["device"]
            assert (
                card["encoder"] == "6b92ffdf6ddfadcc"
                and card["camera"] == "bae1f65942d55680"
            )
            assert card["variant"] == r["mode"] and card["method"] == "site"
            assert card["digest"] == (
                "9220e0647a15361a" if "world" in r["mode"] else "91e709d42994ee8b"
            )
            with np.load((root / path).with_suffix(".npz")) as z:
                end = d["handoff"]
                curve = z["curve"]
                m = np.flatnonzero(curve[:, 3]) if len(curve) else []
                start = int(z["requests"][m[0], 0]) if len(m) else None
                assert start == end
                u = z["actions"][:end]
                state = z["states"][: None if end is None else end + 1]
                prefixes.append((u, state))
            r.update(
                handoff=end,
                prefix=frozen(u)[:16],
                sites=d["sites"],
                shifts=d["shifts"],
                site=d["goal_site"],
                weight=card["digest"],
            )
        for u, state in prefixes:
            np.testing.assert_array_equal(u, prefixes[0][0])
            np.testing.assert_array_equal(state, prefixes[0][1])
    return rows


def report(groups):
    assert set(groups) == set(NAMES)
    for rows in zip(*(groups[k] for k in NAMES), strict=True):
        for a in rows:
            assert all(
                a[k] == rows[0][k]
                for k in (
                    "family",
                    "case",
                    "site",
                    "sites",
                    "shifts",
                    "handoff",
                    "correct",
                    "prefix",
                    "image",
                    "goal",
                    "reset",
                )
            )
    ref = groups["original"]
    assert len(ref) == 50
    errors = [
        x["sites"][x["site"] - 1]
        for x in ref
        if x["site"] > 0 and x["sites"] is not None
    ]
    shifts = [
        x["shifts"][x["site"] - 1]
        for x in ref
        if x["site"] > 0 and x["shifts"] is not None
    ]
    data = {
        "furniture": len(errors),
        "actual_shift_mm": q(shifts),
        "estimated_error_mm": q(errors),
        "p95_mm": q(errors, 0.95),
    }
    for k, g in groups.items():
        data[k] = {
            "n": len(g),
            "lift": sum(x["lifted"] for x in g),
            "success": sum(x["ok"] for x in g),
            "held": sum(x["held"] == 50 for x in g),
            "correct": sum(x["correct"] for x in g),
            "first": sum(x["first"] > 0 for x in g),
            "by": {
                f: sum(x["ok"] for x in g if x["family"] == f)
                for f in sorted({x["family"] for x in g})
            },
        }

    def clock(k, changed):
        return [
            dict(x, elapsed=x["steps"] * 50)
            for x in groups[k]
            if x["site"] or not changed
        ]

    for a, b in [
        ("tracked", "original"),
        ("world", "original_world"),
        ("tracked", "world"),
    ]:
        data[a + " vs " + b] = {
            "all": compare(clock(a, False), clock(b, False)),
            "fixtures": compare(clock(a, True), clock(b, True)),
        }
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--live", type=Path, default=Path("pro-q.gz"))
    a = p.parse_args()
    if a.folder:
        save(a.out, make(a.root, a.folder, get(a.live)))
    print(json.dumps(report(get(a.out)), sort_keys=True, indent=1, allow_nan=False))
