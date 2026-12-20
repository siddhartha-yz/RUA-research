"""Separate changing the duration of the preamble from accelerating the same recipe."""

import argparse
import json
from pathlib import Path

from amend_records import collect, suite
from amend_stats import compare, key, metrics, slices
from report import get

from extract import save


def gather(root):
    spec = ("change_short", "brief", "depth/smooth.npz")
    return [collect(root, q, spec) for q in suite("test", "brief")]


def analysis(rows, original):
    full = {
        "plain": rows,
        **{k: original["runs"][k] for k in ["brief", "role", "fresh", "direct"]},
    }
    assert len(rows) == 144
    for trials in full.values():
        for x, y in zip(rows, trials, strict=True):
            assert key(x) == key(y)
            assert all(
                x[k] == y[k]
                for k in (
                    "goal",
                    "was",
                    "old",
                    "init",
                    "reset",
                    "image",
                    "change",
                    "when",
                )
            )
    assert all(x["mode"] == "brief" and x["before"] <= 16 for x in rows)
    for r in rows + full["brief"]:
        assert r["early"] == 0.15 and r["threshold"] == 0.50 and not r["reuse"]
    direct = {key(x): x for x in full["direct"]}
    groups = {k: dict(slices(v)) for k, v in full.items()}
    picked = ("all", "keep", "switch", "simple", "decide", "reuse", "t20", "t36")
    result = {k: {g: metrics(v[g], direct) for g in picked} for k, v in groups.items()}
    result["pairs"] = {}
    for a, b in (
        ("brief", "plain"),
        ("plain", "role"),
        ("plain", "fresh"),
        ("plain", "direct"),
    ):
        result["pairs"][a + "_minus_" + b] = {
            g: compare(groups[a][g], groups[b][g]) for g in picked
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--live", type=Path, default=Path(__file__).with_name("amend-live.gz")
    )
    a = p.parse_args()
    if a.root:
        data = gather(a.root)
        analysis(data, get(a.live))
        save(a.file, data)
    else:
        print(
            json.dumps(
                analysis(get(a.file), get(a.live)),
                sort_keys=True,
                indent=1,
                allow_nan=False,
            )
        )
