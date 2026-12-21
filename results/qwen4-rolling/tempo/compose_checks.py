"""Verify fixed-LM, identical pickup replays. Report secondary live comparisons separately."""

import argparse
import json
from pathlib import Path

from pro_stats import compare
from reach_records import collect
from report import get, q

from extract import save

SEEDS = ("", "2")
VARIANTS = ("aligned", "translated", "factored")
METHODS = [m + s for s in SEEDS for m in VARIANTS]
HASHES = {
    "aligned": "91e709d42994ee8b",
    "translated": "9220e0647a15361a",
    "factored": "415638b7aecf1f1b",
    "aligned2": "88cde4cfcb0fdcb3",
    "translated2": "46baa3834e5405e0",
    "factored2": "dbebf0c28cc973ae",
}


def report(fixed, files):
    trials = [r for f in files for r in get(f)]
    live = {}
    for x in trials:
        if x["group"] != "task":
            continue
        name = x["who"] + "-" + x["mode"] if x["who"] != "pi" else "pi"
        live.setdefault(name, []).append(x)
    assert len(live) == 5 and all(len(g) == 50 for g in live.values())
    link = {
        f"{a} vs {b}": compare(live[a], live[b])
        for a in ("qwen-aligned", "qwen-translated")
        for b in live
        if a != b
    }
    branches, counts, contrasts = {}, {}, {}
    assert sorted(fixed) == sorted(METHODS)
    for k, g in fixed.items():
        assert len(g) == 50
        for r, u in zip(g, fixed["aligned"], strict=True):
            assert all(
                r[m] == u[m]
                for m in (
                    "case",
                    "family",
                    "image",
                    "init",
                    "reset",
                    "prefix",
                    "handoff",
                    "goal",
                    "orig",
                    "correct",
                )
            )
            assert u["control"] == u["orig"] and r["mode"] == k
            assert r["weight"] == HASHES[k]
            assert r["carried"] == (r["handoff"] is not None)
        branches[k] = [dict(r, elapsed=r["steps"] * 50) for r in g]
        counts[k] = {
            "n": len(g),
            "ok": sum(x["ok"] for x in g),
            "held": sum(x["held"] == 50 for x in g),
            "lift": sum(x["lifted"] for x in g),
            "right": sum(x["correct"] for x in g),
            "transport": sum(x["carried"] for x in g),
            "median_s": q(x["steps"] * 0.05 for x in g if x["ok"]),
            "restored": sum(x["restored"] for x in g),
        }
    for seed in SEEDS:
        for m, n in [
            ("aligned", "factored"),
            ("translated", "factored"),
            ("translated", "aligned"),
        ]:
            a, b = m + seed, n + seed
            contrasts[a + " vs " + b] = compare(branches[a], branches[b])
    return {"live": link, "conditions": counts, "fixed": contrasts}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--live", type=Path, default=Path("pro-q.gz"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    if a.folder:
        save(
            a.out,
            collect(
                a.root, get(a.live), Path("proQ/aligned"), a.folder, "task", METHODS
            ),
        )
    if a.files:
        print(
            json.dumps(
                report(get(a.out), a.files), sort_keys=True, indent=1, allow_nan=False
            )
        )
