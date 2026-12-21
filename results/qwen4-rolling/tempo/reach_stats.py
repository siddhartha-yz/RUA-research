"""Generalization on separately timed runs and paired simulation interventions."""

import argparse
import json
from pathlib import Path

from pro_stats import compare, describe, key
from report import get, q


def fixed(d):
    reference = d["aligned"]
    assert len(reference) == len(set(map(key, reference))) == 50
    out = {}
    for name, rows in d.items():
        for x, r in zip(rows, reference, strict=True):
            assert r["control"] == r["orig"]
            assert x["mode"] == name and all(
                x[k] == r[k]
                for k in (
                    "goal",
                    "init",
                    "reset",
                    "image",
                    "orig",
                    "family",
                    "case",
                    "correct",
                )
            )
        out[name] = {
            "n": len(rows),
            "lift": sum(r["lifted"] for r in rows),
            "handoff": sum(r["carried"] for r in rows),
            "success": sum(r["ok"] for r in rows),
            "held": sum(r["held"] == 50 for r in rows),
            "ticks_success": q(r["steps"] for r in rows if r["ok"]),
            "error_mm": q(r["error"] for r in rows),
            "p90_mm": q((r["error"] for r in rows), 0.9),
            "correct": sum(r["correct"] for r in rows),
            "right_and_failed": sum(r["correct"] and not r["ok"] for r in rows),
            "restored": sum(r["restored"] for r in rows),
            "per_task": {
                f: sum(r["ok"] for r in rows if r["family"] == f)
                for f in sorted({r["family"] for r in rows})
            },
        }

    def sim(rows):
        return [dict(x, elapsed=x["steps"] * 50) for x in rows]

    for a, b in (
        ("moved", "aligned"),
        ("moved", "local"),
        ("world_moved", "world"),
        ("moved", "world_moved"),
    ):
        out[a + "_minus_" + b] = compare(sim(d[a]), sim(d[b]))
    return out


def live(rows):
    out = {}
    for group in ["task", "swap", "lan"]:
        by = {}
        for r in rows:
            if r["group"] != group or r["mode"] not in ["aligned", "moved", "pi"]:
                continue
            name = r["who"] + ("-" + r["mode"] if r["who"] != "pi" else "")
            by.setdefault(name, []).append(r)
        pretty = {}
        need = {"qwen-moved", "qwen-aligned", "ora-aligned", "ora-moved", "pi"}
        assert set(by) == need and all(
            len(x) == len(set(map(key, x))) == 50 for x in by.values()
        )
        for m, t in by.items():
            pretty[m] = describe(t)
            pretty[m]["per_task"] = {
                g: describe([r for r in t if r["family"] == g])
                for g in sorted({r["family"] for r in t})
            }
            if m != "qwen-moved":
                pretty[m]["moved_minus_this"] = compare(by["qwen-moved"], t)
        pretty["ora-moved"]["change"] = compare(by["ora-moved"], by["ora-aligned"])
        out[group] = pretty
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--fixed", action="store_true")
    a = p.parse_args()
    if a.fixed:
        assert len(a.files) == 1
        out = fixed(get(a.files[0]))
    else:
        out = live([r for f in a.files for r in get(f)])
    print(json.dumps(out, sort_keys=True, indent=1, allow_nan=False))
