"""Factorial crossover. A unit is one reset and both goal requests."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import get


def signatures(r):
    return r["prefix"], r["command_prefix"], r["prefix_hand"], r["lifted_early"]


def compare(a, b):
    assert a.keys() == b.keys()
    diff = np.array([int(a[i]) - int(b[i]) for i in sorted(a)])
    rng = np.random.default_rng(77871)
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    return {
        "n": len(a),
        "gain": int((diff > 0).sum()),
        "loss": int((diff < 0).sum()),
        "change": round(float(diff.mean()), 5),
        "interval": np.round(np.quantile(boot, [0.025, 0.975]), 5).tolist(),
    }


def crossed(data, keys=("cross", "shiftcross")):
    results = {}
    for group in keys:
        hist = defaultdict(dict)
        groups = defaultdict(list)
        for corner in ("00", "01", "10", "11"):
            for r in data["runs"][group + corner]:
                i, k, y = r["case"], r["at"], r["goal"]
                assert r["replay"] and y in (3, 4)
                assert hist[i].setdefault("init", r["reset"]) == r["reset"]
                assert hist[i].setdefault((corner[0], k), signatures(r)) == signatures(
                    r
                )
                groups[k, corner].append(r)
        starts = set(hist)
        assert len({s["init"] for s in hist.values()}) == len(starts)
        results[group] = {}
        for t in sorted({k for k, _ in groups}):
            arms = {}
            counts = {}
            for corner in ("00", "11") if t == 0 else ("00", "01", "10", "11"):
                rs = groups[t, corner]
                grid = {(r["case"], r["goal"]): r for r in rs}
                assert len(grid) == len(rs) == 2 * len(starts)
                wins = {i: bool(grid[i, 3]["ok"] and grid[i, 4]["ok"]) for i in starts}
                arms[corner] = wins
                by = {}
                for j, dest in enumerate(("rack", "cabinet")):
                    y = j + 3
                    r = [grid[i, y] for i in starts]
                    by[dest] = {
                        "success": sum(x["ok"] for x in r),
                        "other": sum(7 - y in x["wrong"] for x in r),
                        "no_place": sum(not x["ok"] and not x["wrong"] for x in r),
                        "extended": sum(x["ok"] and x["after"] == 1 for x in r),
                        "drift_gt_cm": sum(x["ok"] and x["drift"] > 10 for x in r),
                    }
                p = [i for i in starts if grid[i, 3]["lifted_early"]]
                counts[corner] = dict(
                    n=len(starts),
                    both=sum(wins.values()),
                    both_extended=sum(
                        wins[i] and all(grid[i, y]["after"] == 1 for y in (3, 4))
                        for i in starts
                    ),
                    both_under_cm=sum(
                        wins[i] and all(grid[i, y]["drift"] <= 10 for y in (3, 4))
                        for i in starts
                    ),
                    postcheck_causes={
                        reason: sum(
                            r["ok"]
                            and reason in r.get("postcheck", {}).get("reasons", [])
                            for r in rs
                        )
                        for reason in ("touch", "site", "shift")
                    }
                    if all(not r["ok"] or "postcheck" in r for r in rs)
                    else None,
                    lifted=len(p),
                    both_if_lifted=sum(wins[i] for i in p),
                    **by,
                )
            tests = [("11", "00")]
            if t:
                tests.extend([("01", "00"), ("11", "10"), ("10", "00"), ("11", "01")])
            results[group][t] = {
                "cells": counts,
                "contrasts": {a + "-" + b: compare(arms[a], arms[b]) for a, b in tests},
            }
    return results


def check(data):
    saved = data.get("original", {})
    if not saved:
        return {}
    assert saved.keys() == {"cross10", "cross11"}
    keys = (
        "goal",
        "steps",
        "ok",
        "wrong",
        "init",
        "reset",
        "at",
        "case",
        "actions",
        "prefix",
    )
    changed = {}
    for key, rows in saved.items():
        group = []
        for r in rows:
            (new,) = [
                x
                for x in data["runs"][key]
                if (x["case"], x["at"], x["goal"]) == (r["case"], r["at"], r["goal"])
            ]
            assert r["replay"] and new["rerun"] == "recheck" + key[-2:]
            group.append([r["goal"], [i for i in keys if r[i] != new[i]]])
        changed[key] = group
    return changed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    a = p.parse_args()
    info = get(a.data)
    print(
        json.dumps(
            {"changes": check(info), "contrasts": crossed(info)},
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
