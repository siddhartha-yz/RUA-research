"""Check immediate correction strength, peak timing and eventual task outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from touch_branch_report import verify, win
from touch_servo_report import load, paired

HERE = Path(__file__).resolve().parent
WAYS = ("single", "sustained")
STRENGTHS = ("half", "full")


def check_metrics(v):
    assert set(v) == {"peak", "peak_at", "success", "i100"}
    assert type(v["success"]) is bool
    assert type(v["peak_at"]) is int and v["peak_at"] in range(0, 100, 2)
    for k in ("peak", "i100"):
        assert type(v[k]) is float and 0 <= v[k] < 1e9


def check(branch, rows):
    verify(branch)
    refs = {(p["source"], p["trial"]): p for p in branch}
    assert len(rows) == len(refs) == 104
    for r in rows:
        base = refs.pop((r["source"], r["trial"]))
        assert not base["excluded"] and r["mm"] == base["mm"]
        assert r["keep"]["success"] == bool(win(base))
        keys = {"source", "trial", "mm", "first", "keep"}
        if r["first"] is None:
            assert (
                set(r) == keys
                and set(r["keep"]) == {"success"}
                and "normal" not in base
            )
            continue
        assert type(r["first"]) is int and r["first"] in range(-500, 1, 2)
        check_metrics(r["keep"])
        keys.add("single")
        assert r["single"]["alarm"] == r["first"]
        if "normal" in base:
            keys.add("sustained")
            assert r["sustained"]["alarm"] == base["alarm"] >= r["first"] + 18
        assert set(r) == keys
        for name in WAYS:
            if name not in r:
                continue
            event = r[name]
            assert set(event) == {"alarm", "wait", "offset_mm", *STRENGTHS}
            assert event["wait"] == (-event["alarm"]) % 100
            assert 0 <= event["offset_mm"] < 1000
            if event["wait"] == 0:
                assert event["offset_mm"] == 0
            for strength in STRENGTHS:
                result = event[strength]
                check_metrics(result)
                if not event["offset_mm"] or event["alarm"] - r["first"] >= 100:
                    assert result == r["keep"]
                if r["keep"]["peak_at"] <= event["alarm"] - r["first"]:
                    assert result["peak"] >= r["keep"]["peak"]
    assert not refs


def mean(x):
    return round(float(np.mean(x)), 7)


def count(rows):
    obs = [r for r in rows if "single" in r]
    out = {
        "episodes": len(rows),
        "first_detected": len(obs),
        "present_at_start": sum(r["first"] == -500 for r in obs),
        "peak_at_first": sum(r["keep"]["peak_at"] == 0 for r in obs),
        "peak_in_first_ten": sum(r["keep"]["peak_at"] < 20 for r in obs),
        "success": sum(r["keep"]["success"] for r in rows),
        "original": {k: mean([r["keep"][k] for r in obs]) for k in ("i100", "peak")},
    }
    for way in WAYS:
        fired = [r for r in obs if way in r]
        tab = {
            "fired": len(fired),
            "actual_changes": sum(r[way]["offset_mm"] > 0 for r in fired),
            "already_success": sum(r["keep"]["success"] for r in fired),
            "median_wait_ms": float(np.median([r[way]["wait"] for r in fired])),
        }
        for strength in STRENGTHS:

            def new(r, way=way, strength=strength):
                return r[way][strength] if way in r else r["keep"]

            block = {"success": sum(new(r)["success"] for r in rows)}
            for k in ("i100", "peak", "success"):
                group = rows if k == "success" else obs
                stats = paired(
                    group, lambda r, key=k, fn=new: fn(r)[key] - r["keep"][key]
                )
                stats["absolute"] = mean([new(r)[k] for r in group])
                block[k + "_change"] = stats
            tab[strength] = block
        out[way] = tab
    return out


def summary(branch, rows):
    check(branch, rows)
    return {
        "all": count(rows),
        "without_left_edge": count([r for r in rows if r["first"] != -500]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    rows = (
        [
            r
            for i in range(13)
            for r in json.loads((a.raw / f"{i:02d}.json").read_text())
        ]
        if a.raw
        else load(HERE / "touch_first_scores.json.gz")
    )
    result = summary(load(HERE / "touch_branch_scores.json.gz"), rows)
    if a.export:
        a.export.write_bytes(
            gzip.compress(
                json.dumps(rows, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
