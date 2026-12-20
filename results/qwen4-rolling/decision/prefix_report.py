"""Check in-session paired branches. No raw words, token ids or hidden states."""

import argparse
import gzip
import json
import random
from pathlib import Path

from stream_report import distribution, matched


def summarize(records):
    allowed = {
        "num",
        "branch",
        "worker",
        "longer",
        "change",
        "origin",
        "take",
        "available",
        "received",
        "inserted",
        "cached",
        "post_cap",
        "generated",
        "old",
        "correct",
        "valid",
    }
    assert len(records) == 184
    table = {}
    for r in records:
        assert set(r) == allowed and all(
            v is None or type(v) in (bool, int) for v in r.values()
        )
        b = (r["num"], r["branch"], r["longer"], r["change"])
        assert b not in table
        table[b] = r
        assert not (r["change"] and r["correct"] and r["old"])
        if not r["change"]:
            assert r["old"] == r["correct"]
        n = 48 + (-(r["origin"] + 47)) % 4
        assert r["take"] == n + 48 * int(r["longer"])
        assert r["post_cap"] == 768 - n - 48 and 0 < r["available"] <= n + 48
        if r["received"]:
            assert r["available"] >= r["take"]
            assert 0 < r["generated"] <= r["post_cap"]
            assert 0 <= r["cached"] < r["origin"] + r["take"] + r["inserted"]
        else:
            assert (
                not r["correct"]
                and not r["valid"]
                and r["cached"] is None
                and r["generated"] is None
            )
    rng = random.Random(778161)
    order = list(range(2, 48))
    rng.shuffle(order)
    for step, j in enumerate([0] + order, -1):
        choices = [(later, c) for later in (False, True) for c in (False, True)]
        rng.shuffle(choices)
        if step == -1:
            continue
        a = records[4 * step : 4 * step + 4]
        assert [(r["num"] * 2 + r["branch"], r["longer"], r["change"]) for r in a] == [
            (j, *pair) for pair in choices
        ]
        assert all(r["worker"] == int(step >= 28) for r in a)
        for key in ["origin", "available", "post_cap"]:
            assert len({r[key] for r in a}) == 1
        for c in [True, False]:
            assert len({r["inserted"] for r in a if r["change"] == c}) == 1
    out = {
        "parents": 46,
        "branches": len(records),
        "cached": distribution(r["cached"] for r in records if r["cached"] is not None),
    }
    totals = {}
    for l, key in [(False, "short"), (True, "long")]:
        scores = {}
        for i in range(1, 24):
            for j in range(2):
                orig = table[i, j, l, False]
                flip = table[i, j, l, True]
                assert orig["received"] == flip["received"]
                scores[i, j] = {
                    "both": int(orig["correct"] and flip["correct"]),
                    "correct_keep": int(orig["correct"]),
                    "correct_replace": int(flip["correct"]),
                    "old_on_replace": int(flip["old"]),
                    "neither": int(not orig["correct"] and not flip["correct"]),
                    "received": int(orig["received"]),
                    "invalid": int(not orig["valid"]) + int(not flip["valid"]),
                    "hit_limit": sum(
                        r["generated"] == r["post_cap"] for r in (orig, flip)
                    ),
                }
        totals[key] = {
            metric: {b: r[metric] for b, r in scores.items()}
            for metric in scores[(1, 0)]
        }
        out[key] = {metric: sum(v.values()) for metric, v in totals[key].items()}
    out["long-short"] = {
        k: matched(totals["long"][k], totals["short"][k], "mean")
        for k in ("both", "correct_keep", "correct_replace", "old_on_replace")
    }
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--raw", nargs=2, type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    data = (
        b"".join(f.read_bytes() for f in args.raw)
        if args.raw
        else gzip.decompress(
            (Path(__file__).parent / "results" / "prefix.jsonl.gz").read_bytes()
        )
    )
    report = summarize([json.loads(l) for l in data.splitlines()])
    if args.export:
        args.export.write_bytes(gzip.compress(data, mtime=0))
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
