"""Summarize frequent early contact and paired single-command changes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("keep", "drop", "normal")


def early(r):
    return r["alarm"] is not None and r["alarm"] <= 0


def verify(rows):
    assert len(rows) == 104
    assert {(r["source"], r["trial"]) for r in rows} == {
        (s, t) for s in range(13) for t in range(8)
    }
    for r in rows:
        assert r["mm"] == 15 + 15 * (r["trial"] >= 4)
        assert type(r["excluded"]) is bool
        keys = {"source", "trial", "mm", "excluded"}
        if r["excluded"]:
            assert set(r) == keys
            continue
        a = r["alarm"]
        assert a is None or (type(a) is int and -482 <= a <= 500 and a % 2 == 0)
        keys.update({"keep", "alarm"})
        if early(r):
            keys.update({"drop", "normal"})
        assert set(r) == keys
        for style in METHODS if early(r) else ["keep"]:
            q = r[style]
            assert set(q) == (
                {"first", "second", "delta", "integral"}
                if early(r)
                else {"first", "second"}
            )
            assert type(q["first"]) is bool and type(q["second"]) is bool
            if early(r):
                assert all(
                    type(q[k]) in (int, float) and 0 <= q[k] < 1e10
                    for k in ("delta", "integral")
                )
                assert 0 <= q["delta"] <= 4
                if style == "keep":
                    assert q["delta"] == 0


def win(r, mode="keep"):
    q = r[mode] if early(r) else r["keep"]
    return int(q["first"] and q["second"])


def med(xs):
    return round(float(np.median(xs)), 7) if xs else None


def count(group):
    sub = [r for r in group if early(r)]
    scores = {
        "n": len(group),
        "early": len(sub),
        "first_out": sum(r["keep"]["first"] for r in group),
    }
    for name, y in [("fail", 0), ("pass", 1)]:
        seq = [r for r in group if win(r) == y]
        scores[name] = {
            "n": len(seq),
            "sources": len({r["source"] for r in seq}),
            "alarm_by": {
                str(t): sum(r["alarm"] is not None and r["alarm"] <= t for r in seq)
                for t in [-300, -200, -100, 0, 500]
            },
            "early_ms": med([r["alarm"] for r in seq if early(r)]),
        }
    for mode in METHODS:
        better = sum(win(r, mode) > win(r) for r in sub)
        worse = sum(win(r, mode) < win(r) for r in sub)
        changes = [r for r in sub if r[mode]["delta"] > 0]
        diff = [r[mode]["integral"] - r["keep"]["integral"] for r in sub]
        scores[mode] = {
            "success": sum(win(r, mode) for r in group),
            "early_success": sum(win(r, mode) for r in sub),
            "changed": len(changes),
            "rescued": better,
            "lost": worse,
            "first_out": sum(r.get(mode, r["keep"])["first"] for r in group),
            "mean_integral": round(sum(r[mode]["integral"] for r in sub) / len(sub), 7)
            if sub
            else None,
            "median_integral": med([r[mode]["integral"] for r in sub]),
            "median_shift": med(diff),
            "weaker": sum(x < 0 for x in diff),
            "stronger": sum(x > 0 for x in diff),
            "nonzero": sum(r[mode]["integral"] > 0 for r in sub),
        }
        assert scores[mode]["success"] == scores["pass"]["n"] + better - worse
    return scores


def bootstrap(rows):
    groups = [[r for r in rows if r["source"] == i] for i in range(13)]
    samples = np.random.default_rng(797122).integers(0, 13, (10000, 13))

    def est(num, den):
        n = np.array(num)
        d = np.array(den)
        ds = d[samples].sum(1)
        take = ds > 0
        if not d.sum():
            return None
        bs = n[samples].sum(1)[take] / ds[take]
        return {
            "n": int(d.sum()),
            "value": round(float(n.sum() / d.sum()), 6),
            "interval": np.quantile(bs, [0.025, 0.975]).round(6).tolist(),
            "effective": int(take.sum()),
        }

    ans = {}
    for key, y in [("recall", 0), ("false_alarm", 1)]:
        ans[key] = est(
            [sum(early(r) and win(r) == y for r in g) for g in groups],
            [sum(win(r) == y for r in g) for g in groups],
        )
    for key in ("drop", "normal"):
        ans[key] = est(
            [sum(win(r, key) - win(r) for r in g) for g in groups],
            [len(g) for g in groups],
        )
        ans[key + "_impulse"] = est(
            [
                sum(r[key]["integral"] - r["keep"]["integral"] for r in g if early(r))
                for g in groups
            ],
            [sum(early(r) for r in g) for g in groups],
        )
    return ans


def summary(rows):
    verify(rows)
    sub = [r for r in rows if not r["excluded"]]
    return {
        "excluded": len(rows) - len(sub),
        "all": count(sub),
        "paired": bootstrap(sub),
        "sizes": {str(d): count([r for r in sub if r["mm"] == d]) for d in (15, 30)},
        "per_source": [count([r for r in sub if r["source"] == i]) for i in range(13)],
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    trials = (
        [
            r
            for i in range(13)
            for r in json.loads((a.raw / f"{i:02d}.json").read_text())
        ]
        if a.raw
        else json.loads(
            gzip.decompress((HERE / "touch_branch_scores.json.gz").read_bytes())
        )
    )
    results = summary(trials)
    if a.export:
        a.export.write_bytes(
            gzip.compress(
                json.dumps(trials, allow_nan=False, sort_keys=True).encode(), mtime=0
            )
        )
    print(json.dumps(results, allow_nan=False, indent=2, sort_keys=True))
