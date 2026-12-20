"""Validate complete anonymized runs and recompute matched descriptive comparisons."""

import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = {
    "stream": ("continue", "empty", "image"),
    "event": ("poll16", "poll48", "notify"),
}
ORDER = ["stream", "event"]
B = 10000


def distribution(x):
    x = list(x)
    if not x:
        return None
    z = np.array(x, dtype=np.float64)
    assert np.isfinite(z).all()
    quant = np.quantile(z, [0, 0.5, 0.95, 1])
    return {
        "n": len(x),
        "minimum": round(float(quant[0]), 4),
        "median": round(float(quant[1]), 4),
        "p95": round(float(quant[2]), 4),
        "maximum": round(float(quant[3]), 4),
        "mean": round(float(z.mean()), 4),
    }


def schedule(which):
    modes = MODES[which]
    rand = random.Random(20261220 if which == "stream" else 12202026)
    delays = (
        [rand.randint(220, 540) for _ in range(24)] if which == "event" else [None] * 24
    )
    cases = list(range(2, 48))
    rand.shuffle(cases)
    for i in [0, 1] + cases:
        tasks = ([("fresh", False)] if which == "stream" else []) + [
            (m, c) for m in modes for c in (False, True)
        ]
        rand.shuffle(tasks)
        if i >= 2:
            for m, c in tasks:
                yield i // 2, i % 2, m, c, delays[i // 2]


def verify(rows, which, full=True):
    expected = list(schedule(which))
    block = 7 if which == "stream" else 6
    assert len(rows) % block == 0 and len(rows) <= len(expected)
    if full:
        assert len(rows) == len(expected)
    seen = {}
    fields = {
        "num",
        "branch",
        "mode",
        "change",
        "parts",
        "signal",
        "total",
        "valid",
        "old",
        "correct",
        "initial_ms",
        "total_ms",
    }
    if which == "event":
        fields.update(
            [
                "delay",
                "ack",
                "before",
                "actual_ms",
                "prior",
                "release_ms",
                "submit_ms",
                "next_ms",
                "answer_ms",
                "observed_ms",
            ]
        )
    else:
        fields.update(
            [
                "n",
                "from_token_ms",
                "interval_first_ms",
                "after_400",
                "before_ms",
                "next_ms",
                "answer_ms",
                "same_prefix",
                "same_initial",
                "same_no_image",
            ]
        )
    for idx, r in enumerate(rows):
        assert set(r) <= fields and all(
            isinstance(v, (int, float, bool)) and np.isfinite(v)
            for k, v in r.items()
            if k not in ("parts", "mode")
        )
        m, c = r["mode"], r["change"]
        k = (r["num"], r["branch"], m, c)
        assert k not in seen and (*k, r.get("delay")) == expected[idx]
        seen[k] = r
        assert 0 < r["total"] <= 768 and 0 < r["initial_ms"] <= r["total_ms"]
        assert type(c) is bool and type(r["signal"]) is bool
        assert not (r["correct"] and not r["valid"])
        if c:
            assert not (r["correct"] and r["old"])
        if not c and (r["signal"] or m == "fresh"):
            assert r["correct"] == r["old"]
        parts = r["parts"]
        history = 0
        for p in parts:
            assert set(p) == {"new", "generated", "cached", "history"}
            assert all(type(v) is int and v >= 0 for v in p.values())
            assert p["history"] == history and p["cached"] == max(0, history - 1)
            assert p["cached"] % 4 == 0 and p["generated"] > 0
            history += p["new"] + p["generated"]
        assert sum(p["generated"] for p in parts) == r["total"]
        assert parts[0]["new"] > 72
        if m == "fresh":
            assert not r["signal"] and len(parts) == 1
            continue
        if not r["signal"]:
            assert not r["correct"]
            continue
        assert len(parts) >= 2 and parts[-1]["new"] > 0
        assert 0 <= r["next_ms"] <= r["answer_ms"] <= r["total_ms"]
        n = sum(p["generated"] for p in parts[:-1])
        if which == "stream":
            assert 48 <= r["n"] <= 51 and n == r["n"] + 48
            assert 0 <= r["after_400"] <= 48
            assert 0 <= r["interval_first_ms"] <= r["from_token_ms"] <= r["before_ms"]
            assert abs(r["total_ms"] - r["before_ms"] - r["answer_ms"]) <= 0.002
            if m == "continue":
                assert len(parts) == 2
            else:
                assert len(parts) == 3 and parts[1]["generated"] == 48
                assert parts[1]["new"] == (76 if m == "image" else 0)
        else:
            assert (
                n == r["before"]
                and 0 <= r["prior"] <= n
                and r["ack"] == (m == "notify")
            )
            assert 0 <= r["release_ms"] <= r["submit_ms"] <= r["next_ms"]
            assert (
                abs(r["total_ms"] - r["initial_ms"] - r["actual_ms"] - r["answer_ms"])
                < 0.003
            )
            if m == "notify":
                assert len(parts) == 2 and r["observed_ms"] <= r["release_ms"] + 0.001
            else:
                step = {"poll16": 16, "poll48": 48}[m]
                assert step <= parts[0]["generated"] <= step + 3
                assert all(
                    p["generated"] == step and p["new"] == 0 for p in parts[1:-1]
                )
        r["after_input_ms"] = round(r["next_ms"] - r.get("submit_ms", 0), 4)
        r["after_first_ms"] = round(r["answer_ms"] - r["next_ms"], 4)
        if which == "event":
            r["post_notice_tokens"] = n - r["prior"]
            r["jitter_ms"] = round(r["actual_ms"] - r["delay"], 4)
    for (i, j, m, c), a in seen.items():
        if m == "fresh":
            continue
        b = seen[i, j, m, not c]
        assert a["parts"][0]["new"] == b["parts"][0]["new"]
        if which == "stream":
            assert a["same_prefix"] == b["same_prefix"]
        if a["signal"]:
            assert all(
                a["parts"][-1]["new"] == seen[i, j, v, c]["parts"][-1]["new"]
                for v in MODES[which]
                if seen[i, j, v, c]["signal"]
            )
    return seen


def matched(x, y, stat="median"):
    keys = sorted(set(x) & set(y))
    vals = np.array([x[k] - y[k] for k in keys], float)
    if not len(vals):
        return None
    group = np.array([k[0] for k in keys])
    z = np.unique(group)
    # One bootstrap unit = both starting orders of one order pair.
    rng = np.random.default_rng(941120)
    f = np.median if stat == "median" else np.mean
    if len(z) * 2 == len(keys):
        assert np.array_equal(group, np.repeat(z, 2))
        pick = rng.integers(0, len(z), (B, len(z)))
        bs = f(vals.reshape(-1, 2)[pick].reshape(B, -1), axis=1)
    else:
        bs = []
        bucket = [vals[group == g] for g in z]
        for sample in rng.integers(0, len(z), (B, len(z))):
            bs.append(f(np.concatenate([bucket[g] for g in sample])))
    return {
        "n": len(keys),
        "groups": len(z),
        "estimate": round(float(f(vals)), 5),
        "interval": np.quantile(bs, [0.025, 0.975]).round(5).tolist(),
        "positive": int(sum(vals > 0)),
        "negative": int(sum(vals < 0)),
    }


def score(rows, which, full=True):
    table = verify(rows, which, full)
    modes = MODES[which]
    bases = sorted({key[:2] for key in table})
    report = {
        "cases": len(bases),
        "sessions": len(rows),
        "turns": sum(len(r["parts"]) for r in rows),
        "signals": sum(r["signal"] for r in rows),
        "extensions": sum(len(r["parts"]) - 1 for r in rows),
        "reused": distribution(p["cached"] for r in rows for p in r["parts"][1:]),
    }
    if which == "stream":
        fresh = [r for r in rows if r["mode"] == "fresh"]
        report["fresh"] = {
            "correct": sum(r["correct"] for r in fresh),
            "ms": distribution(r["total_ms"] for r in fresh),
            "within4": sum(r["correct"] and r["total_ms"] <= 4000 for r in fresh),
        }
        report["equal_initial_all_six"] = sum(
            table[i, j, "continue", False]["same_initial"] for i, j in bases
        )
        report["same_no_image"] = sum(
            r["same_no_image"] for r in rows if r["mode"] == "continue"
        )
    numeric = [
        "total_ms",
        "next_ms",
        "answer_ms",
        "after_first_ms",
        "total",
        "initial_ms",
    ]
    numeric += (
        ["before_ms", "from_token_ms", "interval_first_ms", "after_400"]
        if which == "stream"
        else [
            "actual_ms",
            "jitter_ms",
            "prior",
            "submit_ms",
            "observed_ms",
            "release_ms",
            "after_input_ms",
            "post_notice_tokens",
        ]
    )
    outcomes = {}
    for m in modes:
        x = [r for r in rows if r["mode"] == m]
        good = [r for r in x if r["signal"]]
        st = {
            "n": len(x),
            "received": len(good),
            "hit_limit": sum(r["total"] == 768 for r in x),
            "valid": sum(r["valid"] for r in x),
        }
        st["resumed"] = {k: distribution(r[k] for r in good if k in r) for k in numeric}
        st["next_in_200"] = sum(r["next_ms"] <= 200 for r in good)
        for c, k in [(True, "change"), (False, "keep")]:
            y = [r for r in x if r["change"] == c]
            st[k] = {
                "good": sum(r["correct"] for r in y),
                "n": len(y),
                "old": sum(r["old"] for r in y),
                "invalid": sum(not r["valid"] for r in y),
                "within4": sum(r["correct"] and r["total_ms"] <= 4000 for r in y),
                "next": distribution(r["next_ms"] for r in y if r["signal"]),
                "answer": distribution(r["answer_ms"] for r in y if r["signal"]),
            }
        pairs = {b: [table[(*b, m, c)] for c in [False, True]] for b in bases}
        vals = {
            k: {
                b: sum(r[k] for r in pair) / 2
                for b, pair in pairs.items()
                if all(k in r and r["signal"] for r in pair)
            }
            for k in numeric
        }
        if which == "stream":
            retained = [
                pair
                for pair in pairs.values()
                if pair[0]["same_prefix"] and all(r["signal"] for r in pair)
            ]
            st["prefix_match"] = len(retained)
            st["match_both"] = sum(all(r["correct"] for r in pair) for pair in retained)
        for v in ["both", "both4", "switch", "keep"]:
            vals[v] = {}
            for b, pair in pairs.items():
                passed = (
                    all(
                        r["correct"] and (v != "both4" or r["total_ms"] <= 4000)
                        for r in pair
                    )
                    if v in ("both", "both4")
                    else pair[int(v == "switch")]["correct"]
                )
                vals[v][b] = int(passed)
            st[v + "_n"] = sum(vals[v].values())
        outcomes[m] = vals
        report[m] = st
    contrasts = (
        [("image", "empty"), ("empty", "continue"), ("image", "continue")]
        if which == "stream"
        else [("notify", "poll16"), ("notify", "poll48")]
    )
    for a, b in contrasts:
        report[a + "-" + b] = {
            k: matched(
                outcomes[a][k],
                outcomes[b][k],
                "mean" if k in ("both", "both4", "switch", "keep") else "median",
            )
            for k in outcomes[a]
        }
    return report


def compile_report(raw, which, preview=False):
    items = [json.loads(line) for line in raw.splitlines()]
    return score(items, which, full=not preview)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=ORDER)
    p.add_argument("--raw", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    raw = (
        args.raw.read_bytes()
        if args.raw
        else gzip.decompress(
            (HERE / "results" / (args.which + ".jsonl.gz")).read_bytes()
        )
    )
    report = compile_report(raw, args.which, args.preview)
    if args.export:
        assert not args.preview
        args.export.write_bytes(gzip.compress(raw, mtime=0))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
