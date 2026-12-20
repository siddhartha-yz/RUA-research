"""Recount deidentified trial records. Intervals resample physical starts within each family, never individual arms."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def get(p):
    buf = p.read_bytes()
    return json.loads(gzip.decompress(buf) if p.suffix == ".gz" else buf)


def q(x, prob=0.5):
    v = [a for a in x if a is not None]
    return round(float(np.quantile(v, prob)), 4) if v else None


def key(r):
    return r["family"], r["case"], r["pair"]


def metrics(rows, ref):
    rows = sorted(rows, key=key)
    ok = [x for x in rows if x["ok"]]
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    for a, b in pairs:
        assert key(a)[:2] == key(b)[:2] and a["pair"] == 0 and b["pair"] == 1
        assert a["goal"] != b["goal"]
        for k in ("init", "reset", "initial_view"):
            assert a[k] == b[k]
    both = []
    for a in rows:
        if key(a) not in ref:
            continue
        b = ref[key(a)]
        for k in ("init", "reset", "initial_view", "goal", "deadline"):
            assert a[k] == b[k]
        if a["ok"] and b["ok"]:
            both.append((a, b))
    out = {
        "n": len(rows),
        "passed": len(ok),
        "pairs": len(pairs),
        "two": sum(a["ok"] and b["ok"] for a, b in pairs),
        "by_deadline": [
            sum(r["elapsed_ms"] <= t for r in ok) for t in (6000, 8000, 10000, 12000)
        ],
        "seconds": q(r["elapsed_ms"] / 1000 for r in ok),
        "charged": round(
            float(
                np.mean([r["elapsed_ms"] if r["ok"] else r["deadline"] for r in rows])
            )
            / 1000,
            4,
        ),
        "matched": len(both),
        "ratio": q(a["elapsed_ms"] / b["elapsed_ms"] for a, b in both),
        "first_move_ms": q(r["motion_ms"] for r in rows),
        "p95_move_ms": q((r["motion_ms"] for r in rows), 0.95),
        "first_on": sum(r["first"] > 0 for r in rows),
        "distractor": sum(bool(r["wrong"]) for r in rows),
        "lift": sum(r["lift_tick"] > 0 for r in rows),
        "after": sum(r.get("after") == 1 for r in ok),
        "moved_over_1cm": sum(r.get("drift", 0) > 10 for r in ok),
        "missed_steps": sum(r["late"] for r in rows),
        "total_steps": sum(r["steps"] for r in rows),
        "worst_delay_ms": max(r["max_late_ms"] for r in rows),
        "gaps": sum(r["gaps"] for r in rows),
        "sim_to_wall": round(
            50 * sum(r["steps"] for r in rows) / sum(r["elapsed_ms"] for r in rows), 6
        ),
        "call_ms": [
            q((v for r in rows for v in r["model_ms"]), p) for p in (0.5, 0.95)
        ],
        "calls": sum(x["samples"] for x in rows),
    }
    if "thinking" in rows[0]:
        out.update(
            choice=sum(x.get("choice") == x["goal"] for x in rows),
            two_choices=sum(
                a.get("choice") == a["goal"] and b.get("choice") == b["goal"]
                for a, b in pairs
            ),
            answered=sum("choice" in x for x in rows),
            unconstrained_exact=sum(x["formatted"] == x["goal"] for x in rows),
            unconstrained_valid=sum(x["formatted"] >= 0 for x in rows),
            disagree=sum(x.get("align") is False for x in rows),
            first_activations=sum("pick" in x for x in rows),
            correct_pick=sum(x.get("pick", -1) == int(x["goal"] >= 3) for x in rows),
            knew_but_failed=sum(
                x.get("choice") == x["goal"] and not x["ok"] for x in rows
            ),
            started_before_decision=sum(
                (x["motion_ms"] or 1e12) < x.get("answer_ms", -1) for x in rows
            ),
            before_answer_ms=q(
                x["answer_ms"] - x["motion_ms"]
                for x in rows
                if "choice" in x and x["motion_ms"] is not None
            ),
            think_tokens=q(x["thinking"] for x in rows),
            emit_ms=q(x.get("answer_ms") for x in rows),
            p95_emit_ms=q((x.get("answer_ms") for x in rows), 0.95),
        )
        if "base" in rows[0]:
            out["decided_live"] = sum(x.get("choice_live", False) for x in rows)
            out["correct_live"] = sum(
                x.get("choice_live", False) and x.get("choice") == x["goal"]
                for x in rows
            )
    return out


def grouped(rows):
    by = defaultdict(list)
    for x in rows:
        by[x["kind"]].append(x)
    return by


def motion(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["at"], int(r["goal"] >= 3))].append(r)
    out = {}
    for (i, k), vals in sorted(by.items()):
        groups = defaultdict(list)
        for x in vals:
            groups[x["case"]].append(x)
        for g in groups.values():
            assert len({x["prefix"] for x in g}) == 1
            assert sorted(x["goal"] for x in g) == ([0, 1, 2] if k == 0 else [3, 4])
        out[f"{'bottle' if k else 'bowl'}_{i}"] = {
            "n": len(vals),
            "passed": sum(x["ok"] for x in vals),
            "starts": len(groups),
            "all": sum(all(y["ok"] for y in g) for g in groups.values()),
            "wrong": sum(bool(x["wrong"]) for x in vals),
            "held": sum(x.get("after") == 1 for x in vals),
            "moved_over_1cm": sum((x.get("drift") or 0) > 10 for x in vals),
            "lift": sum(x["lift_tick"] > 0 for x in vals),
            "ticks": q(x["steps"] for x in vals if x["ok"]),
        }
    return out


def resample(rows, base, draws=10000):
    a = {key(x): x for x in rows}
    b = {key(x): x for x in base}
    assert a.keys() == b.keys()
    rng = np.random.default_rng(65539)
    blocks = []

    def t(x):
        return (x["elapsed_ms"] if x["ok"] else x["deadline"]) * 0.001

    def one(x, y):
        return [
            float(x["ok"]) - y["ok"],
            t(x) - t(y),
            t(x) / t(y) if x["ok"] and y["ok"] else np.nan,
        ]

    for fam in sorted({m for m, _, _ in a}):
        ids = sorted({j for m, j, _ in a if m == fam})
        rows = []
        for i in ids:
            arms = [(fam, i, j) for j in range(2)]
            data = [one(a[k], b[k]) for k in arms]
            pair = int(all(a[k]["ok"] for k in arms)) - int(
                all(b[k]["ok"] for k in arms)
            )
            rows.append([r + [pair] for r in data])
        draws_for_family = rng.integers(0, len(ids), size=(draws, len(ids)))
        blocks.append(np.array(rows)[draws_for_family])
    s = np.concatenate(blocks, axis=1).reshape(draws, -1, 4)
    ci = {}
    for j, label in enumerate(["success_pp", "charged_seconds", "ratio", "pair_pp"]):
        if j == 2:
            valid = s[:, np.s_[:], 2]
            valid = valid[np.isfinite(valid).any(axis=1)]
            if not len(valid):
                ci[label] = None
                continue
            c = np.nanmedian(valid, axis=1)
        else:
            c = s[:, :, j].mean(axis=1) * (100 if j in (0, 3) else 1)
        ci[label] = np.quantile(c, [0.025, 0.975]).round(4).tolist()
    return ci


def summarize(d, baseline, comparisons):
    table = {}
    low = {}
    for exp, rs in d["runs"].items():
        if "at" in rs[0]:
            low[exp] = motion(rs)
        else:
            for k, v in grouped(rs).items():
                table[exp + "/" + k] = v
    ref = {key(x): x for x in table.get(baseline, [])}
    result = {"timed": {}, "oracle": low, "confidence": {}}
    for k, v in table.items():
        g = grouped(v)
        assert len(g) == 1
        result["timed"][k] = metrics(v, ref)
        for fam in sorted({x["family"] for x in v}):
            result["timed"][k + "/" + fam] = metrics(
                [x for x in v if x["family"] == fam], ref
            )
    for pair in comparisons:
        a, b = pair.split(",")
        result["confidence"][pair] = resample(table[a], table[b])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--baseline", default="picompose/direct-skip")
    p.add_argument("--versus", action="append", default=[])
    a = p.parse_args()
    print(
        json.dumps(
            summarize(get(a.data), a.baseline, a.versus),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
