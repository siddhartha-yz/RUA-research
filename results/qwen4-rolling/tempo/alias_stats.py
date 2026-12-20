"""Score full runs and the same-generation location projection interventions separately."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from alias_tasks import generate
from amend_stats import choice, interval, key, metrics, seconds
from report import get, q


def groups(rows):
    yield "all", rows
    for k in ("short", "long"):
        g = [v for v in rows if v["family"] == k]
        yield k, g
        yield k + "_rack", [x for x in g if x["goal"] == 3]
        yield k + "_bowl", [x for x in g if x["goal"] < 3]
    yield "switch", [x for x in rows if x["change"]]
    yield "keep", [x for x in rows if not x["change"]]


def physical(rows, fn):
    d = defaultdict(list)
    for r in rows:
        d[r["layout"]].append(fn(r))
    assert len(d) == 36 and len({len(v) for v in d.values()}) == 1
    return np.array([np.mean(d[k]) for k in sorted(d)])


def paired(current, other, alias=False):
    if not alias:
        assert list(map(key, current)) == list(map(key, other))
    for x, y in zip(current, other, strict=True):
        assert (x["pair"], x["goal"], x["reset"]) == (y["pair"], y["goal"], y["reset"])
    s = {}
    for name, k in [
        ("success", lambda x: x["ok"]),
        ("held", lambda x: x["ok"] and x["held"] == 50),
        ("time", seconds),
        ("choice", choice),
    ]:
        if name == "choice" and (
            "choice" not in {key for r in current for key in r}
            or not any("choice" in t for t in other)
        ):
            continue
        s[name] = interval(physical(current, k) - physical(other, k))
    both = [
        x["elapsed"] / y["elapsed"]
        for x, y in zip(current, other, strict=True)
        if x["ok"] and y["ok"]
    ]
    return dict(
        **s,
        overlap=len(both),
        ratio=q(both),
        win=sum(x["ok"] and not y["ok"] for x, y in zip(current, other, strict=True)),
        loss=sum(y["ok"] and not x["ok"] for x, y in zip(current, other, strict=True)),
    )


def effects(sets, x, y):
    a, b = (dict(groups(sets[v])) for v in (x, y))
    results = {k: paired(rows, b[k]) for k, rows in a.items()}
    for sub in ("", "_rack", "_bowl"):
        left = "short" + sub
        right = "long" + sub
        for k, fn in [("choice", choice), ("success", lambda z: z["ok"])]:
            if k == "choice" and not any("choice" in z for z in b[left]):
                continue
            results["interaction_" + k + sub] = interval(
                (physical(a[left], fn) - physical(b[left], fn))
                - (physical(a[right], fn) - physical(b[right], fn))
            )
    return results


def rescore(rows, name):
    out = []
    for r in rows:
        v = {**r, "elapsed": r["steps"] * 50}
        val = r.get("changed_choice") if name == "mean" else r["readout"]
        if val is not None:
            v["choice"] = val
        out.append(v)
    return out


def recount(blob):
    live = blob["runs"]
    plans = generate()
    ref = {key(x): x for x in live.get("direct", [])}
    physical_starts = {}
    out = {}
    for name, vals in live.items():
        for p, r in zip(plans, vals, strict=True):
            assert key(p) == key(r) and r["goal"] == p["goal"] and p["was"] == r["was"]
            identity = r["init"], r["reset"], r["image"]
            assert physical_starts.setdefault(r["layout"], identity) == identity
        g = dict(groups(vals))
        out[name] = {k: metrics(rows, ref) for k, rows in g.items()}
        out[name]["short_minus_long"] = paired(g["short"], g["long"], True)
        out[name]["both_forms"] = sum(
            x["ok"] and y["ok"] for x, y in zip(g["short"], g["long"], strict=True)
        )
        out[name]["four_correct"] = int(
            (physical(vals, lambda x: x["ok"]) == 1.0).sum()
        )
    assert len(set(physical_starts.values())) == 36
    if "temporal" in live:
        out["temporal_minus"] = {
            k: effects(live, "temporal", k) for k in live if k != "temporal"
        }
    if blob["replays"]:
        sim = {k: rescore(v, k) for k, v in blob["replays"].items()}
        for r, t in zip(sim["identical"], live["current"], strict=True):
            assert (
                key(r) == key(t)
                and r["actions"] == t["actions"]
                and r["steps"] == t["steps"]
            )
        out["paired_replay"] = effects(sim, "mean", "identical")
        for name, v in sim.items():
            out["sim_" + name] = {
                label: {
                    "n": len(rows),
                    "passed": sum(x["ok"] for x in rows),
                    "choices": sum(map(choice, rows)),
                    "held": sum(x["ok"] and x["held"] == 50 for x in rows),
                    "replacement_images": sum(len(x["view_changes"]) for x in rows),
                    "paid_s": round(float(np.mean(list(map(seconds, rows)))), 4),
                }
                for label, rows in groups(v)
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    args = p.parse_args()
    print(
        json.dumps(recount(get(args.file)), sort_keys=True, indent=1, allow_nan=False)
    )
