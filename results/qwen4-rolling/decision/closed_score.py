"""Compact only numeric diagnostics. Raw trajectories, images and prompts stay private."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np


def quant(x):
    return np.percentile(x, [50, 95, 100]).tolist() if len(x) else None


def record(f, audit):
    d = json.loads(f.read_text())
    with np.load(f.with_suffix(".npz")) as z:
        times = z["times"] * 1000
        receipt = times[:, 1]
        stamps = z["cost"]
        jitter = np.diff(receipt)
        frames = np.flatnonzero(stamps[:, 1] > 0.1)
        dt = z["cmd"].shape[0]
    assert dt == d["task_steps"]
    joint = d["success"]
    status = None
    if audit is not None:
        status = json.loads((audit / f.name).read_text())
        assert joint == status["success"]
    events = [
        dict(
            at=r["at"],
            used=r.get("used"),
            code=r.get("code"),
            text_free=r.get("unconstrained"),
            ms=r.get("elapsed_ms"),
            api_ms=r.get("api_ms"),
            when_sent=float(receipt[r["used"]]) if "used" in r else None,
            forced=r.get("forced"),
        )
        for r in d["requests"]
    ]
    for target, source in zip(events, d["requests"], strict=True):
        if "plan" in source:
            for key in (
                "plan",
                "required",
                "observed",
                "finished",
                "effort",
                "reason_tokens",
                "total",
                "prompt",
            ):
                target[key] = source.get(key)
    return dict(
        i=d["id"],
        label=d["label"],
        seed=d["seed"],
        teacher=d["oracle"],
        clock=d["clock"],
        goal=d["goal"],
        actions=[
            dict(
                code=x["code"],
                jaw=x.get("jaw_tick"),
                t=x["t"],
                detected=x.get("location", {}).get("s"),
                camera_at=x.get("location", {}).get("t"),
            )
            for x in d["actions"]
        ],
        events=events,
        steps=dt,
        wall=d["wall"],
        late=d["ticks_late"],
        jitter=quant(jitter),
        rhythm=receipt.round(5).tolist(),
        vision=quant(stamps[frames, 1]),
        motor=quant(stamps[:, 2]),
        first=d["first"],
        second=d["second"],
        in_basket=d["in_basket"],
        gap_mm=d["gap_mm"],
        rise_mm=d["rise_mm"],
        audit=status,
        reason=d["reason"],
        first_drift=d["first_drift_mm"],
        second_drift=d["second_drift_mm"],
    )


def score(xs):
    rows = []
    for r in xs:
        keep = r["label"] == "keep"
        outcome = bool(
            r["first"] == "in" if keep else r["first"] == "out" and r["second"] == "in"
        )
        joint = bool(outcome and (keep or r["gap_mm"] <= 50))
        if r["audit"] is not None:
            assert joint == r["audit"]["success"]
        codes = [
            s["forced"] if s.get("forced") is not None else s["code"]
            for s in r["events"]
            if s["used"] is not None
        ]
        decisions = codes == ([11] if keep else [10, r["goal"], 11])
        events = [s["ms"] for s in r["events"] if s["ms"] is not None]
        picked = next((c for c in codes if c is not None and 0 <= c < 10), None)
        rows.append(
            dict(
                **r,
                broad=outcome,
                success=joint,
                all_decisions=decisions,
                waits=events,
                picked=picked,
            )
        )
    return rows


def summarize(rows):
    ans = {}
    groups = {r["label"]: [] for r in rows}
    for r in rows:
        x = r["label"]
        groups[x].append(r)
        if x.rstrip("0123456789") != x:
            groups.setdefault(x.rstrip("0123456789"), []).append(r)
    for label, data in sorted(groups.items()):
        if not data:
            continue
        fresh = [s for r in data for s in r["events"] if s["ms"] is not None]
        count = sum(r["steps"] for r in data)
        passed = [r for r in data if r["success"]]
        z = dict(
            n=len(data),
            steps=count,
            success=len(passed),
            unique=len({r["i"] for r in data}),
            broad=sum(r["broad"] for r in data),
            picked=sum(r["picked"] == r["goal"] for r in data),
            all_decisions=sum(r["all_decisions"] for r in data),
            by_seed={
                seed: sum(r["success"] for r in data if r["seed"] == seed)
                for seed in sorted(set(r["seed"] for r in data))
            },
            first_ms=quant([r["waits"][0] for r in data if r["waits"]]),
            first_use_ms=quant(
                [
                    r["events"][0]["when_sent"]
                    for r in data
                    if r["events"][0]["when_sent"] is not None
                ]
            ),
            wall=quant([r["wall"] for r in data]),
            gaps_passing=quant([r["gap_mm"] for r in passed]),
            calls=len(fresh),
            native=sum(s["code"] == s["text_free"] for s in fresh),
            latency=quant([s["ms"] for s in fresh]),
            reasons=dict(Counter(r["reason"] for r in data)),
        )
        if all(d["clock"] for d in data):
            z["late"] = sum(int(r["late"]) for r in data)
            z["inter_command_ms"] = quant(
                np.concatenate([np.diff(r["rhythm"]) for r in data])
            )
            z["stable_s"] = quant(
                [r["audit"]["stable_s"] for r in passed if r["audit"]]
            )
            z["use_tick"] = dict(Counter(r["events"][0]["used"] for r in data))
        ans[label] = z
    return ans


def load(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def pack(folder, audit, out):
    rows = [record(f, audit) for f in sorted(folder.glob("*.json"))]
    assert rows
    with gzip.open(out.with_suffix(".json.gz"), "wt") as f:
        json.dump(rows, f, allow_nan=False, separators=(",", ":"))
    result = summarize(score(load(out.with_suffix(".json.gz"))))
    out.with_suffix(".json").write_text(json.dumps(result, allow_nan=False, indent=2))
    for k, x in result.items():
        if k[-1].isdigit():
            continue
        print(
            k,
            x["success"],
            x["n"],
            "complete code",
            x["all_decisions"],
            "seed",
            x["by_seed"],
            "first",
            x["first_ms"],
            "use",
            x["first_use_ms"],
            "late",
            x.get("late"),
            "stable",
            x.get("stable_s"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", type=Path)
    a = p.parse_args()
    pack(a.folder, a.audit, a.out)
