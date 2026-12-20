"""Recount the exploratory memory intervention and the offline mechanical controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from bag_stats import contrast
from bag_tasks import OMIT
from progress_records import ATTENTION, PHYSICAL
from report import get, q


def hit(v):
    return v["stable"] and v["order"]


def key(v):
    return v["id"], v["pair"]


def stats(g, ref):
    paired = [ref[key(x)] for x in g]
    assert all(
        x["code"] == y["code"] and x["state"] == y["state"] and x["reset"] == y["reset"]
        for x, y in zip(g, paired, strict=True)
    )
    success = [x for x in g if hit(x)]
    passed = {key(x) for x in success}
    outcome = {
        "n": len(g),
        "correct": len(success),
        "held": sum(x["still"] == 50 for x in success),
        "extra": sum(x["extra"] for x in g),
        "both": sum(b == 0 and (j, 1) in passed for j, b in passed),
        "changes": sum(x["changed"] is not None for x in g),
        "rescue": sum(hit(x) and not hit(y) for x, y in zip(g, paired, strict=True)),
        "cost": sum(hit(y) and not hit(x) for x, y in zip(g, paired, strict=True)),
        "charged_s": round(
            sum(x["ticks"] if hit(x) else 520 for x in g) / 20 / len(g), 4
        ),
        "successful_s": q(x["ticks"] / 20 for x in success),
        "by_pair": {k: sum(x["code"] == k and hit(x) for x in g) for k in sorted(OMIT)},
    }
    if "weight" in g[0] or "affected" in g[0]:
        eligible = [x for x in g if x["eligible"] == "ready"]

        def pack(v):
            return dict(**v, ms=50 * v["ticks"], ok=v["stable"])

        outcome.update(
            eligible=len(eligible),
            weight_below=sum(x["weight"] < 0.05 for x in eligible),
            prior=sum(x["prior"] for x in eligible),
            raw_below=sum(x["raw"] < 0.05 for x in eligible),
            overridden=sum(x["affected"] > 0 for x in g),
            mismatched_frames=sum(x["mismatch"] for x in g),
            skip=sum(
                x["onset"] is not None and x["onset"] < x["rest"][int(x["code"][0])]
                for x in g
            ),
            paired=contrast([pack(x) for x in g], [pack(y) for y in paired], True),
        )
        for k, valid in (("success", True), ("failure", False)):
            subset = [x for x in eligible if hit(x) == valid]
            before = [x for x in subset if x["weight"] < 0.05]
            outcome[k + "_at_open"] = {
                "n": len(subset),
                "low": len(before),
                "xy_mm": [q(x["opening_mm"][j] for x in subset) for j in range(2)],
                "low_xy_mm": [q(x["opening_mm"][j] for x in before) for j in range(2)],
            }
    else:
        misses = [x for x in g if not hit(x) and x["eligible"] == "ready"]
        outcome.update(
            eligible=dict(Counter(x["eligible"] for x in g)),
            missed_after_lift=len(misses),
            failed_z=sum(x["clearance_final"][2] < 0 for x in misses),
            failed_z_only=sum(
                x["clearance_final"][2] < 0 and min(x["clearance_final"][:2]) > 0
                for x in misses
            ),
            pair_contact=sum(x["contact_end"][0] for x in misses),
            touched=sum(x["touched_partner"] > 0 for x in g),
            median_dx=q(x["hand_delta"][0] for x in g if x["hand_delta"]),
            median_dy=q(x["hand_delta"][1] for x in g if x["hand_delta"]),
        )
    return outcome


def analyze(data):
    assert set(data) == {*ATTENTION, *PHYSICAL}
    ref = {key(x): x for x in data["watch"]}
    assert len(ref) == 96
    allowed = {key(x) for x in data["id"] if x["eligible"] == "ready"}
    assert len(allowed) == 89
    results = {}
    for k, group in data.items():
        assert {key(x) for x in group} == (
            set(ref) if k in (*ATTENTION, "id") else allowed
        )
        assert len(group) == len(set(map(key, group)))
        results[k] = stats(group, ref)
    rescued = {
        key(x) for k in PHYSICAL[1:] for x in data[k] if hit(x) and not hit(ref[key(x)])
    }
    results["any_edit"] = {
        "rescued_failures": len(rescued),
        "by_pair": dict(Counter(ref[k]["code"] for k in rescued)),
    }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(get(a.file)), sort_keys=True, indent=1, allow_nan=False))
