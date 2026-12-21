"""When did extra requests occur, and when did the controls actually diverge?"""

import argparse
import json
from pathlib import Path

import numpy as np
from report import get, q
from trust_conditions import NAMES


def study(data):
    def counts(g):
        delays = [
            r["first_change"] - r["t"] for r in g if r.get("first_change") is not None
        ]
        ticks = [j - r["t"] for r in g for j in r["extras"]]
        fires = [
            sum(a < x <= b for x in ticks)
            for a, b in [
                (-201, 0),
                (0, 3),
                (3, 7),
                (7, 15),
                (15, 30),
                (30, 60),
                (60, 200),
            ]
        ]
        assert sum(fires) == len(ticks)
        return {
            "n": len(g),
            "early": sum(r["q80"] for r in g),
            "calls": sum(r["q"] for r in g),
            "skipped": sum(r.get("skipped", 0) for r in g),
            "active_extra": len(ticks),
            "hist": fires,
            "first_trigger": sum(
                any(0 < k - r["t"] <= 3 for k in r["extras"]) for r in g
            ),
            "acted": len(delays),
            "diverged_150": sum(t <= 3 for t in delays),
            "median_ms": q(50 * t for t in delays),
            "pred_ms": round(
                float(np.mean([r["query_ms"] + r["trigger_ms"] for r in g])), 3
            ),
        }

    out = {}
    for mode in NAMES:
        by = [r for r in data if r["mode"] == mode]
        out[mode] = {
            "all": counts(by),
            "target": counts([r for r in by if r["group"] not in ("quiet", "other")]),
            "other": counts([r for r in by if r["group"] == "other"]),
            "quiet": counts([r for r in by if r["group"] == "quiet"]),
        }
    a, b = [out[k]["all"] for k in ("value", "yoke")]
    assert (
        a["early"] == b["early"]
        and a["active_extra"] == b["active_extra"] + b["skipped"]
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    print(
        json.dumps(
            study(get(p.parse_args().file)), sort_keys=True, indent=1, allow_nan=False
        )
    )
