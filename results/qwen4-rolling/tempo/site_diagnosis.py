"""Summarize post-grasp contacts, not force or necessity of an impact."""

import argparse
import json
from pathlib import Path

import numpy as np
from report import get, q


def audit(d, fixed):
    result = {}
    for mode in ("tracked", "world"):
        trials = fixed[mode]
        result[mode] = {}
        for name, records in d.items():
            g = records[mode]
            for j, r in enumerate(g):
                (source,) = [
                    x
                    for x in trials
                    if x["case"] == j and x["family"] == "swap/" + name
                ]
                assert (
                    source["ok"] == r["success"]
                    and r["layout"] == j
                    and r["at"] == source["handoff"]
                )
                assert r["correct"] == source["correct"]
                if r.get("release") is not None:
                    assert r["release"][0] >= r["at"] and r["release"][3][-1] < 0
            assert len(g) == 10
            good = [x for x in g if x["correct"]]
            lifted = [x for x in good if x["at"] is not None]

            def rack(x):
                return x["contacts"].get("wine_rack_1_main", 0) > 0

            def early(x):
                return (
                    rack(x)
                    and x["first_contact"] is not None
                    and "wine_rack_1_main" in x["first_contact"][-1]
                    and (not x["release"] or x["first_contact"][0] < x["release"][0])
                )

            result[mode][name] = {
                "n": len(g),
                "right": len(good),
                "handoff": len(lifted),
                "contact_rack": sum(map(rack, lifted)),
                "first_rack_before_release": sum(map(early, lifted)),
                "opened": sum(r["release"] is not None for r in lifted),
                "complete": sum(r["success"] for r in lifted),
                "closest_planar_mm": q(r["closest"] for r in lifted),
                "height_mm": q(r["max_z"] for r in lifted),
                "center_range_mm": np.ptp([r["target"] for r in lifted], axis=0)
                .round(2)
                .tolist(),
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("fixed", type=Path)
    p.add_argument("--from_folder", type=Path)
    a = p.parse_args()
    if a.from_folder:
        d = {str(k): get(a.from_folder / f"{k}.json") for k in [1, 2, 4, 8, 9]}
        a.data.write_text(
            json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        )
    print(
        json.dumps(
            audit(get(a.data), get(a.fixed)), indent=1, allow_nan=False, sort_keys=True
        )
    )
