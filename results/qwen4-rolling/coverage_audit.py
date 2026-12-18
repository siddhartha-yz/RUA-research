"""Post-hoc label coverage around the black bowl film. No model fitting."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from selection import split


def summary(rows):
    if not rows:
        return {"pairs": 0}
    d = np.array([r["delta_xyz_mm"] for r in rows])
    return {
        "pairs": len(rows),
        "sources": len({(r["task"], r["demo"]) for r in rows}),
        "positive_prior_grip": sum(r["grip"] > 0 for r in rows),
        "up": int((d[:, 2] > 0).sum()),
        "x_over_100": int((d[:, 0] > 100).sum()),
        "down_80_or_more": int((d[:, 2] <= -80).sum()),
        "min_median_max_xyz_mm": np.round(
            np.percentile(d, [0, 50, 100], axis=0), 3
        ).tolist(),
        "tasks": sorted({r["task"] for r in rows}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    records = []
    for file in sorted(a.data.glob("train-*/observations/inputs.json")):
        for r in json.loads(file.read_text()):
            with np.load(file.parent.parent / "targets" / (r["id"] + ".npz")) as z:
                task = str(z["task"])
                demo = int(z["demo"])
                p = z["paths"][1, :, :3]
                records.append(
                    {
                        "task": task,
                        "demo": demo,
                        "split": split(task, demo),
                        "grip": float(z["past"][-1, 6]),
                        "delta_xyz_mm": (p[-1] - p[0]) * 1000,
                        "old": set(re.findall("[a-z]+", r["initial"].lower())),
                        "new": set(re.findall("[a-z]+", r["new"].lower())),
                    }
                )
    assert len(records) == 759
    report = {}
    for g in ["train", "dev", "test", "novel"]:
        rows = [r for r in records if r["split"] == g]
        table = [r for r in rows if "table" in r["new"]]
        report[g] = {
            "all": summary(rows),
            "new_mentions_table": summary(table),
            "new_mentions_drawer": summary([r for r in rows if "drawer" in r["new"]]),
            "old_bowl_new_table": summary([r for r in table if "bowl" in r["old"]]),
            "old_bowl_new_table_drawer": summary(
                [r for r in table if "bowl" in r["old"] and "drawer" in r["new"]]
            ),
        }
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
