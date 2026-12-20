"""Check exact initial-state overlap and spatial proximity without using policy outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
from pro_live import PRO, cases
from pro_world import OBJECT_ID, Pro, records
from scene import frozen


def distances(data, path):
    first = data["index"] == 0
    item = data["goal"][first] >= 3
    sig = {r.tobytes().hex() for r in data["signature"]}
    start = data["carried"][first, :2]
    plate = data["plate"][first, :2]
    book = records()
    result = []
    for group in PRO:
        for k, _, count in cases(group):
            table = Pro(book[k], render=False)
            try:
                obj = OBJECT_ID[table.origin]
                p = (10, 24)[obj]
                mask = item == obj
                for i, x in enumerate(table.original[:count]):
                    table.reset(x)
                    z = table.snapshot()
                    a = np.linalg.norm(start[mask] - z[p : p + 2], axis=1)
                    b = np.linalg.norm(plate[mask] - z[31:33], axis=1)
                    result.append(
                        {
                            "family": k,
                            "case": i,
                            "init": frozen(x)[:16],
                            "matched": frozen(x) in sig,
                            "near_pick_mm": round(1000 * float(a.min()), 3),
                            "near_both_mm": round(
                                1000 * float(np.maximum(a, b).min()), 3
                            ),
                        }
                    )
            finally:
                table.close()
    assert len(result) == len({r["init"] for r in result}) == 150
    path.write_text(
        json.dumps(
            {"unique_training": len(sig), "records": result}, indent=1, sort_keys=True
        )
        + "\n"
    )
    print(len(sig), len(result), sum(r["matched"] for r in result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with np.load(a.data) as z:
        keys = ("index", "carried", "plate", "signature", "goal")
        distances({k: z[k] for k in keys}, a.out)
