"""Development-only reports, from training edges and a supplied correct instruction."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def read(folder, audit):
    rows = []
    for path in sorted(folder.glob("*/*/*/*.json")):
        r = json.loads(path.read_bytes())
        a = json.loads((audit / path).read_bytes())
        assert a["verified"] and all(a[k] == r[k] for k in ("steps", "success"))
        r["still"] = a["still"]
        r["init"] = r["init"][:16]
        suite, case, goal, mode = path.with_suffix("").relative_to(folder).parts
        assert (r["suite"], r["case"], r["goal"], r["variant"]) == (
            suite,
            int(case),
            int(goal),
            mode,
        )
        with np.load(path.with_suffix(".npz")) as z:
            trace, checks, actions = z["trace"], z["checks"], z["actions"]
            assert len(checks) == len(actions) == r["steps"] and len(trace) > 0
            k = 2 + int(r["goal"] >= 3)
            assert (r["lifted"] > 0) == bool(checks[:, k].any())
            assert (trace[:, 4] > 0).any() == (r["handoff"] >= 0)
            close = np.flatnonzero(actions[:, 6] > 0)
            r["closed"] = int(close[0]) if len(close) else None
            r["finger_height"] = float(trace[:, 5].min())
            r["highest"] = round(float(trace[:, 3].max()), 3)
        rows.append(r)
    assert rows
    return rows


def med(x):
    return None if not x else round(float(np.median(x)), 3)


def table(rows):
    error = [
        float(np.linalg.norm(r["error"][int(r["goal"] >= 3)]))
        for r in rows
        if r["error"] is not None
    ]
    return {
        "n": len(rows),
        "close": sum(r["closed"] is not None for r in rows),
        "lift": sum(r["lifted"] > 0 for r in rows),
        "carry": sum(r["handoff"] >= 0 for r in rows),
        "early_transfer": sum(
            r["handoff"] >= 0 and (r["lifted"] < 0 or r["handoff"] < r["lifted"] - 6)
            for r in rows
        ),
        "success": sum(r["success"] for r in rows),
        "held": sum(r["still"] == 50 for r in rows),
        "success_steps": med([r["steps"] for r in rows if r["success"]]),
        "pickup_error_mm": med(error),
        "pickup_error_p90_mm": round(float(np.percentile(error, 90)), 3)
        if error
        else None,
        "by_goal": [
            sum(r["success"] for r in rows if r["goal"] == g) for g in range(5)
        ],
    }


def report(rows):
    keys = {tuple(r[k] for k in ("suite", "case", "goal", "variant")) for r in rows}
    assert len(rows) == len(keys)
    suites, cases, goals, modes = [sorted(s) for s in map(set, zip(*keys, strict=True))]
    assert len(suites) * len(cases) * len(goals) * len(modes) == len(keys)
    assert all(
        len({r["init"] for r in rows if r["case"] == c and r["suite"] == s}) == 1
        for c in cases
        for s in suites
    )
    report = {"rows": len(rows), "cases": cases, "goals": goals}
    for s in suites:
        report[s] = {
            m: table([r for r in rows if r["suite"] == s and r["variant"] == m])
            for m in modes
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--audit", type=Path, default=Path("audit"))
    a = p.parse_args()
    if a.folder:
        rows = read(a.folder, a.audit)
        report(rows)
        a.file.write_bytes(
            gzip.compress(
                json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(),
                mtime=0,
            )
        )
    data = json.loads(gzip.decompress(a.file.read_bytes()))
    print(json.dumps(report(data), indent=2, allow_nan=False))
