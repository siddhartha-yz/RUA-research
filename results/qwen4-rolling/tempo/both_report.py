"""How much movement can the two pickup hypotheses share? Physical time only."""

import argparse
import json
from pathlib import Path

import numpy as np
from report import get, q
from scene import NEUTRAL, frozen

from extract import read, save


def collect(folder, root):
    out = []
    for f in sorted((root / folder).rglob("*.json")):
        r = read(f)
        a = read(root / "audit" / f.relative_to(root))
        assert a["verified"] and all(a[j] == r[j] for j in ("steps", "success", "goal"))
        y = r["goal"]
        at = r["arrive"]
        n = r["steps"]
        with np.load(f.with_suffix(".npz")) as z:
            s, u, checks = z["states"], z["actions"], z["checks"]
            assert (
                frozen(s[: at + 1])[:16] == r["prefix"] and frozen(s[0]) == r["start"]
            )
            assert r["success"] == bool(checks[:, 9 + y].any())
            assert n == len(u) and n > at and (u[: at + 1, 6] < 0).all()
            assert not checks[:at, 2:4].any() or r["lift"][0] or r["lift"][1]
            np.testing.assert_array_equal(u[at], NEUTRAL)
            assert checks[:, 2:4].any(0).tolist() == r["lift"]
            if r["stopped"]:
                end = r["stopped"][0]
                assert 6 <= end < at and (u[end:at, :6] == 0).all()
            assert not np.any(u[:6, :6])
            if r["kind"] == "idle":
                assert not np.any(u[:at, :6])
            before = [b for b in r["calls"] if b[0] < at]
            assert all(b[1] == 1 for b in before)
            assert all(b[1] == 2 for b in r["calls"] if b[0] >= at)
            first = next((k for k, b in enumerate(checks) if b[2 + int(y >= 3)]), None)
            assert n <= 240
            out.append(
                {
                    "layout": r["layout"],
                    "goal": y,
                    "kind": r["kind"],
                    "arrive": at,
                    "n": n,
                    "ok": r["success"],
                    "held": a["still"],
                    "initial": r["init"][:16],
                    "reset": r["start"][:16],
                    "hands": frozen(u[: at + 1])[:16],
                    "states": r["prefix"],
                    "lift": first,
                    "wrong": r["lift"][1 - int(y >= 3)],
                    "paused": r["stopped"],
                    "motion": int(np.any(abs(u[:at, :6]) > 1e-5, 1).sum()),
                    "early_contact": checks[:at, :2].any(0).tolist(),
                    "early_lift": checks[:at, 2:4].any(0).tolist(),
                    "commands": frozen(u)[:16],
                    "requests": len(before),
                    "progress": round(
                        float(
                            np.linalg.norm(z["hand"][at, :3] - z["hand"][0, :3]) * 1000
                        ),
                        3,
                    ),
                }
            )
    return out


def summary(rows):
    completed = [r for r in rows if r["ok"]]
    grouped = {}
    for r in rows:
        grouped.setdefault((r["layout"], r["arrive"]), []).append(r)
    for group in grouped.values():
        assert sorted(r["goal"] for r in group) == list(range(5))
        for key in ("hands", "states", "motion", "progress"):
            assert len({r[key] for r in group}) == 1
    return {
        "n": len(rows),
        "ok": len(completed),
        "held": sum(r["held"] == 50 for r in completed),
        "wrong": sum(r["wrong"] for r in rows),
        "all_five": sum(all(r["ok"] for r in g) for g in grouped.values()),
        "early_contact": sum(any(r["early_contact"]) for r in rows),
        "early_lift": sum(any(r["early_lift"]) for r in rows),
        "paused": sum(bool(r["paused"]) for r in rows),
        "early_moves": q(r["motion"] for r in rows),
        "progress_mm": q(r["progress"] for r in rows),
        "requests": q(r["requests"] for r in rows),
        "success_s": q(0.05 * r["n"] for r in completed),
        "cost_s": round(
            float(np.mean([0.05 * r["n"] if r["ok"] else 12 for r in rows])), 5
        ),
        "after_s": round(
            float(
                np.mean(
                    [0.05 * ((r["n"] if r["ok"] else 240) - r["arrive"]) for r in rows]
                )
            ),
            5,
        ),
        "pick_s": q(0.05 * (r["lift"] + 1) for r in rows if r["lift"] is not None),
    }


def report(rows):
    out = {}
    keys = {}
    for r in rows:
        keys.setdefault(r["layout"], set()).add((r["initial"], r["reset"]))
    assert all(len(s) == 1 for s in keys.values()) and len(
        {next(iter(s)) for s in keys.values()}
    ) == len(keys)
    reference = None
    for name in sorted({r["kind"] for r in rows}):
        part = [r for r in rows if r["kind"] == name]
        check = sorted((r["layout"], r["arrive"], r["goal"]) for r in part)
        if reference is None:
            reference = check
        assert check == reference
        out[name] = {"all": summary(part)}
        for t in sorted({r["arrive"] for r in part}):
            out[name][str(t)] = summary([r for r in part if r["arrive"] == t])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args()
    if a.folder:
        save(a.out, collect(a.folder, a.root))
    print(json.dumps(report(get(a.out)), sort_keys=True, allow_nan=False, indent=1))
