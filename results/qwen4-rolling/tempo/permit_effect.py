"""Recheck every common motion prefix and report paired simulated results."""

import argparse
import json
from pathlib import Path

import numpy as np
from contest_stats import item
from pulse_stats import compare
from report import get, q
from scene import frozen

from extract import read, save

MODES = ("identical", "free", "firm", "no_place", "no_final", "wait", "invert")


def collect(root, live, source, folder):
    keys = (
        ("identical", "no_place", "no_final", "wait")
        if live[0]["mode"] == "locked"
        else MODES
    )
    out = {k: [] for k in keys}
    for r in live:
        idx = f"{r['case']:03d}/{r['pair']}"
        file = root / source / r["mode"] / r["family"] / idx
        base = read(file.with_suffix(".json"))
        with np.load(file.with_suffix(".npz")) as z:
            states, acts = z["states"], z["actions"]
        assert frozen(acts)[:16] == r["actions"]
        proposals = [s for s in base["signals"] if s["active"]]
        last = next((e for e in proposals if e["stage"] == "dest"), None)
        for key in keys:
            name = folder / key / idx
            row = read((root / name).with_suffix(".json"))
            audit = read((root / "audit" / name).with_suffix(".json"))
            assert all(
                row[k] == base[k]
                for k in (
                    "layout",
                    "pair",
                    "case",
                    "family",
                    "start",
                    "init",
                    "goal",
                    "tint",
                    "windows",
                    "colors",
                    "kind",
                )
            )
            assert audit["verified"] and all(
                row[k] == audit[k] for k in ("goal", "steps", "success")
            )
            cut = row["common"]
            assert row["method"] == key and cut == row["cut"] <= r["steps"]
            assert row["other"] == r["pair"] and row["alternate"] == r["goal"]
            with np.load((root / name).with_suffix(".npz")) as z:
                u = z["actions"]
                np.testing.assert_array_equal(u[:cut], acts[:cut])
                np.testing.assert_array_equal(z["states"][: cut + 1], states[: cut + 1])
                assert frozen(z["states"][: cut + 1])[:16] == row["prefix"]
                assert bool(z["checks"][:, 9 + r["goal"]].any()) == row["success"]
                wrong = bool(z["checks"][:, 3 - item(r)].any())
            plan = {}
            for e in proposals:
                stage = e["stage"]
                if key == "wait" and stage != "dest":
                    continue
                if (key, stage) in (
                    ("firm", "approach"),
                    ("no_place", "place"),
                    ("no_final", "dest"),
                ):
                    continue
                plan[e["tick"]] = stage
            assert row["timeline"] == [[i, s] for i, s in plan.items()]
            if key != "no_final" and last is not None:
                assert plan[last["tick"]] == "dest"
                np.testing.assert_array_equal(row["input"], last["value"])
            else:
                assert row["input"] is None
            if key == "identical":
                np.testing.assert_array_equal(u, acts)
                assert (
                    row["guard"] == [e["tick"] for e in r["door"]] and cut == r["steps"]
                )
            if key in ("free", "wait", "firm"):
                assert not row["guard"]
            for t in row["guard"]:
                stop = min([i for i in plan if i > t] + [len(u)])
                assert (
                    t > 0
                    and (u[t:stop, :6] == 0).all()
                    and (u[t:stop, 6] == u[t - 1, 6]).all()
                )
            n = len(u)
            assert row["steps"] == n and row["success"] == (
                row["stable"][r["goal"]] > 0
            )
            out[key].append(
                {
                    "layout": r["layout"],
                    "pair": r["pair"],
                    "goal": r["goal"],
                    "image": r["image"],
                    "init": r["init"],
                    "reset": r["reset"],
                    "question": r["question"],
                    "ok": row["success"],
                    "steps": n,
                    "elapsed": 50 * n,
                    "held": audit["still"],
                    "motion": frozen(u)[:16],
                    "wrong_lift": wrong,
                    "guard": row["guard"],
                    "plan": row["timeline"],
                    "cut": cut,
                    "changed": row["changed"],
                    "restored": len(row["restored"]),
                }
            )
    return out


def report(d):
    a = d["identical"]
    out = {}
    for k, rows in d.items():
        z = {
            "n": len(rows),
            "complete": sum(r["ok"] for r in rows),
            "held": sum(r["held"] == 50 for r in rows),
            "wrong_lift": sum(r["wrong_lift"] for r in rows),
            "paused": sum(bool(r["guard"]) for r in rows),
            "median_s": q(r["elapsed"] * 0.001 for r in rows if r["ok"]),
            "cost_s": round(
                float(np.mean([r["elapsed"] if r["ok"] else 12000 for r in rows]))
                * 0.001,
                5,
            ),
            "restored": sum(r["restored"] for r in rows),
            "changes": sum(
                r["motion"] != s["motion"] for r, s in zip(rows, a, strict=True)
            ),
        }
        if k != "identical":
            z["original_minus_this"] = compare(a, rows)
        out[k] = z
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--live", type=Path)
    p.add_argument("--label", default="contact")
    a = p.parse_args()
    if a.folder:
        save(a.out, collect(a.root, get(a.live)[a.label], a.source, a.folder))
    print(json.dumps(report(get(a.out)), sort_keys=True, indent=1, allow_nan=False))
