"""Separate the initialization intervention, the training intervention, and live retests.

Training summaries are numerical only. No partially finished or unaudited test
rollouts are permitted. The same initial camera and original language timings
are checked on both sides wherever a recorded decision is reused.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from lift_report import common
from report import get, key, summarize
from scene import frozen
from series import lasting

from extract import export, read, save, summary


def training(root):
    table = {}
    for seed in (1, 2, 3):
        for name in ("base", "vary"):
            folder = f"nom96{name}" if seed == 1 else f"armrep/{seed}/{name}"
            values = summary(root / folder / "fit.json")
            r = read(root / folder / "fit.json")
            values.update({k: r[k] for k in ("paired_layouts", "paired_keys")})
            assert values["seed"] == 63194 + seed and values["labels"] == [
                95,
                96,
                94,
                88,
                88,
            ]
            assert values["steps"] == 6500 and values["paired_layouts"] == 96
            table[folder] = values
    assert len({v["paired_keys"] for v in table.values()}) == 1
    return table


def carried(root, group):
    rows = []
    path = root / group / "replace"
    for f in sorted(path.glob("*/*/*.json")):
        src = root / "holdq/parallel" / f.relative_to(path)
        meta = read(src)
        v = read(f)
        replay = read(root / "audit" / f.relative_to(root))
        assert replay["verified"] and replay["goal"] == v["request"] == meta["goal"]
        assert replay["success"] == v["success"] == (v["stable"][v["request"]] > 0)
        assert v["method"] == "replace" and v["steps"] == replay["steps"]
        assert (v["family"], v["case"], v["pair"]) == (
            meta["family"],
            meta["case"],
            meta["pair"],
        )
        with np.load(f.with_suffix(".npz")) as z:
            assert frozen(z["initial"]) == meta["init"]
            assert frozen(z["states"][0]) == meta["start"]
            assert len(z["actions"]) == len(z["conditions"]) == v["steps"]
            expected = np.zeros_like(z["conditions"])
            tick = meta["limit"]
            for e in meta["signals"]:
                if e["active"]:
                    expected[e["tick"] :] = e["value"]
                    if e["stage"] == "dest":
                        tick = e["tick"]
            np.testing.assert_array_equal(z["conditions"], expected)
            assert v["arrival"] == tick
            y = v["request"]
            wrong = [j for j, num in enumerate(v["stable"]) if j != y and num > 0]
            rows.append(
                {
                    "family": v["family"],
                    "case": v["case"],
                    "pair": v["pair"],
                    "goal": y,
                    "ok": v["success"],
                    "first": v["first"][y],
                    "lift": v["lift"][int(y >= 3)],
                    "init": meta["init"][:16],
                    "after": replay["last"],
                    "steps": v["steps"],
                    "decision": v["choice"],
                    "changed_tick": tick,
                    "wrong": wrong,
                    "replay": True,
                }
            )
    assert len(rows) == 80
    return rows


def make(root):
    cfg = training(root)
    routine = {}
    for part in ["armpilot", "check96/base", "check96/vary"]:
        for pose in ["fixed", "varied"]:
            for tick in [0] if part == "armpilot" else [0, 50]:
                group = f"{part}/{pose}/t{tick}"
                routine[group] = common(root, group, 160)
    data = {}
    for tag in ("redecide", "altrep/2", "altrep/3"):
        for mode in ("base", "vary"):
            data[f"{tag}/{mode}"] = carried(root, f"{tag}/{mode}")
    runs = export(root, ["varyq"], "read1.npz", True)
    assert len(runs["varyq"]) == 160 and all(r["clear"] for r in runs["varyq"])
    lasting(root, runs, runs)
    return {"fits": cfg, "controlled": routine, "reuse": data, "runs": runs}


def counts(rows):
    groups = defaultdict(list)
    for x in rows:
        groups[(x.get("family"), x["case"])].append(x)
    flags = [r for r in rows if r["ok"]]
    return {
        "n": len(rows),
        "ok": len(flags),
        "all": sum(all(r["ok"] for r in v) for v in groups.values()),
        "groups": len(groups),
        "by_target": [sum(r["goal"] == i for r in flags) for i in range(5)],
        "after": sum(r["after"] == 1 for r in flags),
        "first": sum(r["first"] > 0 for r in rows),
        "wrong": sum(bool(r["wrong"]) for r in rows),
    }


def paired(x, y, wt=5):
    assert len(x) == len(y)
    totals = defaultdict(list)
    for a, b in zip(x, y, strict=True):
        assert (a.get("family"), a["case"], a.get("pair"), a["goal"]) == (
            b.get("family"),
            b["case"],
            b.get("pair"),
            b["goal"],
        )
        if wt == 5:
            assert a["scene"] == b["scene"]
        else:
            assert a["init"] == b["init"]
        totals[a.get("family"), a["case"]].append(int(b["ok"]) - int(a["ok"]))
    vals = np.asarray(list(totals.values()), float)
    assert vals.shape[1] == wt
    rng = np.random.default_rng(97806)
    families = sorted({a for a, _ in totals})
    blocks = []
    for fam in families:
        t = np.array([v for (f, _), v in totals.items() if f == fam])
        blocks.append(t.mean(1)[rng.integers(len(t), size=(10000, len(t)))])
    draws = np.concatenate(blocks, axis=1).mean(1)
    return {
        "gained": int((vals > 0).sum()),
        "lost": int((vals < 0).sum()),
        "difference_pp": round(float(vals.mean() * 100), 4),
        "ci_pp": np.round(100 * np.quantile(draws, [0.025, 0.975]), 4).tolist(),
    }


def measure(d, prior):
    scene, arms = {}, {}
    for part, rows in d["controlled"].items():
        for r in rows:
            assert scene.setdefault(r["case"], r["scene"]) == r["scene"]
            keyarm = r["case"], "varied" in part
            assert arms.setdefault(keyarm, r["arms"]) == r["arms"]
    assert len(scene) == 32 and len(arms) == 64
    assert len({v for (k, off), v in arms.items() if not off}) == 1
    assert len({v for (k, off), v in arms.items() if off}) == 32
    out = {
        "controlled": {k: counts(r) for k, r in d["controlled"].items()},
        "reuse": {k: counts(r) for k, r in d["reuse"].items()},
        "paired": {},
    }
    for part, rows in d["controlled"].items():
        if "/base/" in part:
            new = d["controlled"][part.replace("/base/", "/vary/")]
            assert all(r["init"] == s["init"] for r, s in zip(rows, new, strict=True))
            out["paired"][part] = paired(rows, new)
    out["paired"]["arm_change"] = paired(
        d["controlled"]["armpilot/fixed/t0"], d["controlled"]["armpilot/varied/t0"]
    )
    orig = prior["runs"]
    base = {key(r): r for r in orig["holdq"] if r["kind"] == "parallel"}
    for part, rows in d["reuse"].items():
        for r in rows:
            q = base[key(r)]
            assert (r["init"], r["goal"], r["decision"], r["changed_tick"]) == (
                q["init"],
                q["goal"],
                q.get("choice", -1) if q.get("choice_live") else -1,
                q.get("answer_tick", 240) if q.get("choice_live") else 240,
            )
        if part.endswith("/base"):
            out["paired"][part] = paired(rows, d["reuse"][part[:-4] + "vary"], 2)
    runs = {**d["runs"], **{k: orig[k] for k in ("holdp", "holdq", "holdo", "holdob")}}
    a = "varyq/parallel"
    refs = (
        "holdq/parallel",
        "varyq/short",
        "holdp/direct-skip",
        "holdp/raw-skip",
        "holdo/parallel",
        "holdo/off",
    )
    out["timing"] = summarize(
        {"runs": runs}, "holdp/direct-skip", [a + "," + b for b in refs]
    )
    b = sorted(base.values(), key=key)
    v = sorted((r for r in runs["varyq"] if r["kind"] == "parallel"), key=key)
    out["live"] = paired(b, v, 2)
    out["live"].update(
        same_decision=sum(
            x.get("choice") == y.get("choice") for x, y in zip(b, v, strict=True)
        ),
        same_tick=sum(
            x.get("answer_tick") == y.get("answer_tick")
            for x, y in zip(b, v, strict=True)
        ),
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--original", type=Path, default=Path(__file__).with_name("main_runs.json.gz")
    )
    a = p.parse_args()
    if a.root:
        d = make(a.root)
        measure(d, get(a.original))
        save(a.path, d)
    else:
        print(
            json.dumps(measure(get(a.path), get(a.original)), sort_keys=True, indent=2)
        )
