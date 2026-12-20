"""Audit each delayed-policy trial, then compare only matched layouts and perturbations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import get, q
from scene import frozen
from slip_scores import first
from slip_world import xy

from extract import read, save

CONDITIONS = {
    "stay": (6, 32, [-1]),
    "main": (6, 32, [2, 6]),
    "late": (6, 36, [2, 6]),
    "along": (6, 32, [0, 4]),
    "diagonal": (6, 33, [1, 3, 5, 7]),
    "milk": (5, 32, [-1, 2, 6]),
}
ARMS = ("base", "control", "shift")


def verify(root, path, tag, j, name, side, reference, *, conditions=CONDITIONS):
    meta = read((root / path).with_suffix(".json"))
    audit = read((root / "baudit" / path).with_suffix(".json"))
    item, tick, _ = conditions[name]
    assert (tag, j, name, side) == tuple(
        meta[k] for k in ("kind", "layout", "group", "direction")
    )
    e = meta["event"]
    assert (
        e == audit["event"] and e["item"] == item and e["tick"] == tick == meta["when"]
    )
    assert (meta["lag"], meta["chunk"], meta["begin"], meta["limit"]) == (7, 4, 0, 200)
    assert e["direction"] == side and e["mm"] == meta["mm"] == 30
    np.testing.assert_allclose(
        np.subtract(e["after"], e["before"]), np.r_[xy(side), 0], atol=2e-7
    )
    assert audit["verified"] and audit["targets"] == meta["targets"] == [item]
    with np.load((root / path).with_suffix(".npz")) as z:
        u, s, b = z["actions"], z["states"], z["checks"]
        n = len(u)
        assert n == meta["steps"] == audit["steps"] and tick + 2 < n <= 200
        assert frozen(z["init"]) == meta["initial"] and frozen(s[0]) == meta["start"]
        assert frozen(s[: tick + 1])[:16] == meta["prefix"]
        assert u.shape == (n, 7) and len(s) == n + 1 and b.shape == (n, 28)
        assert np.isfinite(u).all() and np.isfinite(s).all()
        touch, lift, inside, done = np.hsplit(b.astype(bool), 4)
        ok = done[:, item] & (inside.sum(1) == 1)
        assert not ok[:-1].any() and ok[-1] == audit["success"] == meta["success"]
        assert n == 200 or ok[-1]
        assert not np.any(done & (~lift | ~inside | touch))
        assert not np.any(lift[:-1] & ~lift[1:])
        assert (
            meta["contact"] == touch.any(axis=0).tolist()
            and meta["lift"] == lift[-1].tolist()
        )
        assert bool(np.any(np.delete(lift[-1], item))) == meta["extra_lift"]
        assert bool(lift[tick - 1, item]) == e["lift"]
        calls, trace, images = z["calls"], z["trace"], z["images"]
        assert (
            calls[:, 0].tolist()
            == list(range(7, n, 4))
            == [i for i, _ in meta["alpha"]]
        )
        assert (
            len(images) == len(calls) and calls[0, 1] == 0 and np.all(calls[1:, 1] == 1)
        )
        assert np.all(trace[:8] == -1) and not u[:8, :6].any()
        seq = np.arange(8, n)
        owner = 7 + (seq - 8) // 4 * 4
        assert (trace[8:, 0] == owner).all()
        assert (trace[8:, 1] == ((seq - 8) % 4 + (owner != 7))).all()
        when = first(trace[:, 0] > tick)
        assert when and when > tick and trace[when, 0] == when - 1
        if side == -1:
            reference[item] = (s, u, images)
        original, commands, views = reference[item]
        np.testing.assert_array_equal(s[: tick + 1], original[: tick + 1])
        np.testing.assert_array_equal(u[:when], commands[:when])
        f = int(np.sum(calls[:, 0] <= tick))
        # The initial observation is identical even if image rendering is nondeterministic.
        bad = int(np.count_nonzero(images[:f] != views[:f]))
        common = min(len(u), len(commands))
        changed = first(np.any(u[:common] != commands[:common], 1))
        assert changed is None or changed >= when
        if side != -1:
            assert not np.array_equal(s[tick + 1], original[tick + 1])
        # Retrospective diagnostics. Compare the first four executed commands
        # with fresh visual evidence to this policy's stationary-world commands.
        assert common >= when + 4
        delta = (u[when : when + 4, :3] - commands[when : when + 4, :3]).astype(float)
        reference_close = first(commands[:, 6] > 0)
        actual_close = first(u[:, 6] > 0)
        return {
            "layout": j,
            "tag": tag,
            "group": name,
            "tick": tick,
            "item": item,
            "side": side,
            "initial": meta["initial"][:16],
            "start": meta["start"][:16],
            "net": meta["hash"],
            "prefix": meta["prefix"],
            "actions": frozen(u)[:16],
            "frames_before_different": bad,
            "touch": bool(touch[:tick, item].any() or e["contact"]),
            "lifted_before": e["lift"],
            "overlap": e["overlap"],
            "first_new": when,
            "first_change": changed,
            "close": actual_close,
            "normal_close": reference_close,
            "reaction": round(float(delta[:, :2].mean(0) @ (xy(side) / 0.030)), 6),
            "vertical": round(float(delta[:, 2].mean()), 6),
            "contact": first(touch[:, item]),
            "lift": first(lift[:, item]),
            "extra": meta["extra_lift"],
            "ok": meta["success"],
            "held": audit["still"],
            "ticks": n,
        }


def collect(root, source="gripTrials", start=27100, count=48):
    result = []
    for j in range(start, start + count):
        for tag in ARMS:
            ref = {}
            for name, (_, _, sides) in CONDITIONS.items():
                for side in sides:
                    f = Path(source) / tag / name / str(j) / str(side)
                    result.append(verify(root, f, tag, j, name, side, ref))
    return result


def clean(x):
    return not (x["touch"] or x["lifted_before"] or x["overlap"])


def summarize(rows, expected):
    by = defaultdict(list)
    for z in rows:
        by[z["layout"]].append(z)
    groups = [v for v in by.values() if len(v) == expected]
    return {
        "n": len(rows),
        "ok": sum(z["ok"] for z in rows),
        "held": sum(z["ok"] and z["held"] == 50 for z in rows),
        "extra": sum(z["extra"] for z in rows),
        "all": sum(all(x["ok"] for x in group) for group in groups),
        "layouts": len(groups),
        "touch": sum(z["touch"] for z in rows),
        "overlap": sum(bool(z["overlap"]) for z in rows),
        "before": sum(z["lifted_before"] for z in rows),
        "lift": sum(z["lift"] is not None for z in rows),
        "mean_s": round(
            sum(z["ticks"] if z["ok"] else 200 for z in rows) * 0.05 / len(rows), 5
        )
        if rows
        else None,
        "success_median_s": q(z["ticks"] * 0.05 for z in rows if z["ok"]),
        "delay": q(z["first_new"] - z["tick"] for z in rows),
        "pixel_disagreement": sum(z["frames_before_different"] for z in rows),
        "first_close": q(z["close"] for z in rows),
        "never_close": sum(z["close"] is None for z in rows),
        "pair_close": sum(
            z["normal_close"] is not None and z["close"] is not None for z in rows
        ),
        "delay_close": q(
            z["close"] - z["normal_close"]
            for z in rows
            if z["normal_close"] is not None and z["close"] is not None
        ),
        "during_change": q(z.get("reaction") for z in rows),
        "positive": sum(z["reaction"] > 0 for z in rows),
        "vertical": q(z["vertical"] for z in rows),
    }


def compare(rows, a, b, clean_only=False):
    groups = defaultdict(list)
    for r in rows:
        u, v = r[a], r[b]
        if clean_only and (not clean(u) or not clean(v)):
            continue
        groups[u["layout"]].append(
            (int(u["ok"]) - int(v["ok"]), (u["ticks"] - v["ticks"]) * 0.05)
        )
    if not groups:
        return {"n": 0}
    s = np.array([np.sum(g, axis=0) for g in groups.values()])
    sizes = np.array(list(map(len, groups.values())))
    idx = np.random.default_rng(516273).integers(len(s), size=(10000, len(s)))
    diff = np.sum(s[idx], axis=1) / sizes[idx].sum(axis=1)[:, None]
    win = sum(x[0] > 0 for g in groups.values() for x in g)
    loss = sum(x[0] < 0 for g in groups.values() for x in g)
    return {
        "n": int(sizes.sum()),
        "layouts": len(groups),
        "gained": win,
        "lost": loss,
        "pp": round(float(100 * s[:, 0].sum() / sizes.sum()), 4),
        "ci_pp": np.round(np.quantile(diff[:, 0] * 100, [0.025, 0.975]), 4).tolist(),
        "seconds": round(float(s[:, 1].sum() / sizes.sum()), 5),
        "ci_s": np.round(np.quantile(diff[:, 1], [0.025, 0.975]), 5).tolist(),
    }


def stats(rows, start=27100, count=48):
    index = {(r["layout"], r["group"], r["side"], r["tag"]): r for r in rows}
    assert len(index) == len(rows) == 42 * count
    seeds = {}
    weights = {k: {x["net"] for x in rows if x["tag"] == k} for k in ARMS}
    assert (
        all(len(v) == 1 for v in weights.values())
        and len(set.union(*weights.values())) == 3
    )
    report = {"weights": {k: next(iter(v)) for k, v in weights.items()}}
    for family, (item, t, sides) in CONDITIONS.items():
        full = []
        for j in range(start, start + count):
            for side in sides:
                z = {k: index[j, family, side, k] for k in ARMS}
                for x in z.values():
                    assert (
                        x["tick"] == t
                        and x["item"] == item
                        and (x["initial"], x["start"])
                        == seeds.setdefault(j, (x["initial"], x["start"]))
                    )
                    assert x["ticks"] <= 200 and (x["ticks"] == 200 or x["ok"])
                full.append(z)
        sub = {family: full}
        if family == "milk":
            sub = {
                "milk_stay": [z for z in full if z["base"]["side"] == -1],
                "milk": [z for z in full if z["base"]["side"] != -1],
            }
        if family in ("main", "late"):
            for v in sides:
                sub[family + "_" + str(v)] = [z for z in full if z["base"]["side"] == v]
        for name, pairs in sub.items():
            size = len(pairs) // count
            results = {k: summarize([z[k] for z in pairs], size) for k in ARMS}
            for a, b in (("shift", "control"), ("shift", "base"), ("control", "base")):
                field = a + "_minus_" + b
                results[field] = compare(pairs, a, b)
                results[field + "_clean"] = compare(pairs, a, b, True)
            joint = [z for z in pairs if clean(z["shift"]) and clean(z["control"])]
            results["clean"] = {
                k: summarize([z[k] for z in joint], size) for k in ("shift", "control")
            }
            report[name] = results
    assert len(set(seeds.values())) == count
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--source", default="gripTrials")
    p.add_argument("--start", type=int, default=27100)
    p.add_argument("--count", type=int, default=48)
    a = p.parse_args()
    if a.root is not None:
        rows = collect(a.root, a.source, a.start, a.count)
        stats(rows, a.start, a.count)
        save(a.file, rows)
    else:
        print(
            json.dumps(
                stats(get(a.file), a.start, a.count),
                sort_keys=True,
                indent=1,
                allow_nan=False,
            )
        )
