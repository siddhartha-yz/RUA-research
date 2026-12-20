"""Check complete counterfactual trees of 5 possible deliveries, from identical arm states.

Only physical step counts enter this analysis. All intervals resample whole resets.
Force the teacher to start at the exact same pose; its query budget isn't hardware time.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import get, q
from scene import frozen

from extract import checked, read, save

DEV = {
    "options": (11400, 12, [16, 32, 48]),
    "optmatch": (13000, 6, [16, 32]),
    "rebranch": (13000, 6, [16, 32]),
    "r_recover_control": (13000, 6, [16, 32]),
    "r_recover32": (13000, 6, [16, 32]),
}
HELD = {k: (14000, 24, [16, 32]) for k in ("heldprior", "heldlonger", "heldcorrect")}
MODES = ("wait", "bowl", "wine", "mix", "mean")


def relevant(r):
    k = r["mode"]
    if k in ("bowl", "wine"):
        return "same" if (r["goal"] >= 3) == (k == "wine") else "wrong"
    return k


def aggregate(root, name, training=False):
    out = []
    for f in sorted((root / name).glob("*/*/*/*.json")):
        row = read(f)
        a = read(root / "audit" / f.relative_to(root))
        y = row.get("goal", row.get("y"))
        i, k = row["case"], row["at"]
        assert f == root / name / row["mode"] / f"t{k}" / str(i) / f"{y}.json"
        assert (
            a["verified"]
            and a["success"] == row["success"]
            and a["goal"] == y
            and a["steps"] == row["steps"]
        )
        assert row["success"] == (row["stable"][y] > 0)
        if a["success"]:
            assert a["more"] == 50 and row["stable"][y] == row["steps"]
        if "prefix_hash" in row:
            z, d = checked(f, row)
            with z:
                prefix = frozen(z["states"][: k + 1])[:16]
                assert prefix == row["prefix_hash"]
                d["arm"] = frozen(z["actions"][:k].astype("d"))[:16]
                d["before"] = z["checks"][:k, :4].max(0).astype(int).tolist()
                assert not np.any(z["checks"][:k, 9:])
        else:
            assert not row["native"]
            prefix = row["prefix"]
            d = {
                "goal": y,
                "init": row["initial"][:16],
                "reset": row["start"][:16],
                "case": i,
                "before": row["moved"],
                "ok": row["success"],
                "steps": row["steps"],
                "first": row["first"][y],
                "wrong": [j for j, b in enumerate(row["stable"]) if b > 0 and j != y],
            }
        if training:
            assert row["spread"] == 0.015 and row["sigma"] == 0.020
        d.update(
            mode=row["mode"],
            prefix=prefix,
            at=k,
            held=a["still"],
            last=a["last"],
            lift=row["lift"],
            contact=row["contact"],
        )
        out.append(d)
    assert out
    return out


def fitmeta(root, name):
    z = read(root / name / "fit.json")
    return {
        k: z[k]
        for k in (
            "samples",
            "episodes",
            "params",
            "labels",
            "initial",
            "seed",
            "lr",
            "steps",
            "bs",
            "masked",
            "begin_case",
            "span",
            "corrective",
            "recovery_labels",
            "recovery_episodes",
            "recovery_prefixes",
            "recovery_samples",
        )
        if k in z
    }


def dataset(root, extra):
    groups = dict(DEV)
    if extra:
        groups.update(HELD)
    return {
        "runs": {name: aggregate(root, name) for name in groups},
        "training": aggregate(root, "recover_train", True) if extra else [],
        "config": {
            name: fitmeta(root, name)
            for name in (
                ["recover_control", "recover32"] + (["recover_all"] if extra else [])
            )
        },
    }


def check(blob):
    spec = DEV if not blob["training"] else {**DEV, **HELD}
    assert set(blob["runs"]) == set(spec)
    init = {}
    states = {}
    arms = {}
    for name, (a, b, t) in spec.items():
        rows = blob["runs"][name]
        want = {
            (j, mode, k, y)
            for j in range(a, a + b)
            for mode in MODES
            for k in t
            for y in range(5)
        }
        for r in rows:
            j, m, k, g = r["case"], r["mode"], r["at"], r["goal"]
            want.remove((j, m, k, g))
            assert 0 < k < r["steps"] <= 240
            assert init.setdefault(j, (r["init"], r["reset"])) == (
                r["init"],
                r["reset"],
            )
            item = (r["prefix"], r["before"])
            assert states.setdefault((j, m, k), item) == item
            if "arm" in r:
                assert arms.setdefault((j, m, k), r["arm"]) == r["arm"]
        assert not want
    assert len(init) == len(set(init.values()))
    if blob["training"]:
        by = defaultdict(list)
        for r in blob["training"]:
            by[r["case"]].append(r)
        assert set(by) == set(range(13100, 13388))
        for j, z in by.items():
            assert sorted(x["goal"] for x in z) == list(range(5))
            assert all(
                len({x[tag] for x in z}) == 1
                for tag in ("prefix", "at", "mode", "init", "reset")
            )
            assert (
                j not in init
                and z[0]["mode"] != "wait"
                and z[0]["at"] in range(8, 33, 4)
            )
            init[j] = (z[0]["init"], z[0]["reset"])
        assert len({v[0] for v in init.values()}) == len(init)
        assert len({v[1] for v in init.values()}) == len(init)
        for name, n in (("recover32", 32), ("recover_all", 288)):
            d = blob["config"][name]
            kept = [x for x in blob["training"] if x["case"] < 13100 + n and x["ok"]]
            assert d["recovery_episodes"] == len(kept)
            assert d["recovery_samples"] == sum(
                min(x["steps"] - x["at"], 28) for x in kept
            )
            assert (
                d["recovery_labels"]
                == np.bincount([x["goal"] for x in kept], minlength=5).tolist()
            )
            for fld in ("initial", "lr", "steps", "bs", "masked", "seed", "params"):
                assert d[fld] == blob["config"]["recover_control"][fld]
            assert d["span"] == 28 and d["corrective"] == 0.25


def summaries(rows):
    def other(x):
        return 1 - int(x["goal"] >= 3)

    def right(x):
        return int(x["goal"] >= 3)

    return {
        "n": len(rows),
        "ok": sum(x["ok"] for x in rows),
        "held": sum(x["held"] == 50 for x in rows),
        "last": sum(x["last"] == 1 for x in rows),
        "ok_after_contact": sum(x["ok"] and any(x["before"]) for x in rows),
        "wrong_lift_after_clear": sum(
            not any(x["before"]) and x["lift"][other(x)] for x in rows
        ),
        "ok_despite_wrong_lift": sum(x["ok"] and x["lift"][other(x)] for x in rows),
        "median_sim": q(x["steps"] / 20 for x in rows if x["ok"]),
        "charged_sim": round(
            sum(x["steps"] if x["ok"] else 240 for x in rows) / (20 * len(rows)), 4
        ),
        "first": sum(x["first"] > 0 for x in rows),
        "before_contact_or_lift": sum(any(x["before"]) for x in rows),
        "other_gripped": sum(x["lift"][other(x)] for x in rows),
        "requested_lift": sum(x["lift"][right(x)] for x in rows),
        "wrong_drop": sum(
            any(int(v >= 3) != right(x) for v in x["wrong"]) for x in rows
        ),
        "wrong_place_only": sum(
            any(int(v >= 3) == right(x) for v in x["wrong"]) for x in rows
        ),
        "by_goal": [
            [
                sum(x["goal"] == g and x["ok"] for x in rows),
                sum(x["goal"] == g for x in rows),
            ]
            for g in range(5)
        ],
    }


def contrast(a, b):
    def ii(x):
        return (x["case"], x["mode"], x["at"], x["goal"])

    a, b = sorted(a, key=ii), sorted(b, key=ii)
    assert list(map(ii, a)) == list(map(ii, b))
    delta = defaultdict(list)
    for x, y in zip(a, b, strict=True):
        assert x["prefix"] == y["prefix"]
        delta[x["case"]].append(int(x["ok"]) - int(y["ok"]))
    u = np.asarray(list(delta.values()))
    dif = u.mean(1)
    rng = np.random.default_rng(982141)
    sample = rng.choice(dif, (10000, len(dif))).mean(1)
    return {
        "n": len(a),
        "starts": len(dif),
        "gains": int((u == 1).sum()),
        "losses": int((u == -1).sum()),
        "pp": round(100 * dif.mean(), 3),
        "ci95pp": np.round(100 * np.quantile(sample, [0.025, 0.975]), 3).tolist(),
        "better_starts": int((dif > 0).sum()),
        "worse_starts": int((dif < 0).sum()),
    }


def score(blob):
    check(blob)
    result = {}
    tables = {}
    for name, records in blob["runs"].items():
        sets = defaultdict(list)
        for r in records:
            sets[str(r["at"]) + "/" + relevant(r)].append(r)
        tables[name] = sets
        result[name] = {g: summaries(v) for g, v in sets.items()}
    out = {"metrics": result}
    if blob["training"]:
        out["paired"] = {
            v: {g: contrast(r, tables[v][g]) for g, r in tables["heldcorrect"].items()}
            for v in ("heldlonger", "heldprior")
        }
        tr = defaultdict(list)
        for r in blob["training"]:
            tr[relevant(r)].append(r)
            tr[relevant(r) + "/" + str(r["at"])].append(r)
        out["training"] = {k: summaries(v) for k, v in tr.items()}
        out["configs"] = blob["config"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    if a.root:
        blob = dataset(a.root, not a.dev)
        check(blob)
        save(a.path, blob)
    else:
        print(json.dumps(score(get(a.path)), indent=2, sort_keys=True, allow_nan=False))
