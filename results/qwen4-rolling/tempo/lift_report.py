"""Confirm matched demonstration sources, check motion prefixes and export numeric results."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scene import frozen

from extract import export, read, save, summary

NAMES = ("resume-control", "resumed")
EXTRA = ("match1", "pair1")


def common(root, part, limit, *, lift=False):
    """Physical states and applied commands must match until the message arrives."""
    packed = export(root, [part], require_audit=True, check_twins=False)[part]
    assert len(packed) == limit
    files = sorted((root / part).rglob("*.json"))
    assert len(files) == len(packed)
    for f, r in zip(files, packed, strict=True):
        v = read(f)
        k = r["at"]
        assert (r["case"], r["goal"]) == (v["case"], v["y"])
        with np.load(f.with_suffix(".npz")) as z:
            assert r["prefix"] == frozen(z["states"][: k + 1])[:16]
            r["arms"] = frozen(z["initial"][1:8])[:16]
            r["scene"] = frozen(z["initial"][8:])[:16]
            r["common"] = frozen(z["actions"][:k])[:16]
            y = r["goal"]
            c = np.zeros_like(z["language"])
            c[:, int(y >= 3)] = 1
            c[k:, 2 + y] = 1
            np.testing.assert_array_equal(c, z["language"])
            if "scene" in v:
                assert v["scene"][:16] == r["scene"]
            if lift:
                assert r["lift_tick"] == v["first_lift"]
                r["missing"] = v["missing"]
                if r["missing"]:
                    assert not r["ok"] and k == r["steps"]
                else:
                    assert k == v["pause"] + v["first_lift"] < 240
    return packed


def records(root):
    aux = []
    for src, pol in (("polibranch", "rlinf"), ("jaxbranch", "openpi")):
        for f in sorted((root / src).glob("*/lift/*/*.json")):
            v = read(f)
            i = v["idx"]
            other = "teach" if i < 200 else "jitter"
            old = v["old"]
            ref = read(root / other / f"{i:05d}/{old}.json")
            assert ref["initial"] == v["initial"] and ref["success"]
            assert v["stage"] == "lift" and v["policy"] == pol and v["attempt"] == 0
            assert v["seed"] == 7477901 + 103 * i and v["fork"] < v["steps"] <= 200
            assert v["success"] == (v["stable"][v["goal"]] > 0)
            if v["success"]:
                a = read(root / "audit" / f.relative_to(root))
                assert a["verified"] and a["success"] and a["steps"] == v["steps"]
            aux.append(
                {
                    **{
                        x: v[x]
                        for x in (
                            "policy",
                            "idx",
                            "old",
                            "goal",
                            "fork",
                            "steps",
                            "renders",
                            "success",
                        )
                    },
                    "init": v["initial"][:16],
                }
            )
    assert len(aux) == 497
    keep = {}
    for i in [*range(50, 146), *range(200, 380)]:
        home = root / ("teach" if i < 200 else "jitter") / f"{i:05d}"
        both = [read(home / f"{y}.json") for y in (3, 4)]
        assert both[0]["initial"] == both[1]["initial"]
        keep[str(i)] = [bool(r["success"]) for r in both]
    return aux, keep


def make(root):
    aux, keep = records(root)
    fit = {k: summary(root / k / "fit.json") for k in (*NAMES, *EXTRA)}
    runs = {}
    for model in (*NAMES, *EXTRA):
        for pause in (0, 15):
            part = f"lifted/{model}/pause{pause}"
            runs[part] = common(root, part, 48, lift=True)
    for model in NAMES:
        for delay in (0, 4, 65):
            part = f"auto/{model}/t{delay}"
            runs[part] = common(root, part, 48)
        for tag in ("fixed", "varied"):
            for delay in (0, 65):
                part = f"autoarm/{model}/{tag}/t{delay}"
                runs[part] = common(root, part, 64)
    assert not {r["init"] for rows in runs.values() for r in rows} & {
        r["init"] for r in aux
    }
    return {"runs": runs, "teacher": aux, "source_success": keep, "fits": fit}


def rate(rows):
    return [sum(int(r["success"]) for r in rows), len(rows)]


def teachers(d):
    available = {int(i): r for i, r in d["source_success"].items()}
    tested = [*range(50, 74), *range(200, 224)]
    overlap = {i for i in tested if all(available[i])}
    base = d["teacher"]
    result = {}
    seen = set()
    forks = defaultdict(set)
    for r in base:
        fields = r["policy"], r["idx"], r["old"], r["goal"]
        assert fields not in seen
        seen.add(fields)
        forks[r["idx"], r["old"]].add((r["init"], r["fork"]))
    assert all(len(s) == 1 for s in forks.values())
    for pol in ("openpi", "rlinf"):
        rows = [r for r in base if r["policy"] == pol and r["idx"] in tested]
        assert len(rows) == 168
        for old, new in ((3, 3), (3, 4), (4, 3), (4, 4)):
            b = [r for r in rows if r["old"] == old and r["goal"] == new]
            both = [r for r in b if r["idx"] in overlap]
            assert len(both) == len(overlap)
            result[f"{pol}/{old}{new}"] = {
                "all": rate(b),
                "overlap": rate(both),
                "median_fork": median(r["fork"] for r in b),
            }
    x = [r for r in base if r["policy"] == "rlinf" and r["old"] == 3 and r["goal"] == 4]
    confirm = sum(r["success"] and all(available[r["idx"]]) for r in x)
    assert confirm == d["fits"]["resumed"]["alternate"] == 173
    return {
        "first": result,
        "all34": rate(x),
        "matched_pairs": confirm,
        "successful_replayed": dict(Counter(r["policy"] for r in base if r["success"])),
        "render_variations": sum(r["renders"] for r in base),
    }


def evaluate(d):
    out = {}
    init = defaultdict(set)
    for part, rows in sorted(d["runs"].items()):
        by = defaultdict(list)
        for v in rows:
            assert v["replay"]
            by[v["case"]].append(v)
            init[v["case"], "varied" in part].add((v["init"], v["reset"]))
        assert all([x["goal"] for x in both] == [3, 4] for both in by.values())
        different = [
            key
            for key, pair in by.items()
            if len({(x["at"], x["prefix"], x["common"]) for x in pair}) != 1
        ]
        if part.startswith("lifted/"):
            assert not different
        events = [r["lift_tick"] for r in rows if r["lift_tick"] > 0]
        good = [r["steps"] for r in rows if r["ok"]]
        out[part] = {
            "n": len(rows),
            "different_prefix": different,
            "ok": len(good),
            "both": sum(all(x["ok"] for x in pair) for pair in by.values()),
            "last": sum(r["after"] == 1 for r in rows if r["ok"]),
            "by_goal": [sum(r["ok"] for r in rows if r["goal"] == j) for j in (3, 4)],
            "missing": sum(r.get("missing", False) for r in rows),
            "lifted_before_or_at": sum(0 < r["lift_tick"] <= r["at"] for r in rows),
            "median_lift_tick": median(events) if events else None,
            "median_success_tick": median(good) if good else None,
            "mean_penalty_tick": round(
                sum(r["steps"] if r["ok"] else 240 for r in rows) / len(rows), 4
            ),
        }
    assert all(len(v) == 1 for v in init.values())
    return {
        "teacher": teachers(d),
        "student": out,
        "attempts": sum(len(rows) for rows in d["runs"].values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    a = p.parse_args()
    if a.root:
        content = make(a.root)
        evaluate(content)
        save(a.path, content)
    else:
        print(
            json.dumps(
                evaluate(json.loads(gzip.decompress(a.path.read_bytes()))),
                sort_keys=True,
                indent=2,
            )
        )
