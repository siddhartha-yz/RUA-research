"""Audit use of the explicit decision. Never pass these labels to the policy."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
from commands import object_id

FAMILIES = ("spoken", "negative", "ordinal", "spatial")


def read(p):
    return json.loads(p.read_text())


def grouped_interval(x, indices, seed=20261220):
    x = np.array(x, float)
    ids, groups = np.unique(indices, return_inverse=True)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(ids), (20000, len(ids)))
    samples = np.bincount(groups, weights=x)[selected].sum(1) / np.bincount(groups)[
        selected
    ].sum(1)
    return np.percentile(samples, [2.5, 97.5]).tolist()


def trial(record, family, intervention="as_is", **kwargs):
    table = record["views"]
    info = record["results"][family]
    nominal = np.array(record["obj"])
    want = np.asarray(info["y"])
    got = np.asarray(info["code"])
    q = got.copy()
    assert want.shape == got.shape == (2, 2)
    if intervention == "correct_name":
        q = want.copy()
    if intervention == "exchange":
        q = q[:, ::-1]
    if intervention == "clamp":
        q = np.repeat(q[:, :1], 2, axis=1)
    shifts = []
    valid = []
    pos = []
    for j in range(2):
        bank = table[j]["mm"]
        origin = np.array(table[j]["goals_mm"])
        end = np.stack([bank.get(str(i), bank["stop"]) for i in q[j]])
        shifts.append(end)
        valid.append([str(i) in bank for i in q[j]])
        pos.append(
            np.stack([origin[int(np.flatnonzero(nominal == i)[0])] for i in want[j]])
        )
    actual = np.array(shifts)
    assert actual.shape == (2, 2, 3, 4, 2)
    valid = np.asarray(valid)
    pos = np.asarray(pos)
    axis = pos[:, 1] - pos[:, 0]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    sep = ((actual[:, 1] - actual[:, 0]) * axis[:, None, None]).sum(-1)
    gap = sep.mean((1, 2))
    gains = np.linalg.norm(pos, axis=-1) - np.linalg.norm(
        pos - actual.mean((2, 3)), axis=-1
    )
    semantic = q == want
    legal = bool(valid.all())
    travel = legal and bool((gap > 10).all())
    if intervention == "clamp":
        assert (sep == 0).all()
    return dict(
        all_correct=bool(semantic.all()),
        correct=int(semantic.sum()),
        valid=legal,
        motion=travel,
        dir=bool(legal and (gap > 0).all()),
        strict=bool(legal and (gap > 50).all()),
        both=bool(travel and semantic.all()),
        closer=bool(travel and (gains > 0).all()),
        each=bool(travel and (gains > 0).all() and semantic.all()),
        gap=gap.tolist(),
        gain=gains.tolist(),
        per_seed=(legal & (sep.mean(2) > 10).all(0)).tolist(),
    )


def summarize(rows):
    summary = {}
    for family in FAMILIES:
        base = [r for r in rows if family in r["results"]]
        if not base:
            continue
        flags = [("", base)]
        if family == "spatial":
            flags.append(("_wide", [r for r in base if r["separation"] >= 20]))
        for suffix, subset in flags:
            if not subset:
                continue
            for mode in ("as_is", "exchange", "clamp", "correct_name"):
                rr = [trial(r, family, mode) for r in subset]
                if mode == "exchange":
                    for r, z in zip(subset, rr):
                        assert np.allclose(
                            z["gap"], -np.array(trial(r, family)["gap"]), atol=1e-6
                        )
                metrics = {
                    k: sum(int(t[k]) for t in rr)
                    for k in (
                        "correct",
                        "all_correct",
                        "valid",
                        "motion",
                        "both",
                        "closer",
                        "each",
                        "strict",
                        "dir",
                    )
                }
                metrics["count"] = len(rr)
                metrics["sources"] = len({r["src"] for r in subset})
                metrics["seeds"] = np.sum([r["per_seed"] for r in rr], 0).tolist()
                metrics["mean_gain_mm"] = float(np.mean([r["gain"] for r in rr]))
                metrics["median_gap_mm"] = float(np.median([r["gap"] for r in rr]))
                metrics["joint_interval"] = grouped_interval(
                    [t["both"] for t in rr], [r["src"] for r in subset]
                )
                summary[f"{family}{suffix}/{mode}"] = metrics
    return summary


def pack(c, bank, outcomes):
    rows = read(c / "location_v1/cue_order.json")
    output = []
    g = defaultdict(dict)
    for q in outcomes:
        if q["source"] != "reach":
            continue
        t = g[q["tag"], q["family"]]
        k = q["side"], q["branch"]
        assert k not in t
        t[k] = (q["y"], q["code"])
    vision = np.load(bank / "vision.npz", allow_pickle=False)
    for i, r in enumerate(rows):
        if r["train"]:
            continue
        tag = r["tag"]
        with np.load(bank / "roll" / (tag + ".npz"), allow_pickle=False) as s:
            assert tag == s["tag"] == vision["tags"][i]
            mask = s["valid"]
            start = s["begin"][:2] * 1000
            ends = s["ends"][..., :2]
        views = read(c / "swap" / tag / "view.json")
        obj = [object_id(k) for k in r["names"]]
        res = {}
        for family in FAMILIES:
            t = g[tag, family]
            if len(t) < 4:
                assert family == "spatial" or not t
                continue
            w = np.array([[t[s, b] for b in (0, 1)] for s in (0, 1)])
            assert all(set(v) == set(obj) for v in w[:, :, 0])
            res[family] = dict(y=w[:, :, 0].tolist(), code=w[:, :, 1].tolist())
        scene = []
        for j, v in enumerate(views):
            target = 1000 * np.array(v["xyz"])[:, :2]
            delta = target - start
            m = {
                str(k): ends[:, :, j, k].round(6).tolist()
                for k in np.flatnonzero(mask[j])
            }
            m["stop"] = ends[:, :, j, 10].round(6).tolist()
            estimate = vision["xy"][i, j, obj]
            scene.append(
                dict(
                    goals_mm=delta.round(5).tolist(),
                    mm=m,
                    score=vision["quality"][i, j, obj].tolist(),
                    err_mm=np.linalg.norm(target - estimate, axis=-1).tolist(),
                    pixels=v["pixels"],
                )
            )
        width = min(abs(v["xy"][1][0] - v["xy"][0][0]) for v in views)
        output.append(
            dict(
                src=r["i"], tag=tag, obj=obj, separation=width, views=scene, results=res
            )
        )
    assert len(output) == 48
    return output


def other(outcomes):
    result = {}
    for family in sorted({q["family"] for q in outcomes}):
        u = [q for q in outcomes if q["family"] == family]
        correct = [q["y"] == q["code"] for q in u]
        full = [q["y"] == q["unconstrained"] for q in u]
        result[family] = dict(
            n=len(u),
            correct=sum(correct),
            greedy=sum(full),
            median_mass=float(np.median([q["mass"] for q in u])),
            median_ms=float(np.median([q["elapsed_ms"] for q in u])),
            p95_ms=float(np.percentile([q["elapsed_ms"] for q in u], 95)),
        )
    for src in ("same", "grip"):
        rows = defaultdict(list)
        for q in outcomes:
            if q["source"] == src:
                rows[q["idx"]].append(q)
        result[src + "_groups"] = {
            str(size): sum(
                1
                for v in rows.values()
                if len(v) == size and all(q["y"] == q["code"] for q in v)
            )
            for size in sorted({len(v) for v in rows.values()})
        }
    return result


def aggregate(rows, examples):
    return dict(decision=other(examples), physical=summarize(rows))


def report(path):
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return aggregate(data["rows"], data["entries"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "bank", "result", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    src = [json.loads(x) for x in a.result.read_text().splitlines()]
    rows = pack(a.root, a.bank, src)
    # Published rows hold classifications, latencies, geometry and measured displacements.
    clean = [
        {
            k: v
            for k, v in z.items()
            if k
            in (
                "source",
                "idx",
                "tag",
                "side",
                "branch",
                "family",
                "y",
                "code",
                "unconstrained",
                "mass",
                "elapsed_ms",
                "api_ms",
                "length",
            )
        }
        for z in src
    ]
    with gzip.open(a.out.with_suffix(".json.gz"), "wt", encoding="utf-8") as f:
        json.dump(
            dict(rows=rows, entries=clean), f, allow_nan=False, separators=(",", ":")
        )
    val = report(a.out.with_suffix(".json.gz"))
    a.out.with_suffix(".json").write_text(json.dumps(val, indent=2, allow_nan=False))
    for k, v in val["physical"].items():
        if "/as_is" in k or k.startswith("spoken/"):
            print(
                k,
                *(
                    v[z]
                    for z in (
                        "count",
                        "correct",
                        "all_correct",
                        "motion",
                        "both",
                        "closer",
                        "each",
                        "strict",
                        "seeds",
                    )
                ),
            )
    print(val["decision"]["same_groups"], val["decision"]["grip_groups"])


if __name__ == "__main__":
    main()
