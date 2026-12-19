"""Rebuild the aggregate report using only anonymous rows and NumPy."""

import argparse
import gzip
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

TAGS = ("s2", "w2", "s8", "w8", "onset", "repair", "later")
STAGES = ("drop", "reach", "carry")
CHECKS = (
    ("w2", "s2"),
    ("s8", "s2"),
    ("w8", "w2"),
    ("w8", "s8"),
    ("onset", "s2"),
    ("repair", "s2"),
    ("repair", "onset"),
    ("repair", "later"),
)


def number(x):
    return round(float(x), 7)


def mean(x):
    return number(np.mean(x))


def med(x):
    return number(np.median(x))


def pct(x, q):
    return number(np.quantile(x, q))


def wilson(k, n):
    z = 1.959963985
    d = 1 + z * z / n
    p = k / n
    center = (p + z * z / (2 * n)) / d
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [number(max(0.0, center - radius)), number(min(1.0, center + radius))]


@lru_cache(maxsize=12)
def resampling_counts(g):
    """Use exactly the same fixed-seed draws whenever the group count repeats."""
    counts = np.random.default_rng(16403).multinomial(g, np.full(g, 1 / g), size=10000)
    counts.flags.writeable = False
    return counts


def interval(x, clusters=None):
    v = np.array(x, dtype=float)
    labels = clusters if clusters is not None else list(range(len(x)))
    groups, gix = np.unique(labels, return_inverse=True)
    g = len(groups)
    count = resampling_counts(g)
    w = count[:, gix]
    z = (w @ v) / w.sum(1)
    return [mean(v), pct(z, 0.025), pct(z, 0.975)]


def paired(x, y, clusters=None, binary=True):
    a = np.array(x, dtype=float)
    b = np.array(y, dtype=float)
    assert a.shape == b.shape and np.isfinite(a + b).all()
    plus = int(np.sum(a > b))
    minus = int(np.sum(a < b))
    result = {"diff_and_95": interval(a - b, clusters), "better": plus, "worse": minus}
    if binary and clusters is None:
        assert np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()
        m = plus + minus
        result["exact_two_sided"] = round(
            min(
                1.0,
                2 * sum(math.comb(m, u) for u in range(min(plus, minus) + 1)) / 2**m,
            ),
            10,
        )
    return result


def train(d):
    rows = d["train"]
    assert d["split"] == {"train": 453, "dev": 58, "test": 130, "novel": 118}
    assert len(rows) == 453 and len({r["source"] for r in rows}) == 357
    subsets = {
        "all": list(range(len(rows))),
        "two_objects": [i for i, r in enumerate(rows) if r["switch"]],
        "object_suite": [
            i for i, r in enumerate(rows) if r["suite"] == "libero_object"
        ],
        "switch": [i for i, r in enumerate(rows) if "pair" in r],
        "main": [i for i, r in enumerate(rows) if r.get("i") is not None],
    }
    assert [len(v) for v in subsets.values()] == [453, 163, 108, 34, 19]
    table = Counter(tuple(rows[i]["pair"]) for i in subsets["switch"])
    by_start = {}
    for (a, b), n in sorted(table.items()):
        by_start.setdefault(a, {})[b] = n
    sources = {k: len({rows[i]["source"] for i in ix}) for k, ix in subsets.items()}
    held = {"n": len(d["overlap"])}
    for k in ["pair", "new", "both"]:
        held[k] = sum(bool(q[k]) for q in d["overlap"])
    result = {
        "pairs": d["split"],
        "groups": sources,
        "sizes": {k: len(ix) for k, ix in subsets.items()},
        "by_start": by_start,
        "overlap": held,
        "all_branch_commands": sum(sum(r["n"]) for r in rows),
        "all_possible_windows": sum(sum(n - 9 for n in r["n"]) for r in rows),
    }
    sam = {}
    for tag in TAGS:
        reports = d["runs"][tag]
        s = np.array([q["sample"] for q in reports])
        sam[tag] = s
        assert s.shape == (3, 453, 10)
        assert (s[:, :, :3].sum((1, 2)) == reports[0]["steps"] * 128).all()
        assert (s[:, :, 3:6] >= s[:, :, 7:10]).all()
        assert (s[:, :, 3:6].sum(-1) <= s[:, :, 6]).all()
        assert (s[:, :, 6] <= s[:, :, 2]).all()
        if tag == "s2":
            assert all(
                t["replay"] == {"losses_equal": True, "weights_max_abs": 0}
                for t in reports
            )
        rep = reports[0]
        info = {
            "parameters": rep["parameters"],
            "updates": rep["steps"],
            "dev_mean": mean([q["log"]["dev"] for q in reports]),
            "peak_mib": max(q["log"]["peak_mib"] for q in reports),
            "seconds": [q["log"]["seconds"] for q in reports],
        }
        for name, ix in subsets.items():
            m = s[:, ix]
            a = m.sum(1)
            info[name] = {
                "prefix_keep_change": a[0, :3].tolist(),
                "step0": a[:, 3].tolist(),
                "step1": a[:, 4].tolist(),
                "step0_to_9": a[:, 6].tolist(),
                "mixed_step0": a[:, 7].tolist(),
                "mixed_step1": a[:, 8].tolist(),
                "mixed_total": a[:, 7:].sum(-1).tolist(),
                "no_step0": (m[:, :, 3] == 0).sum(1).tolist(),
            }
        result[tag] = info
    for large, small in (("w2", "s2"), ("w8", "s8")):
        assert np.array_equal(sam[large], sam[small])
    for tag in ("onset", "repair", "later"):
        assert np.array_equal(sam[tag][:, :, :3], sam["s2"][:, :, :3])
    assert np.array_equal(sam["onset"][:, :, :7], sam["repair"][:, :, :7])
    assert np.array_equal(sam["onset"][:, :, 7:], sam["s2"][:, :, 7:])
    for a, b in ((3, 5), (7, 9)):
        assert np.array_equal(
            sam["repair"][:, :, a:b].sum(2), sam["later"][:, :, a:b].sum(2)
        )
    assert (
        result["s2"]["main"]["step0"][0] == 40
        and result["s2"]["main"]["mixed_step0"][0] == 11
    )
    return result


def frozen(rows):
    out = {}
    for k, train, core in [
        ("train", True, True),
        ("test", False, True),
        ("all_train", True, False),
        ("all_test", False, False),
    ]:
        data = [
            q
            for q in rows
            if (q["split"] == "train") == train and (q["i"] is not None or not core)
        ]
        assert (
            len(data) == {"train": 19, "test": 13, "all_train": 34, "all_test": 24}[k]
        )
        out[k] = {"n": len(data), "sources": len({q["source"] for q in data})}
        for tag in TAGS:
            out[k][tag] = {
                m: mean([a[m] for q in data for a in q[tag]]) for m in data[0][tag][0]
            }
    return out


def alternatives(rows):
    result = {}
    for group in ("all", "object", "place", "both", "object_in_object_suite"):
        v = [
            q
            for q in rows
            if group == "all"
            or q["group"] == group
            or (
                group == "object_in_object_suite"
                and q["group"] == "object"
                and q["suite"] == "libero_object"
            )
        ]
        if not v:
            continue
        ids = [r["source"] for r in v]
        r = {"pairs": len(v), "sources": len(set(ids))}
        win = {}
        for tag in TAGS:
            x = np.array([q[tag] for q in v])
            assert x.shape == (len(v), 3, 4) and np.isfinite(x).all()
            assert not (x.mean(1) == 0).any()
            win[tag] = x.mean(1) > 0
            r[tag] = {
                "wins": win[tag].sum(0).tolist(),
                "by_seed": (x > 0).sum(0).tolist(),
            }
        r["contrasts"] = {}
        for left, right in CHECKS:
            r["contrasts"][left + "_vs_" + right] = [
                paired(win[left][:, i], win[right][:, i], ids) for i in range(4)
            ]
        result[group] = r
    assert result["object"]["pairs"] == 106 and result["object"]["s2"]["wins"] == [
        47,
        50,
        53,
        57,
    ]
    assert result["all"]["s2"]["wins"][:3] == [163, 179, 181]
    return result


def start(rows):
    out = {}
    for group, train in [("train", True), ("test", False)]:
        data = [r for r in rows if (r["i"] >= 100) == train]
        r = {
            "n": len(data),
            "xyz_max": number(max(q["xyz_mm"] for q in data)),
            "mae": med([q["mae"] for q in data]),
            "max_mae": number(max(q["mae"] for q in data)),
        }
        for j, k in enumerate(("stored_live", "stored_serial", "serial_live")):
            sub = [m for q in data for m in q["matched"][j]]
            r[k] = {
                "equal_after_fp16": sum(z["fp16"] for z in sub),
                "last": med([z["last"] for z in sub]),
                "visual": med([z["visual"] for z in sub]),
            }
        live = {}
        for tag in TAGS:
            a = np.array([q[tag] for q in data])
            assert a.shape == (len(data), 3, 2, 2, 3)
            x, y, z = (a[:, :, 1, 1, k].mean(1) for k in range(3))
            live[tag] = y
            r[tag] = {
                "all_stored": mean(a[:, :, 0, 0, 0]),
                "live_with_stored": mean(x),
                "all_live": mean(y),
                "live_with_serial": mean(z),
                "by_seed": a[:, :, 1, 1, 1].mean(0).round(7).tolist(),
                "stored_minus_serial": interval(x - z),
                "serial_minus_live": interval(z - y),
            }
        r["contrasts"] = {
            left + "_vs_" + right: paired(live[left], live[right], binary=False)
            for left, right in CHECKS
        }
        out[group] = r
    return out


def one(r):
    a = r["go"]
    b = r["stay"]
    assert r["stay"]["steps"] == 60 and r["go"]["steps"] == 140
    assert a["success"] == (
        a["first"]["outcome"] == "out" and a["second"]["outcome"] == "in"
    )
    assert b["success"] == (b["first"]["outcome"] == "in")
    hits = a["contact_ms"]
    lift = a["contact_off_floor_ms"]
    assert lift[0] <= hits[0]
    return {
        "first_out": a["first"]["outcome"] == "out",
        "first_in": a["first"]["outcome"] == "in",
        "undecided": a["first"]["outcome"] == "other",
        "second_touch": hits[0] > 0,
        "second_lift": lift[0] > 0,
        "second_in": a["second"]["outcome"] == "in",
        "success": a["success"],
        "maintain": b["success"],
        "open_in_1s": bool(a["switches"] and a["switches"][0] < 10),
        "close_again": len(a["switches"]) >= 2,
        "touch_after_release": bool(hits[0] and hits[-1] > a["held_last_ms"]),
        "meets_both_branches": bool(a["success"] and b["success"]),
    }


def physical(rows):
    out = {}
    for key, which in (
        ("train", {"train"}),
        ("test", {"test", "novel"}),
        ("same_task", {"test"}),
        ("held_task", {"novel"}),
    ):
        samples = [r for r in rows if r["split"] in which]
        n = len(samples)
        assert len({r["source"] for r in samples}) == n
        r = {
            "cases": n,
            "demo_separation_mm": med([x["demo_mm"] for x in samples]),
            "replayed": [
                sum(x["replay"][b]["success"] for x in samples) for b in range(2)
            ],
        }
        assert r["replayed"] == [n, n]
        signs = {}
        for tag in TAGS:
            s = [x["treatment"][tag] for x in samples]
            vals = [one(x) for x in s]
            signs[tag] = {k: [int(x[k]) for x in vals] for k in vals[0]}
            m = {k: sum(t) for k, t in signs[tag].items()}
            assert m["first_out"] + m["first_in"] + m["undecided"] == n
            m.update(
                mm=med([x["mm"] for x in s]),
                direction_1s=med([x["alignment"] for x in s]),
                first_out_95=wilson(m["first_out"], n),
                success_95=wilson(m["success"], n),
                closest_mm=med([x["go"]["closest_mm"] for x in s]),
                success_ids=[
                    q["i"] for q, v in zip(samples, vals, strict=True) if v["success"]
                ],
                first_out_ids=[
                    q["i"] for q, v in zip(samples, vals, strict=True) if v["first_out"]
                ],
            )
            r[tag] = m
        r["contrasts"] = {
            a + "_vs_" + b: {
                k: paired(signs[a][k], signs[b][k])
                for k in ("first_out", "maintain", "second_touch", "success")
            }
            for a, b in CHECKS
        }
        r["assisted"] = {}
        for tag in ("s2", "repair"):
            s = [[x["assisted"][tag][stage] for x in samples] for stage in STAGES]
            info = {}
            for stage, q in zip(STAGES, s, strict=True):
                info[stage] = {
                    **{
                        k: sum(int(z["handoff"][k]) for z in q) for k in q[0]["handoff"]
                    },
                    "n": n,
                    "median_ms": med([100 * z["forced"] for z in q]),
                    "success": sum(z["success"] for z in q),
                    "success_ids": [
                        x["i"] for x, z in zip(samples, q, strict=True) if z["success"]
                    ],
                    "second_in": sum(z["second"]["outcome"] == "in" for z in q),
                    "closest_mm": med([z["closest_mm"] for z in q]),
                }
            for j in (1, 2):
                info[STAGES[j] + "_minus_" + STAGES[j - 1]] = paired(
                    [q["success"] for q in s[j]], [q["success"] for q in s[j - 1]]
                )
            r["assisted"][tag] = info
        out[key] = r
    return out


def contacts(rows):
    out = {}
    for part, train_group in (("train", True), ("test", False)):
        items = [q for q in rows if (q["split"] == "train") == train_group]
        out[part] = {}
        for tag in ("s2", "repair"):
            out[part][tag] = group = {}
            for t in ("self", *STAGES):
                v = [r["motion"][tag][t] for r in items]
                error = np.array([r["after_ms"] for r in v])
                grip = np.array([r["grip"] for r in v])
                assert error.shape == (len(v), 3) and grip.shape == (len(v), 5)
                group[t] = summary = {
                    "n": len(items),
                    "median_error_mm": np.median(error, 0).round(4).tolist(),
                    "first_closed": int(grip[:, 0].sum()),
                    "close_by_500ms": int(grip.any(1).sum()),
                }
                if t in ("self", "drop"):
                    labels = Counter()
                    for item, r in zip(items, v, strict=True):
                        hit = bool(r["intended_times"])
                        other = bool(r["other_times"])
                        if t == "self":
                            assert hit == bool(
                                item["treatment"][tag]["go"]["contact_ms"][0]
                            )
                        else:
                            assert (
                                hit
                                == item["assisted"][tag][t]["handoff"]["self_contact"]
                            )
                        labels[
                            "both"
                            if hit and other
                            else "goal"
                            if hit
                            else "other"
                            if other
                            else "none"
                        ] += 1
                    summary["contacts"] = {
                        k: labels[k] for k in ("goal", "other", "both", "none")
                    }
    return out


def clock_summary(d, stride=1):
    v = np.concatenate([x["input_to_send_us"] for x in d]) / 1e3
    e = np.concatenate([x["prepared_to_send_us"] for x in d]) / 1e3
    duration = [x["wall_seconds"] for x in d]
    assert (v >= e).all() and (e >= 0).all() and len(v) == sum(x["steps"] for x in d)
    refresh = np.concatenate([np.arange(x["steps"]) % stride == 0 for x in d])
    return {
        "n": len(d),
        "frames": len(v),
        "median": med(v),
        "p95": pct(v, 0.95),
        "p99": pct(v, 0.99),
        "after_feature_median": med(e),
        "after_feature_p95": pct(e, 0.95),
        "after_feature_p99": pct(e, 0.99),
        "through_features_ms": [pct(v - e, q) for q in (0.5, 0.95, 0.99)],
        "visual_calls": int(refresh.sum()),
        "new_image_ms": [pct(v[refresh], q) for q in (0.5, 0.95, 0.99)],
        "reuse_ms": [pct(v[~refresh], q) for q in (0.5, 0.95, 0.99)]
        if stride > 1
        else None,
        "wall_median": med(duration),
        "wall_mean": mean(duration),
        "wall_p95": pct(duration, 0.95),
        "wall_sum": number(sum(duration)),
        "over100ms": int((v > 100).sum()),
    }


def timing(rows):
    out = {}
    for tag in (*TAGS, "pooled"):
        runs = [
            r["treatment"][k] for r in rows for k in TAGS if tag == "pooled" or tag == k
        ]
        q = {}
        for which in ("go", "stay"):
            d = [x[which] for x in runs]
            q[which] = clock_summary(d)
        out[tag] = q
    return out


def name_stats(d):
    rows = [dict(q) for q in d["items"]]
    assert len(d["language"]) == len(rows)
    for r, q in zip(rows, d["language"], strict=True):
        for k in ("uniform", "original"):
            assert len(q[k]) == 3 and all(len(z) == 3 for z in q[k])
            assert all(v in range(4) for z in q[k] for v in z)
            assert all(
                not flag or val == 0 for flag, val in zip(r[k], q[k][0], strict=True)
            )
        r["answers"] = q
    arms = ("base", "one", "three", "shuffled", "category", "xy", "swapped")
    assert len(rows) == 30
    result = {
        "identical_to_stored": int(np.sum([r["same_as_saved"] for r in rows])),
        "readouts": 540,
        "distinct_conditions": 180,
        "new_training": d["fitting"],
        "hints": d["hint"],
    }
    for train, n, same in ((True, 8, 16), (False, 22, 48)):
        part = [r for r in rows if r["train"] == train]
        assert len(part) == n and all(r["source_type"] != "dev" for r in part)
        keep = np.array([r["same_place"] for r in part])
        assert keep.shape == (n, 3) and keep.sum() == same
        result["train" if train else "test"] = study = {
            "sources": n,
            "offset_min": min(r["offset"] for r in part),
            "offset_max": max(r["offset"] for r in part),
        }
        for j, form in enumerate(("uniform", "original")):
            language = np.array([r[form] for r in part])
            assert language.shape == (n, 3)
            raw = np.array([r["answers"][form] for r in part])
            first_names = {}
            for ix, name in enumerate(("after_return", "target", "latest")):
                scores = raw[:, ix]
                first_names[name] = {
                    "new_old_else_unread": np.bincount(
                        scores.ravel(), minlength=4
                    ).tolist(),
                    "complete_triples": int((scores == 0).all(1).sum()),
                    "correct_rate_95": interval((scores == 0).mean(1)),
                }
            first_names["latest_minus_after_return"] = paired(
                (raw[:, 2] == 0).ravel(),
                (raw[:, 0] == 0).ravel(),
                np.arange(n).repeat(3),
            )
            study[form] = summary = {
                "mentions": 3 * n,
                "named": int(language.sum()),
                "all_three": int(language.all(1).sum()),
                "first_name": first_names,
            }
            masks = {"object": keep, "all": np.ones_like(keep)}
            if not train:
                possible = [k for r in rows if r["train"] for k in r["combination"]]
                seen = np.isin([r["combination"] for r in part], possible)
                masks.update(seen=keep & seen, unseen=keep & ~seen)
                masks["both_categories_trained"] = keep & np.array(
                    [q["known_categories"] for q in part]
                )
                assert masks["seen"].sum() == 21 and masks["unseen"].sum() == 27
            for k, mask in masks.items():
                clusters = np.where(mask)[0]
                summary[k] = settings = {
                    "pairs": len(clusters),
                    "sources": len(set(clusters)),
                }
                for ix, window in enumerate(("first", "ten")):
                    settings[window] = table = {}
                    win = {}
                    for arm in arms:
                        a = np.array([r["scores_" + arm] for r in part])
                        assert a.shape == (n, 3, 2, 3, 2, 5)
                        # index observations and pair, retaining all three fitted seeds
                        x = a[:, :, j, :, ix].transpose(0, 2, 1, 3)[mask]
                        true, swap, goal, pred, err = np.moveaxis(x, -1, 0)
                        assert (goal > 0).all() and np.allclose(goal, goal[:, :1])
                        assert (
                            np.max(abs(2 * (swap - true) - (goal + pred - err)))
                            < 1.0e-10
                        )
                        gap = swap - true
                        wins = lambda y: (y > 0) + 0.5 * (y == 0)
                        win[arm] = wins(gap.mean(1))
                        table[arm] = {
                            "wins": float(win[arm].sum()),
                            "by_seed": wins(gap).sum(0).tolist(),
                            "ties": int(np.sum(gap.mean(1) == 0)),
                            "rate_and_95": interval(win[arm], clusters),
                            "error": mean(true),
                            "swapped_error": mean(swap),
                            "relative_error_reduction": number(
                                1 - err.mean() / goal.mean()
                            ),
                            "rms_predicted": number(np.sqrt(pred.mean())),
                            "rms_demonstrated": number(np.sqrt(goal.mean())),
                        }
                    table["three_minus"] = {
                        k: paired(win["three"], win[k], clusters)
                        for k in ("base", "one", "shuffled")
                    }
                    table["xy_minus"] = {
                        k: paired(win["xy"], win[k], clusters)
                        for k in ("three", "category", "swapped")
                    }
                    table["category_minus_three"] = paired(
                        win["category"], win["three"], clusters
                    )
    return result


def color_stats(d):
    samples = d["lighting"]["rows"]
    assert [q["i"] for q in samples] == [q["i"] for q in d["cases"]]
    assert all(q["linear"]["mae"] < q["before"]["mae"] for q in samples)
    result = {
        "mujoco": d["lighting"]["mujoco"],
        "n": len(samples),
        "identical_first_second_replays": len(samples),
    }
    for which in ("before", "linear"):
        result[which] = {
            k: med([r[which][k] for r in samples])
            for k in ("mae", "external", "wrist", "exact")
        }
        result[which]["min_max_mae"] = [
            number(op(r[which]["mae"] for r in samples)) for op in (min, max)
        ]
    tests = ("s2fast", "w8fast", "repairfast", "s2slow", "repairslow")
    result["timing"] = {
        speed: {
            b: clock_summary(
                [q[tag + speed][b] for q in samples for tag in ("s2", "repair")], stride
            )
            for b in ("go", "stay")
        }
        for speed, stride in (("fast", 1), ("slow", 10))
    }
    for part, tr in (("train", True), ("test", False)):
        idx = [i for i, r in enumerate(samples) if r["train"] == tr]
        sel = [samples[i] for i in idx]
        similarity = np.array([q["similarity"] for q in sel])
        result[part] = table = {
            "n": len(sel),
            "serial_vs_linear": {
                "last": med(similarity[..., 0]),
                "visual": med(similarity[..., 1]),
            },
        }
        for k in tests:
            base = k[:-4]
            against = base if k.endswith("fast") else base + "fast"
            a = [q[k] for q in sel]
            if k.endswith("fast"):
                b = [d["cases"][i]["treatment"][base] for i in idx]
                initial = [d["start"][i][base][0][1][1][1] for i in idx]
            else:
                b = [q[against] for q in sel]
                initial = [q["first"] for q in b]
                assert np.array_equal(initial, [q["first"] for q in a])
            vals, refs = ([one(r) for r in group] for group in (a, b))
            pairs = {
                z: paired([u[z] for u in vals], [v[z] for v in refs])
                for z in ("first_out", "maintain", "second_touch", "success")
            }
            table[k] = {
                **{p: sum(int(r[p]) for r in vals) for p in vals[0]},
                "mm": med([r["mm"] for r in a]),
                "alignment": med([r["alignment"] for r in a]),
                "first": mean([r["first"] for r in a]),
                "prior_first": mean(initial),
                "success_ids": [q["i"] for q in sel if q[k]["go"]["success"]],
                "against": against,
                "paired": pairs,
            }
    return result


def spatial(d, items):
    imgs = d["images"]
    assert len(imgs) == 30
    assert len(d["reference"]) == 30 and all(len(r) == 3 for r in d["reference"])
    traces = [q for r in d["reference"] for q in r]
    assert all(q["first_only"] and q["new_only"] and q["original_goal"] for q in traces)
    answer = d["pairs"]
    assert len(answer) == 64 and len({(v["i"], v["slot"]) for v in answer}) == 64
    pos = {}
    for v in answer:
        q = items[v["i"]]
        linked = ((0, 1), (0, 2), (1, 2))[v["slot"]]
        assert all(d["reference"][v["i"]][t]["basket"] for t in linked)
        assert q["same_place"][v["slot"]] and q["train"] == v["train"]
        assert v["gap"] > 0
        key = q["combination"][v["slot"]]
        neg = int(v["lex_first_before"])
        if v["train"]:
            pos.setdefault((key, v["axis"]), []).append(neg)
    matched = 0
    right = 0
    tied = 0
    for v in answer:
        if v["train"]:
            continue
        key = items[v["i"]]["combination"][v["slot"]]
        if (key, v["axis"]) not in pos:
            continue
        found = pos[key, v["axis"]]
        matched += 1
        if np.mean(found) == 0.5:
            tied += 1
        elif (np.mean(found) > 0.5) == v["lex_first_before"]:
            right += 1
    results = {
        "same_combination_and_axis": matched,
        "agree_with_training_majority": right,
        "tied_training": tied,
        "training_keys": len(pos),
        "training_keys_disagree": sum(len(set(r)) > 1 for r in pos.values()),
        "render_mae": [med([z["mae"] for z in imgs]), max(z["mae"] for z in imgs)],
        "max_motion_mm": max(z["drift_mm"] for z in imgs),
        "minimum_rise_in_demos_mm": min(z["min_lift_mm"] for z in imgs),
        "age_ticks": sorted({z["age"] for z in imgs}),
        "total_answers": 24 * len(answer),
        "expert_goals": {k: sum(r[k] for r in traces) for k in traces[0]},
        "basket_end_stable": sum(r["basket"] and r["end_region"] for r in traces),
    }
    for train, group in ((True, "train"), (False, "test")):
        rows = [v for v in answer if v["train"] == train]
        n = len(rows)
        assert n == (16 if train else 48)
        labels = [v["i"] for v in rows]
        visible = np.asarray([v["vis"] >= 20 for v in rows])
        results[group] = r = {
            "pairs": n,
            "sources": len(set(labels)),
            "horizontal": sum(v["axis"] == 0 for v in rows),
            "gap_min_px": min(v["gap"] for v in rows),
            "gap_med_px": med([v["gap"] for v in rows]),
            "min_pixels": min(v["vis"] for v in rows),
            "both_visible": sum(v["vis"] > 0 for v in rows),
            "both_at_least_20px": int(visible.sum()),
        }
        for form_idx, form in enumerate(("uniform", "original")):
            r[form] = q = {}
            win = {}
            for task in ("name", "locate", "explicit"):
                z = np.asarray([v[form][task] for v in rows])
                assert z.shape == (n, 4, 3) and np.isfinite(z).all()
                delta, picked, mass = np.moveaxis(z, -1, 0)
                assert (
                    np.isin(picked, [-1, 0, 1]).all()
                    and (mass >= 0).all()
                    and (mass <= 1.001).all()
                )
                strict = (delta > 0).all(axis=1)
                win[task] = strict
                two = delta.reshape(n, 2, 2)
                # The correct label flips between targets, for either fixed option order.
                changed = two[:, 0, :] * two[:, 1, :] > 0
                same = two[:, 0, :] * two[:, 1, :] < 0
                axis = np.array([v["axis"] for v in rows])
                q[task] = {
                    "compared_at_same_order": 2 * n,
                    "changed_on_new_target": int(changed.sum()),
                    "unchanged_on_new_target": int(same.sum()),
                    "both_correct_at_same_order": int((two > 0).all(1).sum()),
                    "by_axis": [
                        {
                            "pairs": int((axis == a).sum()),
                            "correct": int((two[axis == a] > 0).sum()),
                            "strict": int(strict[axis == a].sum()),
                        }
                        for a in (0, 1)
                    ],
                    "all_correct": int(strict.sum()),
                    "all_correct_at_least_20px": int(np.sum(strict & visible)),
                    "cluster_rate_95": interval(strict, labels),
                    "total": 4 * n,
                    "correct": int((delta > 0).sum()),
                    "tie": int((delta == 0).sum()),
                    "first_token_was_option": int((picked >= 0).sum()),
                    "first_token_correct": int((picked == 1).sum()),
                    "first_token_all_four": int((picked == 1).all(1).sum()),
                    "median_option_mass": med(mass),
                    "correct_both_orders": int(
                        (delta > 0).reshape(n, 2, 2).all(2).sum()
                    ),
                    "strict_and_name": int(np.sum(strict & win["name"])),
                    "order_averaged_both": int(
                        (delta.reshape(n, 2, 2).mean(-1) > 0).all(1).sum()
                    ),
                }
            for left, right in (("explicit", "locate"), ("name", "locate")):
                q[left + "_minus_" + right] = paired(win[left], win[right], labels)
            q["coincide"] = {}
            for arm in ("base", "three", "xy"):
                errors = np.asarray([items[v["i"]]["scores_" + arm] for v in rows])
                scores = errors[
                    np.arange(n), :, form_idx, [v["slot"] for v in rows], 1, :2
                ]
                assert scores.shape == (n, 3, 2)
                m = scores.mean(1)
                action = m[:, 1] > m[:, 0]
                q["coincide"][arm] = {
                    key: int(np.sum(action & win[key])) for key in win
                }
                q["coincide"][arm]["action_only_score"] = int(action.sum())
    return results


def carrying(data, rows):
    assert [z["i"] for z in data] == [r["i"] for r in rows] and len(rows) == 32
    compare = [
        ("repair", "s2"),
        ("onset", "s2"),
        ("repair", "onset"),
        ("repair", "later"),
    ]
    for tag in ("s2", "repair"):
        compare.extend(
            [(tag + "target", tag), (tag + "old", tag), (tag + "target", tag + "old")]
        )
    out = {}
    for tr, part in ((True, "train"), (False, "test")):
        batch = []
        for x, v in zip(rows, data, strict=True):
            if (x["split"] == "train") != tr:
                continue
            subs = {t: x["assisted"][t]["carry"] for t in ("s2", "repair")}
            subs.update({k: w for k, w in v.items() if k != "i"})
            assert len(subs) == 8
            for a in subs.values():
                assert (
                    a["forced"] == subs["s2"]["forced"]
                    and a["handoff"]["second_held"]
                    and not a["handoff"]["second_floor"]
                )
                assert a["success"] == (
                    a["first"]["outcome"] == "out" and a["second"]["outcome"] == "in"
                )
            batch.append(subs)
        out[part] = r = {"n": len(batch)}
        wins = {}
        for arm in batch[0]:
            records = [x[arm] for x in batch]
            wins[arm] = [q["success"] for q in records]
            r[arm] = {
                "success": sum(wins[arm]),
                "second_in": sum(q["second"]["outcome"] == "in" for q in records),
                "second_out": sum(q["second"]["outcome"] == "out" for q in records),
                "first_out": sum(q["first"]["outcome"] == "out" for q in records),
                "release_in_1s": sum(
                    any(
                        q["forced"] <= t < q["forced"] + 10 and j % 2 == 0
                        for j, t in enumerate(q["switches"])
                    )
                    for q in records
                ),
            }
        r["contrasts"] = {a + "_vs_" + b: paired(wins[a], wins[b]) for a, b in compare}
    return out


def return_distances(cases, lighting):
    out = {}
    for tr, group in ((True, "train"), (False, "test")):
        sub = [
            (a, b)
            for a, b in zip(cases, lighting["rows"], strict=True)
            if (a["split"] == "train") == tr
        ]
        r = out[group] = {
            "n": len(sub),
            "at_change_mm": med([x["at_change_mm"] for x, _ in sub]),
            "lowest_in_input_history_mm": min(x["min_pre_height_mm"] for x, _ in sub),
        }
        matched = [x["layout_gap_mm"] for x, _ in sub if x["same_pair_training"]]
        r["same_pair_in_training"] = len(matched)
        r["max_layout_gap_mm"] = np.max(matched, axis=0).tolist()
        for tag in (
            "demo",
            *TAGS,
            "s2fast",
            "w8fast",
            "repairfast",
            "s2slow",
            "repairslow",
        ):
            rows = [
                x["replay"][1]
                if tag == "demo"
                else (x["treatment"] if tag in TAGS else y)[tag]["go"]
                for x, y in sub
            ]
            lands = [x for x in rows if x["first"]["outcome"] == "out"]
            r[tag] = {
                "all_end_median_mm": med([x["gap_mm"] for x in rows]),
                "on_floor": len(lands),
                "on_floor_within_20_50_100mm": [
                    sum(x["gap_mm"] <= distance for x in lands)
                    for distance in (20, 50, 100)
                ],
                "on_floor_median_mm": med([x["gap_mm"] for x in lands])
                if lands
                else None,
                "height_at_last_contact_mm": med([x["height_mm"] for x in lands])
                if lands
                else None,
            }
    return out


def open_loop(cases, trace):
    tags = ("s2", "w8", "repair")
    parts = ("all", "arm", "xyz", "rot", "grip")
    expected = {"label_stay", "label_go"} | {
        f"{tag}_{part}" for tag in tags for part in parts
    }
    assert len(trace) == len(cases) == 32
    assert [r["i"] for r in trace] == [r["i"] for r in cases]
    out = {"seed": 20261219, "noise_draw": 18031, "n_tracks": 32 * len(expected)}
    for row, details in zip(cases, trace, strict=True):
        assert set(details) == expected | {"i"}
        for key in sorted(expected):
            d = details[key]
            stay = key == "label_stay"
            ref = row["replay"][0 if stay else 1]
            assert d["steps"] == ref["steps"] and ref["success"]
            assert d["success"] == (
                d["first"] == "in"
                if stay
                else d["first"] == "out" and d["second"] == "in"
            )
            assert not d["raised"] or d["hit"]
            if key.startswith("label_"):
                assert d["grip_disagrees"] == d["rms_label_xyz"] == 0
                assert d["rms_cmd_xyz"] > 0
            if key.endswith(("_arm", "_xyz", "_rot")):
                assert d["grip_disagrees"] == 0
            if key.endswith(("_grip", "_rot")):
                assert d["rms_cmd_xyz"] == 0
        for tag in tags:
            assert (
                details[tag + "_all"]["grip_disagrees"]
                == details[tag + "_grip"]["grip_disagrees"]
            )
            for part in ("arm", "xyz"):
                assert (
                    details[tag + "_all"]["rms_label_xyz"]
                    == details[tag + "_" + part]["rms_label_xyz"]
                )
    for tr, group in ((True, "train"), (False, "test")):
        subset = [
            d
            for x, d in zip(cases, trace, strict=True)
            if (x["split"] == "train") == tr
        ]
        r = out[group] = {"n": len(subset)}
        for k in sorted(expected):
            records = [x[k] for x in subset]
            r[k] = {
                "success": sum(x["success"] for x in records),
                "hit": sum(x["hit"] for x in records),
                "raised": sum(x["raised"] for x in records),
                "near_50": sum(
                    x["first"] == "out" and x["end_gap_mm"] <= 50 for x in records
                ),
                "grip_exact": sum(x["grip_disagrees"] == 0 for x in records),
                "median": {
                    measure: med([x[measure] for x in records])
                    for measure in (
                        "at_second_mm",
                        "at_close_mm",
                        "max_mm",
                        "grip_disagrees",
                        "rms_cmd_xyz",
                        "rms_label_xyz",
                        "end_gap_mm",
                    )
                    if records[0][measure] is not None
                },
            }
        r["contrasts"] = {}
        for tag in tags:
            for part in ("grip", "rot", "arm"):
                r["contrasts"][tag + "_" + part + "_vs_xyz"] = paired(
                    [x[tag + "_" + part]["success"] for x in subset],
                    [x[tag + "_xyz"]["success"] for x in subset],
                )
    return out


def focused(dataset):
    extra = dataset["focus"]
    original = dataset["lighting"]["rows"]
    assert len(extra["cases"]) == len(original) == 32
    ids = {r["i"] for r in original if r["train"]}
    assert len(ids) == 19
    assert [q["i"] for q in extra["cases"]] == [q["i"] for q in original]
    result = {"training": {}}
    for tag, n in (("only2", 2000), ("only8", 8000)):
        rec = [r for r in extra["training"] if r["model"] == tag]
        assert [x["seed"] for x in rec] == [20261219, 20261220, 20261221]
        assert all(
            x["updates"] == n and {v["i"] for v in x["exposure"]} == ids for x in rec
        )
        matrix = np.array([[q["counts"] for q in x["exposure"]] for x in rec])
        assert matrix.shape == (3, 19, 5) and np.all(
            matrix[:, :, :3].sum((1, 2)) == n * 128
        )
        assert (matrix[:, :, 3] >= matrix[:, :, 4]).all()
        result["training"][tag] = {
            "dev": mean([v["dev"] for v in rec]),
            "per_seed_counts": matrix.sum(1).tolist(),
            "seconds": [r["seconds"] for r in rec],
            "peak_mib": max(v["peak_mib"] for v in rec),
        }
    for train, part in ((True, "train"), (False, "test")):
        batch = [
            {**y, "s2": x["s2slow"]}
            for x, y in zip(original, extra["cases"], strict=True)
            if x["train"] == train
        ]
        r = result[part] = {"n": len(batch)}
        scores = {}
        for tag in ("s2", "only2", "s8", "only8"):
            group = [x[tag] for x in batch]
            values = [one(x) for x in group]
            for st, u in zip(group, values, strict=True):
                u["within50"] = u["first_out"] and st["go"]["gap_mm"] <= 50
                u["both_and_within50"] = u["success"] and u["within50"]
            r[tag] = {k: sum(int(x[k]) for x in values) for k in values[0]}
            r[tag]["both_ids"] = [
                x["i"] for x, q in zip(batch, values, strict=True) if q["success"]
            ]
            r[tag]["timing"] = clock_summary([q["go"] for q in group], 10)
            scores[tag] = values
        r["contrasts"] = {
            a + "_vs_" + b: {
                k: paired([v[k] for v in scores[a]], [v[k] for v in scores[b]])
                for k in ("success", "within50", "second_touch", "maintain")
            }
            for a, b in (("only2", "s2"), ("only8", "s8"), ("only8", "only2"))
        }
    return result


def approach(cases, items):
    assert len(items) == len(cases) == 32
    paired_rows = []
    for row, x in zip(cases, items, strict=True):
        assert x["i"] == row["i"] and x["gap"]["reach"] == 0
        assist = row["assisted"]["s2"]
        s, e = assist["drop"]["forced"], assist["reach"]["forced"]
        assert s < e and assist["drop"]["handoff"]["first_floor"]
        all_arms = {"drop": assist["drop"], "reach": assist["reach"]}
        for k in ("xyz", "other"):
            d = x[k]
            assert d["partial"] == k and (d["full_steps"], d["forced"]) == (s, e)
            all_arms[k] = d
        for k, d in all_arms.items():
            assert d["success"] == (
                d["first"]["outcome"] == "out" and d["second"]["outcome"] == "in"
            )
            assert d["steps"] == 140
            if k in ("xyz", "other"):
                assert d["forced_error_mm"] == assist["drop"]["forced_error_mm"]
        paired_rows.append((row["split"], x, all_arms, e - s))
    out = {}
    for tr, part in ((True, "train"), (False, "test")):
        rows = [q for q in paired_rows if (q[0] == "train") == tr]
        wins = {}
        r = out[part] = {
            "n": len(rows),
            "ticks": [f(q[3] for q in rows) for f in (min, max)],
        }
        for k in ("drop", "xyz", "other", "reach"):
            records = [u[2][k] for u in rows]
            success = [a["success"] for a in records]
            wins[k] = success
            r[k] = {
                "success": sum(success),
                "touch": sum(a["contact_ms"][0] > 0 for a in records),
                "lift": sum(a["contact_off_floor_ms"][0] > 0 for a in records),
                "close_at_demo": sum(x[1]["hold"][k] for x in rows),
                "median_gap_mm": med([x[1]["gap"][k] for x in rows]),
                "within20": sum(x[1]["gap"][k] <= 20 for x in rows),
            }
        r["contrasts"] = {
            a + "_vs_" + b: paired(wins[a], wins[b])
            for a, b in (
                ("xyz", "drop"),
                ("other", "drop"),
                ("xyz", "other"),
                ("reach", "other"),
                ("reach", "xyz"),
                ("reach", "drop"),
            )
        }
    return out


def schedules(cases, trace, data):
    tags = ("s2", "only2", "s8", "only8", "w8", "repair")
    assert len(cases) == len(trace) == len(data) == 32
    keys = ("roll", "first", "block")
    for c, t, v in zip(cases, trace, data, strict=True):
        assert c["i"] == t["i"] == v["i"]
        assert set(v) == {"i", *tags}
        for k in tags:
            values = v[k]
            assert set(values) == set(keys)
            assert values["first"]["rms_first"] == values["block"]["rms_first"]
            for z in values.values():
                assert z["steps"] == c["replay"][1]["steps"]
                assert (z["first"] == "out" and z["second"] == "in") == z["success"]
                assert not z["raised"] or z["hit"]
            if k in ("s2", "w8", "repair"):
                assert {
                    x: y for x, y in values["roll"].items() if x != "rms_first"
                } == t[k + "_all"]
    out = {"comparisons": 32 * 3 * 6, "reused": 32 * 3}
    for train, part in ((True, "train"), (False, "test")):
        group = [
            v
            for c, v in zip(cases, data, strict=True)
            if (c["split"] == "train") == train
        ]
        r = out[part] = {"n": len(group)}
        for tag in tags:
            dest = r[tag] = {}
            for key in keys:
                obs = [v[tag][key] for v in group]
                dest[key] = {
                    **{x: sum(z[x] for z in obs) for x in ("success", "hit", "raised")},
                    "both_and_within50": sum(
                        z["success"] and z["end_gap_mm"] <= 50 for z in obs
                    ),
                    "medians": {
                        x: med([z[x] for z in obs])
                        for x in (
                            "rms_first",
                            "rms_label_xyz",
                            "rms_cmd_xyz",
                            "grip_disagrees",
                            "at_second_mm",
                            "at_close_mm",
                            "end_gap_mm",
                        )
                    },
                }
            dest["contrasts"] = {
                other + "_vs_roll": paired(
                    [x[tag][other]["success"] for x in group],
                    [x[tag]["roll"]["success"] for x in group],
                )
                for other in ("first", "block")
            }
        r["data_contrast"] = {
            mode + str(steps): paired(
                [x["only" + str(steps)][mode]["success"] for x in group],
                [x["s" + str(steps)][mode]["success"] for x in group],
            )
            for mode in keys
            for steps in (2, 8)
        }
    return out


def replanned(data):
    tags = ("s2", "only2", "s8", "only8")
    groups = {False: [], True: []}
    for a, b, c in zip(
        data["lighting"]["rows"], data["focus"]["cases"], data["replan"], strict=True
    ):
        assert a["i"] == b["i"] == c["i"]
        batch = {"i": a["i"]}
        for tag in tags:
            assert set(c[tag]) == {"first", "block"}
            batch[tag] = {"roll": a["s2slow"] if tag == "s2" else b[tag], **c[tag]}
        groups[a["train"]].append(batch)
    out = {}
    for tr, part in ((True, "train"), (False, "test")):
        ids = groups[tr]
        n = len(ids)
        assert n == (19 if tr else 13)
        r = out[part] = {"n": n}
        for tag in tags:
            dest = r[tag] = {}
            totals = {}
            for mode in ("roll", "first", "block"):
                examples = [x[tag][mode] for x in ids]
                values = totals[mode] = [one(x) for x in examples]
                for x, y in zip(examples, values, strict=True):
                    y["within50"] = y["first_out"] and x["go"]["gap_mm"] <= 50
                    y["both_and_within50"] = y["success"] and y["within50"]
                dest[mode] = {k: sum(int(v[k]) for v in values) for k in values[0]}
                dest[mode]["both_ids"] = [
                    x["i"] for x, y in zip(ids, values, strict=True) if y["success"]
                ]
                dest[mode]["floor_within_20_50_100mm"] = [
                    sum(
                        v["first_out"] and x["go"]["gap_mm"] <= t
                        for v, x in zip(values, examples, strict=True)
                    )
                    for t in (20, 50, 100)
                ]
                dest[mode]["timing"] = clock_summary([x["go"] for x in examples], 10)
            dest["contrasts"] = {
                other + "_vs_roll": {
                    k: paired(
                        [x[k] for x in totals[other]], [x[k] for x in totals["roll"]]
                    )
                    for k in ("second_touch", "success", "maintain", "within50")
                }
                for other in ("first", "block")
            }
    return out


def feedback(cases, items, trimmed=True, cross=True):
    variants = ("demo", "command", "pose", "both", "initial", "prefix")
    pairs = [
        ("command", "demo"),
        ("pose", "demo"),
        ("both", "pose"),
        ("both", "command"),
        ("initial", "both"),
        ("prefix", "initial"),
        ("both", "demo"),
    ]
    if cross:
        variants += ("serial", "frame", "past", "pastserial")
        pairs.extend(
            [
                ("serial", "initial"),
                ("frame", "serial"),
                ("past", "initial"),
                ("pastserial", "past"),
                ("prefix", "pastserial"),
                ("pastserial", "serial"),
                ("prefix", "frame"),
            ]
        )
    if trimmed:
        variants += ("self",)
        pairs.extend([("self", "prefix"), ("self", "demo")])
    assert len(cases) == len(items) == 32
    for c, row in zip(cases, items, strict=True):
        assert c["i"] == row["i"]
        for tag in ("s8", "only8"):
            assert set(row[tag]) == set(variants)
            for v in row[tag].values():
                assert v["n"] == c["replay"][1]["steps"]
                assert v["success"] == (v["first"] == "out" and v["second"] == "in")
                assert not v["raised"] or v["touch"]
    out = {}
    for tr, part in ((True, "train"), (False, "test")):
        sub = [
            z
            for c, z in zip(cases, items, strict=True)
            if (c["split"] == "train") == tr
        ]
        r = out[part] = {"n": len(sub)}
        for tag in ("s8", "only8"):
            values = [z[tag] for z in sub]
            dest = r[tag] = {}
            for mode in variants:
                group = [v[mode] for v in values]
                dest[mode] = {
                    **{
                        k: sum(v[k] for v in group)
                        for k in ("success", "touch", "raised")
                    },
                    "first_out": sum(v["first"] == "out" for v in group),
                    "within50": sum(
                        v["first"] == "out" and v["gap_mm"] <= 50 for v in group
                    ),
                    "both_within50": sum(
                        v["success"] and v["gap_mm"] <= 50 for v in group
                    ),
                    "medians": {
                        k: med([v[k] for v in group])
                        for k in (
                            "gap_mm",
                            "at_close_mm",
                            "at_1s_mm",
                            "at_03s_mm",
                            "rms_cmd",
                        )
                    },
                }
            dest["contrasts"] = {
                a + "_vs_" + b: paired(
                    [q[a]["success"] for q in values], [q[b]["success"] for q in values]
                )
                for a, b in pairs
            }
    return out


def refresh(rows):
    extra = rows["refresh"]
    cases = rows["cases"]
    focus = rows["focus"]["cases"]
    tags = ("only8", "samepic", "rendered")
    out = {"training": {}}
    assert len(cases) == len(extra["cases"]) == len(focus) == 32
    ids = {c["i"] for c in cases if c["split"] == "train"}
    assert len(ids) == 19
    for tag in tags[1:]:
        h = extra["training"][tag]
        assert len(h["audit"]) == 19 and {x["i"] for x in h["audit"]} == ids
        runs = h["runs"]
        assert [v["seed"] for v in runs] == [20261219, 20261220, 20261221]
        out["training"][tag] = {
            "identical_of_38": sum(sum(y["identical"]) for y in h["audit"]),
            "counts": [[v["updated"], v["considered"]] for v in runs],
            "dev": mean([v["dev"] for v in runs]),
        }
    buckets = {True: [], False: []}
    for c, f, v in zip(cases, focus, extra["cases"], strict=True):
        assert c["i"] == f["i"] == v["i"]
        for tag in tags:
            for arm in ("stay", "go"):
                errors = v["errors"][tag][arm]
                assert len(errors) == 11 and min(errors) == errors[0] == 0
        buckets[c["split"] == "train"].append({**v, "only8": f["only8"]})
    for tr, part in ((True, "train"), (False, "test")):
        sub = buckets[tr]
        dest = out[part] = {"n": len(sub)}
        dist = {}
        total = {}
        for tag in tags:
            acts = [x[tag] for x in sub]
            values = total[tag] = [one(x) for x in acts]
            r = dest[tag] = {k: sum(int(x[k]) for x in values) for k in values[0]}
            r["floor_within_20_50_100mm"] = [
                sum(
                    v["first_out"] and x["go"]["gap_mm"] <= t
                    for x, v in zip(acts, values, strict=True)
                )
                for t in (20, 50, 100)
            ]
            r["both_within50"] = sum(
                v["success"] and x["go"]["gap_mm"] <= 50
                for x, v in zip(acts, values, strict=True)
            )
            r["both_ids"] = [
                v["i"] for v, q in zip(sub, values, strict=True) if q["success"]
            ]
            r["timing"] = clock_summary([x["go"] for x in acts], 10)
            for arm in ("stay", "go"):
                m = np.array([v["errors"][tag][arm] for v in sub])
                r[arm + "_hand_mm"] = np.median(m, axis=0).round(6).tolist()
                if arm == "go":
                    dist[tag] = m[:, -1]
                    r["hand_within_20mm"] = int((dist[tag] <= 20).sum())
        dest["contrasts"] = {}
        for a, b in (
            ("samepic", "only8"),
            ("rendered", "only8"),
            ("rendered", "samepic"),
        ):
            r = dest["contrasts"][a + "_vs_" + b] = {
                k: paired([x[k] for x in total[a]], [x[k] for x in total[b]])
                for k in ("success", "second_touch", "maintain")
            }
            r["closer_after_one_second"] = int((dist[a] < dist[b]).sum())
            r["ties"] = int((dist[a] == dist[b]).sum())
            r["mean_mm_left_minus_right_and_95"] = interval(dist[a] - dist[b])
    return out


def crossed(cases, grid):
    assert grid["seeds"] == [20261219, 20261220, 20261221]
    assert grid["weights"] == ["only8", "samepic", "rendered", "s8"]
    assert grid["sources"] == [
        "archive",
        "samepic",
        "rendered",
        "end_from_archive",
        "tiles_from_archive",
        "rounded",
    ]
    assert len(cases) == len(grid["rows"]) == 32
    out = {}
    for train, label in ((True, "train"), (False, "test")):
        rows = []
        for case, by_seed in zip(cases, grid["rows"], strict=True):
            assert by_seed["i"] == case["i"]
            if (case["split"] == "train") == train:
                rows.append(by_seed)
        n = len(rows)
        assert n == (19 if train else 13)
        dest = out[label] = {"n": n}
        for arm in ("go", "stay"):
            # One datum per independent demonstration. Seeds are repeated measures.
            x = np.stack([r[arm] for r in rows])
            assert x.shape == (n, 3, 4, 6) and np.isfinite(x).all() and x.min() >= 0
            centre = x.mean(axis=1)
            sub = x[:, :, :3, :3]
            match = np.eye(3, dtype=bool)
            same = sub[:, :, match].mean(axis=2)
            diff = sub[:, :, ~match].mean(axis=2)
            advantage = (diff - same).mean(axis=1)
            r = dest[arm] = {
                "mean_mm": centre.mean(axis=0).round(5).tolist(),
                "median_of_seed_means_mm": np.median(centre, axis=0).round(5).tolist(),
                "matched_mean": mean(same),
                "off_diagonal_mean": mean(diff),
                "matched_closer": int((advantage > 0).sum()),
                "off_minus_matched_mm_and_95": interval(advantage),
                "by_seed_mm": (diff - same).mean(axis=0).round(6).tolist(),
                "held_model": {},
            }
            for k, name in enumerate(grid["weights"]):
                vals = centre[:, k]
                tests = {}
                for o in (0, 1, 3, 4, 5):
                    saved = vals[:, 2] - vals[:, o]
                    tests[grid["sources"][o]] = {
                        "saves_vs_rendered_mm_and_95": interval(saved),
                        "closer": int((saved > 0).sum()),
                        "equal": int((saved == 0).sum()),
                    }
                r["held_model"][name] = tests
    return out


def route(rows):
    values = rows["route"]
    ids = {v["i"] for v in rows["cases"] if v["split"] == "train"}
    audit = values["audit"]
    assert len(audit) == 38 and {(v["i"], v["arm"]) for v in audit} == {
        (i, s) for i in ids for s in ("go", "stay")
    }
    out = {
        "training": {
            "post_fork_views": sum(len(v["identical"]) for v in audit),
            "unchanged": sum(sum(v["identical"]) for v in audit),
            "dev": mean([v["dev"] for v in values["checks"]]),
            "beyond_first": [v["beyond_first"] for v in values["checks"]],
        }
    }
    group = {"train": [], "test": []}
    for f, r, z in zip(
        rows["focus"]["cases"], rows["refresh"]["cases"], values["cases"], strict=True
    ):
        assert f["i"] == z["i"] == r["i"]
        assert ("diagnostic" in z) == (z["i"] in ids)
        group["train" if z["i"] in ids else "test"].append(
            {**z, "only8": f["only8"], "rendered": r["rendered"]}
        )
    for part, sub in group.items():
        r = out[part] = {"n": len(sub)}
        totals = {}
        for k in ("only8", "rendered", "fullview"):
            controls = [q[k] for q in sub]
            vals = totals[k] = [one(x) for x in controls]
            d = r[k] = {col: sum(v[col] for v in vals) for col in vals[0]}
            d["floor_within_20_50_100mm"] = [
                sum(
                    z["first_out"] and x["go"]["gap_mm"] <= t
                    for z, x in zip(vals, controls, strict=True)
                )
                for t in (20, 50, 100)
            ]
            d["both_within50"] = sum(
                z["success"] and x["go"]["gap_mm"] <= 50
                for z, x in zip(vals, controls, strict=True)
            )
            d["win_ids"] = [q["i"] for q in sub if q[k]["go"]["success"]]
            if k == "fullview":
                d["timing"] = clock_summary([x["go"] for x in controls], 10)
                d["hand_mm"] = (
                    np.median([x["go"]["start_errors_mm"] for x in controls], axis=0)
                    .round(6)
                    .tolist()
                )
        r["contrasts"] = {
            k: {
                col: paired(
                    [v[col] for v in totals["fullview"]], [v[col] for v in totals[k]]
                )
                for col in ("success", "second_touch", "maintain")
            }
            for k in ("only8", "rendered")
        }
    assert len(group["train"]) == 19 and len(group["test"]) == 13
    out["with_hint"] = {}
    for tag in ("rendered", "fullview"):
        rows2 = [q["diagnostic"][tag] for q in group["train"]]
        assert all(v["path"]["at_1s_mm"] == v["self"]["at_1s_mm"] for v in rows2)
        d = out["with_hint"][tag] = {}
        d["cosine_1s"] = (
            np.median([q["one_second_cosine"] for q in rows2], axis=0).round(6).tolist()
        )
        for mode in ("path", "self"):
            arm = [q[mode] for q in rows2]
            for v in arm:
                assert v["success"] == (v["first"] == "out" and v["second"] == "in")
                assert v["distance_each_second_mm"][1:3] == [
                    v["at_1s_mm"],
                    v["at_2s_mm"],
                ]
                assert len(v["distance_each_second_mm"]) == 1 + v["n"] // 10
            d[mode] = {
                "both_within50": sum(v["success"] and v["gap_mm"] <= 50 for v in arm),
                "on_floor_within50": sum(
                    v["first"] == "out" and v["gap_mm"] <= 50 for v in arm
                ),
                **{
                    key: sum(x[key] for x in arm)
                    for key in ("success", "touch", "raised")
                },
                "median": {
                    key: med([v[key] for v in arm])
                    for key in ("at_1s_mm", "at_2s_mm", "at_close_mm", "gap_mm")
                },
                "median_mm_0_to_11s": np.median(
                    [q["distance_each_second_mm"][:12] for q in arm], axis=0
                )
                .round(6)
                .tolist(),
            }
        d["path_vs_self"] = paired(
            [v["path"]["success"] for v in rows2], [v["self"]["success"] for v in rows2]
        )
    return out


def batch_comparison(cases, data):
    assert len(data) == 64 and {(r["i"], r["arm"]) for r in data} == {
        (v["i"], k) for v in cases for k in ("stay", "go")
    }
    train = {z["i"] for z in cases if z["split"] == "train"}
    out = {"split_retries": sum(sum(q["retries"]) for q in data)}
    for label, sub in (
        ("all", data),
        ("train", [q for q in data if q["i"] in train]),
        ("test", [q for q in data if q["i"] not in train]),
    ):
        d = out[label] = {"n": len(sub)}
        for key in sub[0]["check"]:
            x = np.array([v["check"][key] for v in sub])
            assert (
                x.shape == (len(sub), 4)
                and np.isfinite(x).all()
                and abs(x).max() <= 1.000001
            )
            d[key] = {
                "equal": int(x[:, 0].sum()),
                "fp16_equal": int(x[:, 1].sum()),
                "end": med(x[:, 2]),
                "areas": med(x[:, 3]),
            }
        group = [q["archive_matches"] for q in sub]
        d["archive"] = {
            "any": sum(bool(v) for v in group),
            "solo": sum("solo" in v for v in group),
            "pair": sum("pair0" in v or "pair1" in v for v in group),
            "three": sum(
                any(k in v for k in ("first", "middle", "last")) for v in group
            ),
            "only_in_batch": sum(bool(v) and "solo" not in v for v in group),
            "matches": dict(Counter("+".join(v) or "none" for v in group)),
        }
    return out


def affected(cases, data, cross):
    assert len(cases) == len(data) == len(cross["rows"]) == 32
    for v, z, r in zip(cases, data, cross["rows"], strict=True):
        assert v["i"] == z["i"] == r["i"]
        for b in ("go", "stay"):
            errors = np.array(z[b]["errors"])
            delta = np.array(z[b]["between"])
            assert errors.shape == delta.shape == (3, 4, 4)
            assert np.array_equal(errors[:, :, 0], np.array(r[b])[:, :, 1])
            assert (delta >= 0).all() and np.isfinite(delta + errors).all()
            for k, (i, j) in enumerate([(0, 1), (0, 2), (0, 3), (2, 3)]):
                assert (
                    np.abs(errors[:, :, i] - errors[:, :, j])
                    <= delta[:, :, k] + 0.00001
                ).all()
    out = {}
    for train, split in ((True, "train"), (False, "test")):
        group = [
            q
            for v, q in zip(cases, data, strict=True)
            if (v["split"] == "train") == train
        ]
        result = out[split] = {"n": len(group)}
        for b in ("go", "stay"):
            result[b] = {}
            for i, k in enumerate(cross["weights"]):
                err = np.array([q[b]["errors"] for q in group])[:, :, i]
                sep = np.array([q[b]["between"] for q in group])[:, :, i]
                delta = err[:, :, 2] - err[:, :, 0]
                result[b][k] = {
                    "error_mm": err.mean((0, 1)).round(5).tolist(),
                    "separation_mm": sep.mean((0, 1)).round(5).tolist(),
                    "three_minus_one_and_95": interval(delta.mean(1)),
                    "three_further": int((delta.mean(1) > 0).sum()),
                    "by_seed": delta.mean(0).round(6).tolist(),
                    "changed_neighbors_and_95": interval(sep[:, :, 3].mean(1)),
                    "changed_neighbors_above_10mm": int(
                        (sep[:, :, 3].mean(1) > 10).sum()
                    ),
                    "changed_neighbors_above_50mm": int(
                        (sep[:, :, 3].mean(1) > 50).sum()
                    ),
                    "neighbors_vs_solo": interval(
                        (err[:, :, 3] - err[:, :, 0]).mean(1)
                    ),
                }
    return out


def swapped(data, pos, language=True):
    assert len(data) == 64
    for v, z in zip(data, pos["pairs"], strict=True):
        assert all(v[k] == z[k] for k in ("i", "slot", "axis", "train"))
        assert min(v["gap_px"]) > 0 and v["separation_mm"] > 0
    out = {}
    for tr, group in ((True, "train"), (False, "test")):
        seq = [v for v in data if v["train"] == tr]
        pixels = np.array([v["pixels"] for v in seq]).min(axis=(1, 2))
        lab = [v["i"] for v in seq]
        n = len(seq)
        assert n == (16 if tr else 48)
        good = pixels >= 20
        clean = np.array([q["clean"] for q in seq])
        demo = np.array([q["expert_mm"] for q in seq])
        d = out[group] = {
            "n": n,
            "sources": len(set(lab)),
            "no_other_contacts": int(clean.sum()),
            "all_visible": int((pixels > 0).sum()),
            "visible20": int(good.sum()),
            "min_gap_px": min(min(x["gap_px"]) for x in seq),
            "max_pose_diff_mm": max(v["hand_error_mm"] for v in seq),
            "demo_correct": int((demo > 0).sum()),
            "demo_median_mm": med(demo),
            "demo_above10": int((demo > 10).sum()),
            "median_separation_mm": med([q["separation_mm"] for q in seq]),
        }
        if language:
            values = np.array([v["answer"] for v in seq])
            assert values.shape == (n, 8, 3) and np.isfinite(values).all()
            delta, chose, mass = np.moveaxis(values.reshape(n, 2, 2, 2, 3), -1, 0)
            ok = delta > 0
            switch = delta[:, 0] * delta[:, 1] > 0
            both = ok.all(axis=1)
            all8 = both.all(axis=(1, 2))
            d["language"] = {
                "by_image": ok.sum((0, 2, 3)).tolist(),
                "total_per_image": 4 * n,
                "tied": int((delta == 0).sum()),
                "flipped": int(switch.sum()),
                "strict_by_image": ok.all((2, 3)).sum(0).tolist(),
                "both": int(both.sum()),
                "all8": int(all8.sum()),
                "all8_visible20": int((all8 & good).sum()),
                "both_visible20": int(both[good].sum()),
                "both_rate_95": interval(both.mean((1, 2)), lab),
                "both_orders_averaged": int((delta.mean(3) > 0).all((1, 2)).sum()),
                "first_correct_by_image": (chose == 1).sum((0, 2, 3)).tolist(),
                "first_both": int((chose == 1).all(axis=1).sum()),
                "median_mass": med(mass.ravel()),
            }
        by = np.array([q["along_mm"] for q in seq])
        assert by.shape == (n, 3, 3, 4, 3) and np.isfinite(by).all()
        for j, model in enumerate(("repair", "three", "xy")):
            per = by[:, j].mean(2)
            val = per.mean(1)
            old, moved, ctrl = val.T
            # Positive along the new target direction after the exchange.
            signs = np.stack((old, -moved, -ctrl), 1)
            pair = (old > 0) & (moved < 0)
            response = (ctrl - moved) * 0.5
            h = d[model] = {
                "n_positive": (signs > 0).sum(0).tolist(),
                "median_mm": np.median(signs, axis=0).round(6).tolist(),
                "mean_mm": np.mean(signs, axis=0).round(6).tolist(),
                "both": int(pair.sum()),
                "both_95": interval(pair, lab),
                "both_when_demo_positive": int((pair & (demo > 0)).sum()),
                "both_visible20": int((pair & good).sum()),
                "both_above_10mm": int(((old > 10) & (moved < -10)).sum()),
                "both_above_50mm": int(((old > 50) & (moved < -50)).sum()),
                "positive_after_visible20": int(((moved < 0) & good).sum()),
                "mean_response_and_95_mm": interval(response, lab),
                "larger_in_new_direction": int((response > 0).sum()),
                "mean_change_mm": mean([v["change_mm"][j] for v in seq]),
                "max_physical_mm": max(q["max_physical_mm"][j] for q in seq),
                "per_seed_both": ((per[:, :, 0] > 0) & (per[:, :, 1] < 0))
                .sum(0)
                .tolist(),
            }
            if language:
                h["also_language_8"] = int((pair & all8).sum())
        out[group]["xy_minus_three"] = paired(
            (by[:, 2, :, :, 0].mean((1, 2)) > 0) & (by[:, 2, :, :, 1].mean((1, 2)) < 0),
            (by[:, 1, :, :, 0].mean((1, 2)) > 0) & (by[:, 1, :, :, 1].mean((1, 2)) < 0),
            lab,
        )
    return out


def layer_checks(data, cases):
    assert len(data) == 8
    selected = [
        i
        for tr in (True, False)
        for i in sorted(v["i"] for v in cases if (v["split"] == "train") == tr)[:4]
    ]
    assert [v["i"] for v in data] == selected
    all_keys = list(data[0]["tests"]["baseline"]["diff"])
    assert len(all_keys) >= 120
    result = {"n": len(data), "hooks": len(all_keys)}
    for cond in (
        "baseline",
        "before",
        "after",
        "outer",
        "copy",
        "ff",
        "repeat",
        "solo",
    ):
        vals = [z["tests"][cond] for z in data]
        assert all(list(v["diff"]) == all_keys for v in vals)
        first = [next((k for k in all_keys if z["diff"][k][0]), "none") for z in vals]
        assert all(
            v["introduced"] == (40 if cond in ("copy", "ff") else 0) for v in vals
        )
        if cond in ("baseline", "repeat"):
            assert all(v["identical"] for v in vals)
        if cond in ("outer", "copy"):
            assert all(v["same_as_original_outer"] for v in vals)
        dd = result[cond] = {
            "equal_to_three": sum(v["identical"] for v in vals),
            "equal_to_outer": sum(v["same_as_original_outer"] for v in vals),
            "first_change": dict(Counter(first)),
            "median_cosine": np.median([v["cos"] for v in vals], axis=0)
            .round(7)
            .tolist(),
        }
        for k in sorted(set(first) - {"none"}):
            init = np.array(
                [z["diff"][k] for z, f in zip(vals, first, strict=True) if f == k]
            )
            dd[k] = {
                "tokens_min_max": [int(init[:, 0].min()), int(init[:, 0].max())],
                "first_index_min_max": [int(init[:, 1].min()), int(init[:, 1].max())],
                "groups_with_text_image_after_changes": (init[:, 2:5] > 0)
                .sum(0)
                .tolist(),
                "relative_change_median": med(init[:, 5]),
                "peak": float(init[:, 6].max()),
            }
    return result


def distinct(cases, data, previous):
    assert len(data) == len(previous) == 64
    lookup = {(r["i"], r["arm"]): r for r in previous}
    assert len(lookup) == 64 and set(lookup) == {(r["i"], r["arm"]) for r in data}
    train = {z["i"] for z in cases if z["split"] == "train"}
    result = {}
    for part in ("all", "train", "test"):
        sub = [
            r for r in data if part == "all" or (r["i"] in train) == (part == "train")
        ]
        d = result[part] = {"n": len(sub)}
        for k in sub[0]["check"]:
            x = np.array([v["check"][k] for v in sub])
            assert (
                x.shape == (len(sub), 4)
                and np.isfinite(x).all()
                and abs(x).max() <= 1.000001
            )
            d[k] = {
                "equal": int(x[:, 0].sum()),
                "fp16_equal": int(x[:, 1].sum()),
                "end": med(x[:, 2]),
                "areas": med(x[:, 3]),
            }
        earlier = [bool(lookup[(v["i"], v["arm"])]["archive_matches"]) for v in sub]
        matches = [v["archive_matches"] for v in sub]
        d["archive"] = {
            "patterns": dict(Counter("+".join(v) or "none" for v in matches)),
            "previous": sum(earlier),
            "new": sum(
                bool(v) and not p for v, p in zip(matches, earlier, strict=True)
            ),
            "remaining": sum(
                not v and not p for v, p in zip(matches, earlier, strict=True)
            ),
        }
    return result


def balanced(pairs, data):
    rows = data["rows"]
    assert len(rows) == len(pairs) == 64
    for v, q in zip(rows, pairs, strict=True):
        assert (v["i"], v["slot"]) == (q["i"], q["slot"])
        assert v["projection_mm"][0] == q["expert_mm"]
        assert len(v["contacts"]) == 4
        assert v["used"] == (
            q["train"]
            and not any(v["contacts"])
            and min(v["projection_mm"]) > 10
            and v["max_deviation_mm"] == 0
        )
    modes = ("one_layout", "both_layouts")
    assert [(v["arm"], v["seed"]) for v in data["training"]] == [
        (k, z) for k in modes for z in (20261219, 20261220, 20261221)
    ]
    trained = [j for j, v in enumerate(rows) if v["used"]]
    seen = {tuple(sorted(pairs[j]["pair"])) for j in trained}
    seen_tasks = {rows[j]["task"] for j in trained}
    assert len(trained) == 14
    held = [j for j, v in enumerate(pairs) if not v["train"]]
    assert len(held) == 48
    out = {
        "n_contact_original": sum(any(v["contacts"][:2]) for v in rows),
        "n_contact_swapped": sum(any(v["contacts"][2:]) for v in rows),
        "max_component_mm": max(v["max_deviation_mm"] for v in rows),
        "n_seen_pairs": len(seen),
        "n_seen_tasks": len(seen_tasks),
    }

    def analyze(group, idx):
        if not idx:
            out[group] = {"n": 0}
            return
        labels = [rows[j]["i"] for j in idx]
        x = np.asarray([rows[j]["along_mm"] for j in idx])
        assert x.shape == (len(idx), 2, 3, 4, 2) and np.isfinite(x).all()
        # Positive is the correct direction on either layout.
        signed = x.mean(3) * np.array([1, -1])
        dirs = signed.mean(2)
        ok = (dirs > 0).all(-1)
        enough = (dirs > 10).all(-1)
        d = out[group] = {
            "n": len(idx),
            "sources": len(set(labels)),
            "demo_median_mm": med([rows[j]["projection_mm"][0] for j in idx]),
        }
        for i, k in enumerate(modes):
            d[k] = {
                "either": (dirs[:, i] > 0).sum(0).tolist(),
                "both": int(ok[:, i].sum()),
                "both_95": interval(ok[:, i], labels),
                "median_mm": np.median(dirs[:, i], axis=0).round(6).tolist(),
                "both_above_10mm": int(enough[:, i].sum()),
                "both_above_50mm": int((dirs[:, i] > 50).all(-1).sum()),
                "per_seed_both": (signed[:, i] > 0).all(-1).sum(0).tolist(),
            }
        d["change_both"] = paired(ok[:, 1], ok[:, 0], labels)
        d["change_both_10mm"] = paired(enough[:, 1], enough[:, 0], labels)
        d["mean_difference_worst_mm"] = interval(
            dirs[:, 1].min(1) - dirs[:, 0].min(1), labels
        )

    analyze("trained", trained)
    analyze("train_all", [j for j in range(64) if j not in held])
    analyze("test", held)
    for flag, name in ((True, "seen"), (False, "new")):
        analyze(
            name + "_pair",
            [j for j in held if (tuple(sorted(pairs[j]["pair"])) in seen) == flag],
        )
        analyze(
            name + "_task", [j for j in held if (rows[j]["task"] in seen_tasks) == flag]
        )
    analyze("no_contact", [j for j in held if not any(rows[j]["contacts"])])
    return out


def anchored(cases, extra, ref):
    tags = ("fullview", "stop", "fixed", "seconds", "ticked")
    assert len(cases) == len(extra["rows"]) == 32
    summary = {"training": {}}
    for k in tags[2:]:
        group = extra["checks"][k]
        assert [r["seed"] for r in group] == [20261219, 20261220, 20261221]
        summary["training"][k] = [v["last_loss"] for v in group]
    for r, q, z in zip(cases, extra["rows"], ref["cases"], strict=True):
        assert r["i"] == q["i"] == z["i"]
        assert one(q["fullview"]) == one(z["fullview"])
        assert (
            abs(q["fullview"]["go"]["gap_mm"] - z["fullview"]["go"]["gap_mm"]) < 0.00011
        )
        assert (
            q["fullview"]["go"]["hand_errors_mm"][:2]
            == q["stop"]["go"]["hand_errors_mm"][:2]
        )
    for tr, part in ((True, "train"), (False, "test")):
        rows = [
            v
            for r, v in zip(cases, extra["rows"], strict=True)
            if (r["split"] == "train") == tr
        ]
        d = summary[part] = {"n": len(rows)}
        vals = {}
        for k in tags:
            obs = [r[k]["go"] for r in rows]
            counts = vals[k] = [one(r[k]) for r in rows]
            for a, u in zip(counts, obs, strict=True):
                a["within50"] = a["first_out"] and u["gap_mm"] <= 50
                a["both_within50"] = a["success"] and a["within50"]
                assert len(u["hand_errors_mm"]) >= 11
            v = d[k] = {m: sum(int(a[m]) for a in counts) for m in counts[0]}
            v["median_0_to_10s_mm"] = (
                np.median([u["hand_errors_mm"][:11] for u in obs], axis=0)
                .round(5)
                .tolist()
            )
            v["at_close_mm"] = med([u["at_close_mm"] for u in obs])
            v["win_ids"] = [r["i"] for r in rows if r[k]["go"]["success"]]
        d["contrasts"] = {}
        for a, b in (
            ("stop", "fullview"),
            ("fixed", "stop"),
            ("fixed", "fullview"),
            ("seconds", "fixed"),
            ("ticked", "fullview"),
            ("seconds", "ticked"),
        ):
            d["contrasts"][a + "_vs_" + b] = {
                m: paired([v[m] for v in vals[a]], [v[m] for v in vals[b]])
                for m in (
                    "success",
                    "both_within50",
                    "within50",
                    "second_touch",
                    "maintain",
                )
            }
    return summary


def word_effects(data, swap, balance):
    def key(v):
        return (v["i"], v["slot"])

    masks = {key(v): v for v in balance["rows"]}
    pairs = {key(v): v for v in swap}
    idx = [v["i"] for v in data]
    assert len(data) == 19 and len(set(idx)) == 13
    for r in data:
        q = key(r)
        p = tuple(r["ref"])
        assert not pairs[q]["train"] and masks[p]["used"]
        assert (
            masks[p]["task"] == masks[q]["task"]
            and pairs[q]["pair"] == pairs[p]["pair"]
        )
        assert p == min(
            t
            for t, z in masks.items()
            if z["used"]
            and z["task"] == masks[q]["task"]
            and pairs[q]["pair"] == pairs[t]["pair"]
        )
        assert np.array_equal(r["along_mm"][0], masks[q]["along_mm"][1])
        if r["same_initial"]:
            assert r["along_mm"][0] == r["along_mm"][1]
        if all(r["same_new"]):
            assert r["along_mm"][0] == r["along_mm"][2]
    together = [v["same_initial"] and all(v["same_new"]) for v in data]
    positions = np.array([v["locations_mm"] for v in data])
    results = {
        "n": len(data),
        "sources": len(set(idx)),
        "training_references": len({v["ref"][0] for v in data}),
        "same_initial": sum(v["same_initial"] for v in data),
        "same_new": sum(all(v["same_new"]) for v in data),
        "all_text_same": sum(together),
        "pairs_with_identical_xy_rounded": int((positions == 0).all(1).sum()),
        "distance_mm": [med(positions), number(positions.max())],
    }
    tags = ["held", "old", "new", "both", "photo", "photo_words"]
    raw = np.array([v["along_mm"] for v in data])
    assert raw.shape == (19, 6, 3, 4, 2) and np.isfinite(raw).all()
    for group, mask in (
        ("all", np.ones(19, bool)),
        ("identical_xy_rounded", (positions == 0).all(1)),
        ("different_words", np.logical_not(together)),
    ):
        here = raw[mask].mean(3) * [1, -1]
        y = here.mean(2).min(-1)
        labels = np.array(idx)[mask]
        ans = results[group] = {"n": int(mask.sum()), "sources": len(set(labels))}
        for j, k in enumerate(tags):
            ans[k] = {
                "both": int((y[:, j] > 0).sum()),
                "above10": int((y[:, j] > 10).sum()),
                "above50": int((y[:, j] > 50).sum()),
                "per_seed": (here[:, j] > 0).all(-1).sum(0).tolist(),
                "median_min_mm": med(y[:, j]),
            }
        ans["contrasts"] = {}
        for a, b in ((1, 0), (2, 0), (3, 0), (4, 0), (5, 4), (5, 3)):
            ans["contrasts"][tags[a] + "_vs_" + tags[b]] = {
                "both": paired(y[:, a] > 0, y[:, b] > 0, labels),
                "min_mm": paired(y[:, a], y[:, b], labels, False),
            }
        ans["interaction_in_min_mm"] = interval(
            y[:, 5] - y[:, 4] - y[:, 3] + y[:, 0], labels
        )
    return results


def repeated(cases, anchor, rows):
    arms = ("fullview", "fixed", "ticked", "seconds")
    allrows = {
        (r["i"], r["arm"], r["seed"], r["variant"], r["branch"]): r for r in rows
    }
    assert len(allrows) == len(rows) == 602
    base = {r["i"]: r for r in anchor["rows"]}

    def entry(i, k, j, w=0):
        if j == 0 and not w:
            a = base[i][k]
            r = one(a)
            r["gap_mm"] = a["go"]["gap_mm"]
        else:
            r = dict(allrows[i, k, j, w, "go"])
            if not w:
                r["maintain"] = allrows[i, k, j, w, "stay"]["success"]
        assert not (r["first_in"] and r["first_out"])
        assert (r["first_out"] and r["second_in"]) == r["success"]
        r["within50"] = r["first_out"] and r["gap_mm"] <= 50
        r["strict"] = r["success"] and r["within50"]
        r["strict_and_keep"] = r["strict"] and r.get("maintain", False)
        return r

    out = {}
    keys = (
        "first_in",
        "first_out",
        "within50",
        "second_touch",
        "second_lift",
        "second_in",
        "success",
        "strict",
        "maintain",
        "strict_and_keep",
    )
    for group, condition in (("train", True), ("test", False)):
        ids = [v["i"] for v in cases if (v["split"] == "train") == condition]
        d = out[group] = {"n": len(ids)}
        stats = {}
        for k in arms:
            matrix = {
                m: np.array([[entry(i, k, j)[m] for j in range(3)] for i in ids], int)
                for m in keys
            }
            stats[k] = matrix
            z = d[k] = {m: v.sum(0).tolist() for m, v in matrix.items()}
            for m in ("success", "strict"):
                z[m + "_ids"] = [
                    [i for i in ids if entry(i, k, j)[m]] for j in range(3)
                ]
                z[m + "_repeat_hist"] = np.bincount(
                    matrix[m].sum(1), minlength=4
                ).tolist()
                z[m + "_fraction_and_95"] = interval(matrix[m].mean(1))
        d["contrasts"] = {}
        for a, b in (
            ("fixed", "fullview"),
            ("seconds", "fixed"),
            ("ticked", "fullview"),
            ("seconds", "ticked"),
        ):
            d["contrasts"][a + "_vs_" + b] = {
                m: paired(stats[a][m].mean(1), stats[b][m].mean(1), binary=False)
                for m in keys
            }
        d["interaction"] = {
            m: interval(
                (
                    stats["seconds"][m]
                    - stats["fixed"][m]
                    - stats["ticked"][m]
                    + stats["fullview"][m]
                ).mean(1)
            )
            for m in keys
        }

    ids = (24, 27, 30)
    for i in ids:
        for k in ("seconds", "ticked"):
            a = entry(i, k, 0)
            b = entry(i, k, 0, 6)
            assert all(a[m] == b[m] for m in (*keys[:-2], "gap_mm"))
    out["exact_repeats"] = 6
    out["substitutions"] = {}
    for k in ("ticked", "seconds"):
        v = out["substitutions"][k] = {}
        for w, obj in enumerate(
            (
                "tomato_sauce",
                "orange_juice",
                "chocolate_pudding",
                "bbq_sauce",
                "ketchup",
                "punctuation",
            )
        ):
            subset = ids if w != 5 else ids[1:]
            samples = [(i, j, entry(i, k, j, w)) for i in subset for j in range(3)]
            effects = []
            for i, j, r in samples:
                if 1 <= w <= 4:
                    y = r["objects"]
                    assert len(y["hits"]) == len(y["inside"]) == len(y["lifts"]) == 5
                    assert (
                        y["inside"][0] == r["second_in"]
                        and (y["hits"][0] > 0) == r["second_touch"]
                    )
                    hit = y["hits"][w] > 0
                    lift = y["lifts"][w] > 0
                    placed = y["inside"][w]
                    other = any(g for l, g in enumerate(y["inside"]) if l not in (0, w))
                    extra_hit = any(
                        g for l, g in enumerate(y["hits"]) if l not in (0, w)
                    )
                else:
                    hit, lift, placed = (
                        r["second_touch"],
                        r["second_lift"],
                        r["second_in"],
                    )
                    other = extra_hit = None
                effects.append(
                    {
                        "i": i,
                        "seed": j,
                        "requested_touch": hit,
                        "requested_lift": lift,
                        "requested_in": placed,
                        "any_other_in": other,
                        "any_other_touch": extra_hit,
                        "requested_strict": placed and r["within50"],
                        "requested_success": placed and r["first_out"],
                        **{m: r[m] for m in keys[:-2]},
                    }
                )
            v[obj] = {
                "n": len(effects),
                "strict_id_seed": [
                    [e["i"], e["seed"]] for e in effects if e["requested_strict"]
                ],
                "tomato_id_seed": [
                    [e["i"], e["seed"]] for e in effects if e["second_in"]
                ],
                **{
                    m: sum(int(e[m]) for e in effects)
                    for m in effects[0]
                    if m not in ("i", "seed") and effects[0][m] is not None
                },
            }
    return out


def sights(data, words):
    tags = data["tags"]
    assert tuple(tags) == (
        "held",
        "others",
        "targets",
        "all_objects",
        "arm",
        "arm_others",
        "arm_targets",
        "all",
        "external",
        "wrist",
        "last",
        "tiles",
    )
    rows = data["rows"]
    for r, v in zip(rows, words, strict=True):
        assert (r["i"], r["slot"]) == (v["i"], v["slot"])
        assert (
            r["along_mm"][0] == v["along_mm"][3]
            and r["along_mm"][7] == v["along_mm"][5]
        )
    raw = np.array([r["along_mm"] for r in rows])
    assert raw.shape == (19, 12, 3, 4, 2) and np.isfinite(raw).all()
    ids = [r["i"] for r in rows]
    out = {
        "n": len(ids),
        "sources": len(set(ids)),
        "target_contacts": [
            sum(v["target_contact"] for r in rows for v in r["contacts"][k])
            for k in range(8)
        ],
        "hand_contacts": [
            sum(v["hand_contact"] for r in rows for v in r["contacts"][k])
            for k in range(8)
        ],
        "pairs_touching": [
            sum(v["object_pairs"] > 0 for r in rows for v in r["contacts"][k])
            for k in range(8)
        ],
        "between_hands_mm": [
            float(fn([r["hand_mm"] for r in rows])) for fn in (min, med, max)
        ],
    }
    per = raw.mean(3) * [1, -1]
    margin = per.mean(2).min(-1)
    ok = margin > 0
    for j, k in enumerate(tags):
        group = out[k] = {
            "both": int(ok[:, j].sum()),
            "above10": int((margin[:, j] > 10).sum()),
            "above50": int((margin[:, j] > 50).sum()),
            "median_min_mm": med(margin[:, j]),
            "seed_both": (per[:, j] > 0).all(-1).sum(0).tolist(),
        }
        if j < 10:
            group["matches_full"] = sum(r["equal"][j] for r in rows)
    contrasts = out["switch_one"] = {}
    for bit, k in ((1, "others"), (2, "targets"), (4, "arm")):
        j = [q for q in range(8) if not q & bit]
        b = [q | bit for q in j]
        contrasts[k] = {
            "differences": (ok[:, b].astype(int) - ok[:, j].astype(int))
            .sum(0)
            .tolist(),
            "both": paired(ok[:, b].mean(1), ok[:, j].mean(1), ids, False),
            "margin_mm": paired(margin[:, b].mean(1), margin[:, j].mean(1), ids, False),
        }
    out["direct"] = {
        tags[a] + "_vs_" + tags[b]: {
            "both": paired(ok[:, a], ok[:, b], ids),
            "margin_mm": paired(margin[:, a], margin[:, b], ids, False),
        }
        for a, b in ((8, 9), (10, 11), (4, 0), (7, 3), (7, 5), (7, 6))
    }
    return out


def watched(rows, confirmed):
    assert (
        len(rows) == 45 and len({(r["i"], r["variant"], r["seed"]) for r in rows}) == 45
    )
    controls = {
        (v["i"], v["arm"], v["variant"], v["seed"]): v
        for v in confirmed
        if 1 <= v["variant"] <= 5
    }
    labels = {
        248045: "im_start",
        248044: "endoftext",
        248046: "im_end",
        248068: "think",
        198: "newline",
    }
    out = {"direct": dict(Counter(labels[t] for r in rows for t in r["top"]))}
    for subset, variants in (
        ("original", [0]),
        ("other", [1, 2, 3, 4]),
        ("punctuation", [5]),
    ):
        g = [r for r in rows if r["variant"] in variants]
        first = [r for r in g if r["seed"] == 0]
        assert len(first) == {"other": 12, "original": 3, "punctuation": 2}[subset]
        u = out[subset] = {"unique": len(first), "n": len(g)}

        def goal(v):
            return v["variant"] % 5

        for r in g:
            b = next(
                v for v in first if r["i"] == v["i"] and r["variant"] == v["variant"]
            )
            assert (
                r["asked"] == b["asked"]
                and r["timeline"][0] == r["asked"][0]
                and r["top"][0] == b["top"][0]
            )
            assert len(r["timeline"]) == len(r["top"]) == 14
            if r["variant"]:
                z = controls[r["i"], "ticked", r["variant"], r["seed"]]
                assert z["second_in"] == r["can_in"] and z["second_touch"] == (
                    r["can_ms"] is not None
                )
        u["first_correct"] = [
            sum(v["asked"][m] == goal(v) for v in first) for m in range(3)
        ]
        u["first_all"] = sum(all(t == goal(v) for t in v["asked"]) for v in first)
        u["trajectory_correct"] = [
            sum(v["timeline"][j] == goal(v) for v in g) for j in range(14)
        ]
        u["all_steps_correct"] = sum(
            all(t == goal(v) for t in v["timeline"]) for v in g
        )
        if subset == "other":
            hits = [r for r in g if r["can_ms"] is not None]
            wins = [r for r in g if r["can_in"]]
            assert all(r in hits for r in wins)
            for name, batch in (("before_hit", hits), ("before_in", wins)):
                choices = [r["timeline"][(r["can_ms"] - 1) // 1000] for r in batch]
                u[name] = {
                    "n": len(batch),
                    "asked_correct": sum(
                        v == goal(r) for v, r in zip(choices, batch, strict=True)
                    ),
                    "answered_tomato": choices.count(0),
                    "first_correct": sum(r["asked"][0] == goal(r) for r in batch),
                }
            u["errors_by_camera"] = {}
            for k in ("seconds", "ticked"):
                z = [
                    v
                    for v in controls.values()
                    if v["arm"] == k and v["variant"] < 5 and v["second_in"]
                ]
                match = [
                    next(
                        r
                        for r in g
                        if r["variant"] == v["variant"]
                        and r["i"] == v["i"]
                        and r["seed"] == v["seed"]
                    )
                    for v in z
                ]
                u["errors_by_camera"][k] = [
                    len(z),
                    sum(r["asked"][0] == goal(r) for r in match),
                ]
    return out


def speed(cases, anchor, confirmed, rows):
    assert len(rows) == 96 and len({(r["i"], r["seed"]) for r in rows}) == 96
    refs = {
        (v["i"], v["seed"]): v
        for v in confirmed
        if v["arm"] == "seconds" and not v["variant"] and v["branch"] == "go"
    }
    refs.update({(v["i"], 0): v["seconds"]["go"] for v in anchor["rows"]})
    assert len(refs) == 96
    keys = ("half", "normal", "fast")
    for v in rows:
        ref = refs[v["i"], v["seed"]]
        assert (
            v["normal"]["success"] == ref["success"]
            and v["normal"]["gap_mm"] == ref["gap_mm"]
        )
        for k in keys:
            p = v[k]
            assert p["strict"] == (p["success"] and p["gap_mm"] <= 50)
            assert all(0 <= j < 140 for j in p["switches"])
            assert len(p["switches"]) <= 2
    out = {}
    for tr, name in ((True, "train"), (False, "test")):
        ids = [r["i"] for r in cases if (r["split"] == "train") == tr]
        g = [z for z in rows if z["i"] in ids]
        labels = [v["i"] for v in g]
        d = out[name] = {"n": len(ids)}
        matrix = {}
        for k in keys:
            times = np.array([(v[k]["switches"] + [140, 140])[:2] for v in g])
            d[k] = {
                "absent": (times == 140).sum(0).tolist(),
                "median_ms": (np.median(times, 0) * 100).tolist(),
                "mean_ms": (times.mean(0) * 100).round(5).tolist(),
            }
            matrix[k] = {"open_ms": times[:, 0] * 100, "close_ms": times[:, 1] * 100}
            for w in ("contact", "success", "strict"):
                matrix[k][w] = np.array([v[k][w] for v in g])
                d[k][w] = [
                    sum(int(v[k][w]) for v in g if v["seed"] == j) for j in range(3)
                ]
        d["differences"] = {
            k: {
                q: paired(a, matrix["normal"][q], labels, False)
                for q, a in matrix[k].items()
            }
            for k in ("half", "fast")
        }
    return out


def relocated(data):
    """Index 0 is always the can by identity, and the can's original site by position."""
    assert len(data) == 144
    keys = {
        (r["arm"], r["i"], r["seed"], r["alternative"], r["ask_other"]) for r in data
    }
    assert len(keys) == 144
    refs = {}
    for r in data:
        if not r["ask_other"]:
            key = (r["arm"], r["i"], r["seed"])
            z = r["original"]
            a = (
                z["first"],
                z["in"][0],
                z["touch_ms"][0],
                z["n_touch"][0],
                z["site_gap_mm"][0] if z["site_gap_mm"] else None,
            )
            assert refs.setdefault(key, a) == a
    assert len(refs) == 18
    out = {}

    def evaluate(g, mode):
        moved = int(mode != "original")
        q = [r[mode] for r in g]
        hits = np.array([z["n_touch"] for z in q]) > 0
        inside = np.array([z["in"] for z in q], bool)
        first = np.array(
            [[v if v is not None else 14001 for v in z["touch_ms"]] for z in q]
        )
        assert np.array_equal(hits, first <= 14000)
        asked = np.array([r["ask_other"] for r in g], int)
        items = np.arange(len(g))
        diffs = np.array(
            [z["site_gap_mm"] if z["site_gap_mm"] else [1e6, 1e6] for z in q]
        )
        z = {
            "n": len(g),
            "contact_by_id": hits.sum(0).tolist(),
            "in_by_id": inside.sum(0).tolist(),
            "touch_both": int(hits.all(1).sum()),
            "touch_neither": int((~hits).all(1).sum()),
            "site_contact": int(hits[:, moved].sum()),
            "site_in": int(inside[:, moved].sum()),
            "site_first": int((first[:, moved] < first[:, 1 - moved]).sum()),
            "other_site_first": int((first[:, moved] > first[:, 1 - moved]).sum()),
            "requested_touch": int(hits[items, asked].sum()),
            "requested_in": int(inside[items, asked].sum()),
            "requested_with_first_out": sum(
                int(v["first"] == "out" and v["in"][a])
                for v, a in zip(q, asked, strict=True)
            ),
            "after_butter_n": int((diffs[:, 0] < 1e6).sum()),
            "closer_to_can_site": int((diffs[:, 0] < diffs[:, 1]).sum()),
            "median_min_mm": [
                med(arr[arr < 1e6]) if (arr < 1e6).any() else None for arr in diffs.T
            ],
        }
        if mode != "replayed":
            at = np.array([v["at_demo_close_mm"] for v in q])
            z["at_demo_close"] = {
                "median_mm": np.median(at, axis=0).round(5).tolist(),
                "within50": (at <= 50).sum(0).tolist(),
                "near_old": int((at[:, 0] < at[:, 1]).sum()),
            }
            if all(r["ask_other"] for r in g):
                z["first_command_changed"] = sum(r["change_xyz"][moved] > 0 for r in g)
        return z

    for k in ("ticked", "seconds", "all"):
        for b in (False, True):
            group = [
                r for r in data if (k == "all" or r["arm"] == k) and r["ask_other"] == b
            ]
            d = out[k + ("_ask_other" if b else "_ask_can")] = {
                m: evaluate(group, m) for m in ("original", "replayed", "swapped")
            }
            yes = [r for r in group if r["original"]["n_touch"][0]]
            d["among_original_can_hits"] = evaluate(yes, "swapped")
            d["per_alternative"] = [
                evaluate([r for r in group if r["alternative"] == w], "swapped")
                for w in range(1, 5)
            ]
            d["per_start"] = [
                evaluate([r for r in group if r["i"] == i], "swapped")
                for i in (24, 27, 30)
            ]
    return out


def history(data, reference):
    keys = {
        (r["i"], r["seed"], r["alternative"]): r
        for r in reference
        if r["arm"] == "ticked" and not r["ask_other"]
    }
    assert len(data) == len(keys) == 36
    assert {(r["i"], r["seed"], r["alternative"]) for r in data} == set(keys)
    assert all(r["return"]["prior_ratio"] == 0 for r in data)

    def summary(g):
        x = np.array([r["initial_mm"] for r in g])
        d = {
            "n": len(g),
            "near_old_start": int((x[:, 0] < x[:, 1]).sum()),
            "start_mm": np.median(x, axis=0).round(5).tolist(),
            "prior_images_changed": sum(r["changed"] for r in g if r["seed"] == 0),
        }
        for src in ("early", "keep", "return"):
            swap = src != "return"
            fresh = src != "early"
            old = [
                keys[r["i"], r["seed"], r["alternative"]][
                    "swapped" if swap else "original"
                ]
                for r in g
            ]
            items = [r[src] for r in g] if fresh else old
            hits = np.array([r["n_touch"] for r in items]) > 0
            inside = np.array([r["in"] for r in items], dtype=bool)
            dist = np.array(
                [r["site_gap_mm"] for r in items if r["site_gap_mm"] is not None]
            ).reshape(-1, 2)
            at = np.array([r["at_demo_close_mm"] for r in items])
            shift = np.array(
                [
                    r["keep" if swap else "return"][
                        "shift_ratio" if fresh else "prior_ratio"
                    ]
                    for r in g
                ]
            )
            z = d[src] = {
                "contact": hits.sum(0).tolist(),
                "inside": inside.sum(0).tolist(),
                "release_observed": len(dist),
                "near_old": int((dist[:, 0] < dist[:, 1]).sum()),
                "near_old_at_close": int((at[:, 0] < at[:, 1]).sum()),
                "median_at_close_mm": np.median(at, axis=0).round(5).tolist(),
                "median_closest_mm": np.median(dist, axis=0).round(5).tolist()
                if len(dist)
                else None,
                "median_shift": med(shift),
                "fraction_over_half": int((shift >= 0.5).sum()),
                "positive": int((shift > 0).sum()),
                "range": [number(shift.min()), number(shift.max())],
            }
            if fresh:
                delta = shift - np.array([r[src]["prior_ratio"] for r in g])
                assert np.all(
                    np.abs(delta) * np.array([r["gap_mm"] for r in g])
                    <= np.array([r[src]["separation_mm"] for r in g]) + 1e-4
                )
                z.update(
                    {
                        "changed_first_xyz": sum(
                            r["translation_change"] > 0 for r in items
                        ),
                        "median_separation_mm": med(
                            [r["separation_mm"] for r in items]
                        ),
                        "prior_change_median": med(delta),
                        "contact_gained": (
                            hits & ~(np.array([r["n_touch"] for r in old]) > 0)
                        )
                        .sum(0)
                        .tolist(),
                        "contact_lost": (
                            ~hits & (np.array([r["n_touch"] for r in old]) > 0)
                        )
                        .sum(0)
                        .tolist(),
                    }
                )
        return d

    return {
        "all": summary(data),
        "by_start": {
            str(i): summary([r for r in data if r["i"] == i]) for i in (24, 27, 30)
        },
    }


def main(rows):
    assert (
        len(rows["cases"]) == len(rows["start"]) == 32
        and len({q["source"] for q in rows["cases"]}) == 32
    )
    assert [r["i"] for r in rows["cases"]] == [r["i"] for r in rows["start"]]
    assert [r["i"] for r in rows["cases"]] == [r["i"] for r in rows["lengths"]]
    assert all(75 <= q["stay"] < q["go"] for q in rows["lengths"])
    return {
        "prompt_tokens": {
            k: [op(r[k] for r in rows["lengths"]) for op in (min, max)]
            for k in ("go", "stay")
        },
        "training": train(rows["training"]),
        "online": physical(rows["cases"]),
        "timing": timing(rows["cases"]),
        "fork": start(rows["start"]),
        "local": frozen(rows["offline"]),
        "different_requests": alternatives(rows["alternative"]),
        "names": name_stats(rows["names"]),
        "lighting": color_stats(rows),
        "contacts": contacts(rows["cases"]),
        "spatial": spatial(rows["spatial"], rows["names"]["items"]),
        "carry": carrying(rows["carry"], rows["cases"]),
        "open_loop": open_loop(rows["cases"], rows["trace"]),
        "focus": focused(rows),
        "reach": approach(rows["cases"], rows["reach"]),
        "schedule": schedules(rows["cases"], rows["trace"], rows["schedule"]),
        "replan": replanned(rows),
        "feedback": feedback(rows["cases"], rows["feedback"]),
        "refresh": refresh(rows),
        "route": route(rows),
        "batches": batch_comparison(rows["cases"], rows["batches"]),
        "unique": distinct(rows["cases"], rows["unique"], rows["batches"]),
        "batch_action": affected(rows["cases"], rows["batch_action"], rows["cross"]),
        "swap": swapped(rows["swap"], rows["spatial"]),
        "balance": balanced(rows["swap"], rows["balance"]),
        "anchor": anchored(rows["cases"], rows["anchor"], rows["route"]),
        "confirm": repeated(rows["cases"], rows["anchor"], rows["confirm"]),
        "words": word_effects(rows["words"], rows["swap"], rows["balance"]),
        "sights": sights(rows["sights"], rows["words"]),
        "watch": watched(rows["watch"], rows["confirm"]),
        "speed": speed(rows["cases"], rows["anchor"], rows["confirm"], rows["speed"]),
        "relocate": relocated(rows["relocate"]),
        "history": history(rows["history"], rows["relocate"]),
        "layers": layer_checks(rows["layers"], rows["cases"]),
        "cross": crossed(rows["cases"], rows["cross"]),
        "return": return_distances(rows["cases"], rows["lighting"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=Path("coverage_rows.json.gz"))
    p.add_argument("--out", type=Path, default=Path("coverage_results.json"))
    p.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = p.parse_args()
    report = main(json.loads(gzip.decompress(a.rows.read_bytes())))
    if a.check:
        assert json.loads(a.out.read_text()) == report
        print("OK")
    else:
        a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
