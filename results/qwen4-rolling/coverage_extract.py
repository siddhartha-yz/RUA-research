"""Reduce private rollouts to anonymous numeric records. No images, prompts or input embeddings."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from coverage_cases import read
from coverage_run import CONFIG, assignment
from coverage_sources import captured, cosine, retained

SEEDS = (20261219, 20261220, 20261221)
TAGS = (*CONFIG, "onset", "repair", "later")
ASSISTED = ("s2", "repair")
STAGES = ("drop", "reach", "carry")


def avg(x):
    return round(float(np.mean(x)), 8)


def project(d, g):
    assert np.dot(g, g) > 1e-10
    return (d * g).sum(-1) / (g * g).sum()


def support(c, items):
    data = [q for q in items if q["division"] == "train"]
    assert len(data) == 453
    for i, q in enumerate(data):
        assert q["pos"] == i
    rows = []
    for q in data:
        obj = q["suite"] == "libero_object"
        r = {
            "suite": q["suite"],
            "source": q["source"],
            "n": [x["n"] for x in q["paths"]],
            "switch": q["switch"],
        }
        if obj and q["switch"]:
            r.update(pair=q["paths"][1]["names"], i=q.get("i"))
        rows.append(r)
    trained = [q for q in data if q["suite"] == "libero_object" and q["switch"]]
    overlap = []
    for q in items:
        if "i" not in q or q["division"] == "train":
            continue
        seen = [z for z in trained if q["paths"][1]["names"] == z["paths"][1]["names"]]
        same = [z for z in seen if q["new"] == z["new"]]
        both = [z for z in same if q["initial"] == z["initial"]]
        overlap.append(
            {
                "i": q["i"],
                "pair": len(seen),
                "new": len(same),
                "both": [z.get("i") for z in both],
            }
        )
    trials = {}
    for name in TAGS:
        params, steps = CONFIG.get(name) or (160, 2000)
        key = f"w{params}" if name in CONFIG else name
        reports = []
        for seed in SEEDS:
            folder = c / "fit" / f"{key}_{seed}"
            report = read(folder / "done.json")
            with np.load(folder / f"sample_{steps}.npz", allow_pickle=False) as f:
                assert list(f["keys"]) == [q["id"] for q in data]
                samples = f["counts"]
            with np.load(
                c / f"fit/w160_{seed}/sample_{steps}.npz", allow_pickle=False
            ) as f:
                base = f["counts"]
            assert np.array_equal(base[:, :3].sum(2), samples[:, :3].sum(2))
            if name in CONFIG:
                assert np.array_equal(samples, base)
            if name == "s2":
                assert report["reproduction"] == {
                    "losses_equal": True,
                    "weights_max_abs": 0,
                }
            end = next(q for q in report["checks"] if q["step"] == steps)
            assert (
                report["pairs"] == 453
                and report["batch"] == 128
                and report["width"] == params
            )
            reports.append(
                {
                    "seed": seed,
                    "width": params,
                    "parameters": report["parameters"],
                    "steps": steps,
                    "replay": report.get("reproduction") if name == "s2" else None,
                    "log": end,
                    "sample": np.concatenate(
                        (
                            samples[:, :3].sum(2),
                            samples[:, 2, :3],
                            samples[:, 2, :10].sum(1, keepdims=True),
                            samples[:, 3, :3],
                        ),
                        axis=1,
                    ).tolist(),
                }
            )
        trials[name] = reports
    return {
        "train": rows,
        "overlap": overlap,
        "runs": trials,
        "split": dict(Counter(q["division"] for q in items)),
    }


def offline(c, items):
    p = c / "offline"
    rows = {q["id"]: q for q in items}
    order = [rows[n] for n in read(p / "id.json")]
    val = [
        {"i": q.get("i"), "source": q["source"], "split": q["division"]} for q in order
    ]
    with np.load(p / "reference.npz", allow_pickle=False) as f:
        y, times, lens = f["target"].astype(float), f["times"], f["steps"]
    assert len(val) == len(y) == 58
    for tag in TAGS:
        for seed in SEEDS:
            with np.load(p / f"{tag}_{seed}.npz", allow_pickle=False) as f:
                roll, cold, flipped = (
                    f[k].astype(float) for k in ("roll", "cold", "flip")
                )
            assert roll.shape[0] == 4 and roll.shape[1:] == y.shape
            for i, r in enumerate(val):
                n = lens[i, 1]
                assert n == order[i]["paths"][1]["n"]
                rel, close, finish = times[i, 1]
                assert 0 <= rel < close < finish < n
                gt = y[i, 1, :n]
                x = roll[:, i, 1, :n]
                g = y[i, 1, 0, :3] - y[i, 0, 0, :3]

                def first(z, i=i, g=g):
                    return avg(project(z[:, i, 1, 0, :3] - z[:, i, 0, 0, :3], g))

                r.setdefault(tag, []).append(
                    {
                        "start": first(roll),
                        "cold": first(cold),
                        "err0": avg((x[:, 0, :3] - gt[0, :3]) ** 2),
                        "err10": avg((x[:, :10, :3] - gt[:10, :3]) ** 2),
                        "errtail": avg((x[:, 10:, :3] - gt[10:, :3]) ** 2),
                        "close_early": avg(x[:, close - 1, 6] > 0),
                        "close": avg(x[:, close, 6] > 0),
                        "close_next": avg(x[:, close + 1, 6] > 0),
                        "opposite_prev": avg(flipped[:, i, 1, close + 1] > 0),
                        "release": avg(x[:, rel, 6] < 0),
                        "last": avg(x[:, finish, 6] < 0),
                        "pre_reach": avg(
                            (x[:, close - 10 : close, :3] - gt[close - 10 : close, :3])
                            ** 2
                        ),
                    }
                )
    return val


def choices(c):
    out = read(c / "choice/items.json")
    assert len(out) == 306 and len({r["source"] for r in out}) == 99
    with np.load(c / "choice/compare.npz", allow_pickle=False) as f:
        for tag in TAGS:
            v = f[tag]
            assert v.shape == (3, 4, 306)
            for i, r in enumerate(out):
                r[tag] = v[:, :, i].tolist()
    return out


def first_inputs(c, session, rows, reuse):
    data = read(c / "sources/compare.json")
    out = []
    with (
        np.load(c / "first/with_serial.npz", allow_pickle=False) as f,
        np.load(c / "first/conditions.npz", allow_pickle=False) as z,
    ):
        assert all(np.array_equal(f[tag][:, :, :, :, :2], z[tag]) for tag in TAGS)
        assert np.array_equal(z["target"], f["target"])
        predict = {k: f[k].astype(float) for k in TAGS}
        for j, (row, old) in enumerate(zip(rows, data, strict=True)):
            i = row["i"]
            assert f["ids"][j] == i == old["i"]
            g = f["target"][j, 1, :3].astype(float) - f["target"][j, 0, :3]
            with (
                np.load(
                    session / "embeddings" / (row["id"] + ".npz"), allow_pickle=False
                ) as vals,
                np.load(c / "sources" / f"{i:03d}.npz", allow_pickle=False) as online,
            ):
                stored = vals["features"][1:]
                live = online["now"]
            serial = np.load(c / "same" / f"{i:03d}.npy", allow_pickle=False)
            with (
                Image.open(c / "pictures" / f"{i:03d}.png") as a,
                Image.open(c / "transfers" / f"{i:03d}" / "start.png") as b,
            ):
                pic_a = np.asarray(a, dtype=float)
                pic_b = np.asarray(b, dtype=float)
                mae = avg(abs(pic_a - pic_b))
                digest = hashlib.sha256(b.tobytes()).hexdigest()
                assert all(
                    x["pixels"] == (a.tobytes() == b.tobytes()) for x in old["arms"]
                )
            with np.load(
                c
                / ("archive" if reuse and i < 100 else "tracks")
                / f"{i:03d}/s2go/policy.npz",
                allow_pickle=False,
            ) as live_trace:
                assert digest == live_trace["digests"][0]
            scores = {"i": i, "xyz_mm": old["xyz_mm"], "mae": mae, "matched": []}
            for p, q in [(stored, live), (stored, serial), (serial, live)]:
                scores["matched"].append(
                    [
                        {
                            "last": cosine(u[0], v[0]),
                            "visual": cosine(u[1:], v[1:]),
                            "fp16": bool(
                                np.array_equal(u.astype("float16"), v.astype("float16"))
                            ),
                        }
                        for u, v in zip(p, q, strict=True)
                    ]
                )
            for tag in TAGS:
                v = predict[tag][:, j]
                scores[tag] = (
                    project(v[..., 1, :3] - v[..., 0, :3], g).round(9).tolist()
                )
            out.append(scores)
    return out, predict


def record(p, root, info, n, phase=None):
    folder = root / p
    r = read(info / (p.replace("/", "_") + ".json"))
    assert r["steps"] == n
    for k in ("contact_ms", "contact_off_floor_ms"):
        seq = r.pop(k)
        r[k] = [len(seq), seq[0] if seq else None, seq[-1] if seq else None]
    if p.split("/")[1].startswith("demo"):
        return r
    with np.load(folder / "policy.npz", allow_pickle=False) as trace:
        times = trace["ticks"]
        f = r.get("forced", 0)
        assert (phase is not None) == (f > 0)
        assert np.array_equal(trace["actions"][f:], trace["predictions"][f:])
        assert (np.diff(times.ravel()) > 0).all()
        if not phase:
            r["input_to_send_us"] = (
                np.rint((times[:, 2] - times[:, 0]) / 1000).astype(int).tolist()
            )
            r["prepared_to_send_us"] = (
                np.rint((times[:, 2] - times[:, 1]) / 1000).astype(int).tolist()
            )
        else:
            r.pop("wall_seconds")
    return r


def physics(c, g, rows, pred):
    owners = assignment(rows)
    data = []
    for j, row in enumerate(rows):
        i = row["i"]
        stem = f"{i:03d}"
        r = {
            "i": i,
            "split": row["division"],
            "source": row["source"],
            "pair": row["paths"][1]["names"],
        }
        r["replay"] = [
            record(stem + "/demo" + k, c / "demos", c / "ref", row["paths"][b]["n"])
            for b, k in enumerate(("stay", "go"))
        ]
        with np.load(c / "input/pairs" / (stem + ".npz"), allow_pickle=False) as sample:
            goal = sample["s1"][10, :3] - sample["s0"][10, :3]
            r["demo_mm"] = round(float(1000 * np.linalg.norm(goal)), 5)
            assert r["demo_mm"] > 1
        r["treatment"] = {}
        r["assisted"] = {}
        r["motion"] = {}
        for tag in TAGS:
            stay, go = tag + "stay", tag + "go"
            is_old = g is not None and i < 100 and tag == "s2"
            root = c / ("archive" if is_old else "tracks")
            check = c / ("old" if is_old else "checks")
            poses = []
            for b, k in enumerate((stay, go)):
                d = root / stem / k
                folder, cap, name = (
                    retained(g, i, b) if is_old else captured(c, owners[i], i, b, tag)
                )
                with (
                    np.load(d / "policy.npz", allow_pickle=False) as q,
                    np.load(d / "sim.npz", allow_pickle=False) as z,
                ):
                    assert np.array_equal(q["actions"][0], pred[tag][0, j, 1, 1, 1, b])
                    assert np.array_equal(q["states"], z["poses"][:-1])
                    assert np.array_equal(q["predictions"], q["actions"])
                    poses.append(z["poses"][10, :3].copy())
                    with np.load(
                        c / "sources" / (stem + ".npz"), allow_pickle=False
                    ) as h:
                        assert np.array_equal(
                            h["now"][b],
                            np.load(
                                cap / f"grid{stem}_{name}_000.npy", allow_pickle=False
                            ),
                        )
                    assert (folder / "complete.json").is_file()
            delta = poses[1] - poses[0]
            r["treatment"][tag] = {
                "stay": record(stem + "/" + stay, root, check, 60),
                "go": record(stem + "/" + go, root, check, 140),
                "mm": round(float(1000 * np.linalg.norm(delta)), 5),
                "alignment": round(float(project(delta, goal)), 7),
            }
        for tag in ASSISTED:
            r["assisted"][tag] = {}
            r["motion"][tag] = {
                t: read(
                    c
                    / "contact"
                    / (stem + "_" + tag + ("" if t == "self" else t) + "go.json")
                )
                for t in ("self", *STAGES)
            }
            for stage in STAGES:
                path = stem + "/" + tag + stage + "go"
                detail = record(path, c / "transfers", c / "helped", 140, phase=stage)
                cut = detail["forced"]
                with (
                    np.load(
                        c / "transfers" / path / "sim.npz", allow_pickle=False
                    ) as v,
                    np.load(
                        c / "demos" / stem / "demogo" / "sim.npz", allow_pickle=False
                    ) as ref,
                ):
                    assert np.array_equal(
                        v["motion"][: 5 * cut + 1], ref["motion"][: 5 * cut + 1]
                    )
                r["assisted"][tag][stage] = detail
        data.append(r)
    return data


def contrasts(c):
    from coverage_names import readouts
    from coverage_prompt import patterns, reduce

    root = c / "contrast"
    groups = readouts(c / "names_in", c / "conditions")
    archived = read(root / "groups.json")
    assert len(groups) == len(archived) == 30
    with np.load(root / "contrasts.npz", allow_pickle=False) as f:
        for g, x in zip(groups, archived, strict=True):
            assert g == {k: v for k, v in x.items() if k != "same_as_saved"}
            g["same_as_saved"] = x["same_as_saved"]
        for name in ("base", "one", "three", "shuffled"):
            x = f[name]
            assert x.shape == (30, 3, 2, 3, 2, 5) and np.isfinite(x).all()
            for r, q in zip(groups, x, strict=True):
                r["scores_" + name] = q.round(12).tolist()
    for q, seen in zip(groups, patterns(c), strict=True):
        q["combination"] = seen
    hint = read(c / "hint/log.json")
    with np.load(c / "hint/scores.npz", allow_pickle=False) as file:
        for i, (q, flags) in enumerate(
            zip(groups, read(c / "hint/flags.json"), strict=True)
        ):
            q["known_categories"] = flags
            assert file["blank"][i].round(12).tolist() == q["scores_three"]
            for name in ("category", "xy", "swapped"):
                q["scores_" + name] = file[name][i].round(12).tolist()
    assert hint["blank_max_change"] == 0
    return {
        "items": groups,
        "fitting": read(root / "log.json"),
        "language": reduce(c),
        "hint": hint,
    }


def carrying(c, rows):
    from coverage_carry import ARMS, verify

    out = []
    for row in rows:
        stem = f"{row['i']:03d}"
        entry = {"i": row["i"]}
        for tag, variant in ARMS:
            verify(c, stem, tag, variant)
            name = tag + variant
            path = stem + "/" + name + "carrygo"
            entry[name] = record(path, c / "carry", c / "placed", 140, phase="carry")
        out.append(entry)
    return out


def lighting(c, rows, baseline):
    owners = assignment(rows)
    audit = read(c / "colors/audit.json")
    out = []
    tests = ("s2fast", "w8fast", "repairfast", "s2slow", "repairslow")
    with np.load(c / "first/with_serial.npz", allow_pickle=False) as f:
        labels = {
            int(i): y for i, y in zip(f["ids"], f["target"].astype(float), strict=True)
        }
    for row, sample in zip(rows, baseline, strict=True):
        i = row["i"]
        assert sample["i"] == i
        stem = f"{i:03d}"
        summary = {"i": i, "train": row["division"] == "train"}
        digests = {}
        for stage in ("before", "linear"):
            (a,) = [q for q in audit["rows"] if q["i"] == i and q["mode"] == stage]
            assert a["replay"]
            digests[stage] = a["digest"]
            summary[stage] = {k: a[k] for k in ("mae", "external", "wrist", "exact")}
        with np.load(c / "input/pairs" / (stem + ".npz"), allow_pickle=False) as f:
            delta = f["s1"][10, :3] - f["s0"][10, :3]
            d = labels[i][1, :3] - labels[i][0, :3]
        with Image.open(c / "transfers" / stem / "start.png") as im:
            assert hashlib.sha256(im.tobytes()).hexdigest() == digests["before"]
        serial = np.load(c / "same" / (stem + ".npy"), allow_pickle=False)
        shared = {}
        for tag in tests:
            arms = {}
            action = []
            pose = []
            for j, b in enumerate(("stay", "go")):
                suffix = tag + b
                p = stem + "/" + suffix
                n = 140 if j else 60
                arms[b] = record(p, c / "light", c / "visual", n)
                saved = (
                    c / f"worker{owners[i]}/capture" / f"linear{stem}_{suffix}_000.npy"
                )
                h = np.load(saved, allow_pickle=False)
                assert np.array_equal(shared.setdefault(b, h), h)
                with np.load(c / "light" / p / "policy.npz", allow_pickle=False) as q:
                    assert q["digests"][0] == digests["linear"] and np.array_equal(
                        q["last"][0], h[0]
                    )
                    assert np.array_equal(q["actions"], q["predictions"])
                    if tag.endswith("slow"):
                        assert np.array_equal(
                            q["last"][::10].repeat(10, axis=0), q["last"]
                        )
                        with np.load(
                            c / "light" / stem / (tag[:-4] + "fast" + b) / "policy.npz",
                            allow_pickle=False,
                        ) as fast:
                            for key in ("states", "actions", "last", "digests"):
                                assert np.array_equal(q[key][0], fast[key][0])
                    with np.load(c / "light" / p / "sim.npz", allow_pickle=False) as z:
                        assert np.array_equal(z["poses"][:-1], q["states"])
                    pose.append(q["states"][10, :3])
                    action.append(q["actions"][0, :3])
            arms.update(
                mm=round(float(1000 * np.linalg.norm(pose[1] - pose[0])), 5),
                alignment=round(float(project(pose[1] - pose[0], delta)), 7),
                first=round(float(project(action[1] - action[0], d)), 8),
            )
            summary[tag] = arms
        summary["similarity"] = [
            [cosine(h[0], q[0]), cosine(h[1:], q[1:])]
            for h, q in zip(shared.values(), serial, strict=True)
        ]
        out.append(summary)
    return {"mujoco": audit["mujoco"], "rows": out}


def main(a):
    c = a.root
    rows = read(c / "input/pairs.json")
    items = read(c / "input/all.json")
    val = {
        "training": support(c, items),
        "offline": offline(c, items),
        "alternative": choices(c),
        "names": contrasts(c),
    }
    starts, pred = first_inputs(c, a.session, rows, a.grip is not None)
    val["start"] = starts
    val["cases"] = physics(c, a.grip, rows, pred)
    val["lighting"] = lighting(c, rows, val["cases"])
    from coverage_return import reduce as check_return

    check_return(
        c, rows, val["cases"], {f"{x['i']:03d}": x for x in val["lighting"]["rows"]}
    )
    from coverage_spatial import compact

    val["spatial"] = compact(c)
    val["carry"] = carrying(c, rows)
    from coverage_trace import compact as replay_predictions

    val["trace"] = replay_predictions(c, rows)
    val["lengths"] = read(c / "lengths.json")
    from coverage_focus import reduce as concentrated

    val["focus"] = concentrated(c, rows, val["lighting"])
    from coverage_reach import compact as reach

    val["reach"] = reach(c, rows)
    from coverage_replan import compact as replanned
    from coverage_schedule import compact as scheduled

    val["schedule"] = scheduled(c, rows)
    val["replan"] = replanned(c, rows)
    from coverage_feedback import compact as feedback

    val["feedback"] = feedback(c, rows)
    from coverage_refresh import compact as refresh

    val["refresh"] = refresh(c, rows)
    from coverage_cross import compact as crossed

    val["cross"] = crossed(c, rows)
    from coverage_route import compact as all_recaptured

    val["route"] = all_recaptured(c, rows)
    from coverage_batch import compact as batches

    val["batches"] = batches(c, rows, a.session)
    from coverage_unique import compact as unique

    val["unique"] = unique(c, rows, a.session)
    from coverage_cross import compact_layout

    val["batch_action"] = compact_layout(c, rows)
    from coverage_swap import compact as swap

    val["swap"] = swap(c)
    from coverage_balance import compact as balanced

    val["balance"] = balanced(c)
    from coverage_anchor import compact as anchor

    val["anchor"] = anchor(c, rows)
    from coverage_confirm import compact as confirmed
    from coverage_words import compact as words

    val["confirm"] = confirmed(c, rows)
    val["words"] = words(c)
    from coverage_sights import compact as sights
    from coverage_speed import compact as speed
    from coverage_watch import compact as watch

    val["sights"] = sights(c)
    val["watch"] = watch(c)
    val["speed"] = speed(c, rows)
    from coverage_relocate import compact as relocate

    val["relocate"] = relocate(c)
    from coverage_history import compact as history

    val["history"] = history(c, val["relocate"])
    from coverage_layers import compact as layer_checks

    val["layers"] = layer_checks(c, rows)
    a.out.write_bytes(
        gzip.compress(
            json.dumps(
                val, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode(),
            mtime=0,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "session", "grip", "out"):
        p.add_argument("--" + k, type=Path, required=k != "grip")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
