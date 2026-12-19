"""Reconstruct the exact examples and the subset used for autonomous control."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from selection import split


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    with p.open("x") as f:
        json.dump(d, f, allow_nan=False)


def records(prepared, pack, out, reference):
    out.mkdir(parents=True, exist_ok=False)
    (out / "pairs").mkdir()
    original = {x["id"]: x for x in read(reference / "pairs.json")}
    items = []
    scenes = {}
    ntrain = 0
    for base in sorted(prepared.glob("train-*")):
        words = {q["id"]: q for q in read(base / "observations/inputs.json")}
        for f in sorted((base / "targets").glob("*.npz")):
            key = f.stem
            with np.load(f, allow_pickle=False) as src:
                task = str(src["task"])
                demo = int(src["demo"])
                div = split(task, demo)
                pos = ntrain if div == "train" else None
                ntrain += div == "train"
                pre = src["past"].copy()
                hist = src["past_state"].copy()
                actual = src["actual"].copy()
            suite = task.split("/")[0]
            pair = words[key]
            starts = []
            paths = {}
            directions = []
            for b in range(2):
                roll = pack / base.name / "rollouts" / f"{key}_{b}.npz"
                with np.load(roll, allow_pickle=False) as q:
                    assert task == str(q["task"]) and demo == int(q["demo"])
                    commands = q["past"][1:].copy()
                    assert np.array_equal(commands[:10], actual[b])
                    assert q["mask"].all()
                    paths[f"a{b}"] = commands
                    paths[f"s{b}"] = q["state"][1:].copy()
                    held = [json.loads(p) for p in q["held"]]
                    start = held[0]
                    starts.append(start)
                    names = list(dict.fromkeys(n for l in held for n in l))
                    phase = q["phase"].astype(str)
                    opening = np.flatnonzero(commands[:, 6] < 0)
                    tick = int(opening[0]) if len(opening) else None
                    directions.append(
                        {
                            "names": names,
                            "n": len(commands),
                            "tick": tick,
                            "release": bool(
                                tick is not None
                                and held[tick] == start
                                and phase[tick] == "release"
                            ),
                            "still": int(np.isin(phase, ["hold", "idle"]).sum()),
                            "second": next(
                                (
                                    t
                                    for t, h in enumerate(held)
                                    if len(names) == 2 and names[1] in h
                                ),
                                None,
                            ),
                        }
                    )
            assert starts[0] == starts[1]
            switch = bool(len(starts[1]) == 1 and len(directions[1]["names"]) == 2)
            row = {
                "id": key,
                "suite": suite,
                "task": task,
                "base": base.name,
                "division": div,
                "source": scenes.setdefault((task, demo), len(scenes)),
                "pos": pos,
                "initial": pair["initial"],
                "new": pair["new"],
                "start": starts[1],
                "paths": directions,
                "switch": switch,
            }
            if suite == "libero_object" and switch:
                assert pre[-1, 6] > 0 and directions[0]["names"] == starts[1]
                assert directions[1]["names"][0] == starts[1][0]
                ticks = [d["tick"] for d in directions]
                row["main"] = bool(
                    ticks[0] < 10 <= ticks[1]
                    and all(d["release"] for d in directions)
                    and (actual[1, :, 6] > 0).all()
                )
                row["ticks"] = ticks
                row["object"], row["target"] = directions[1]["names"]
                if div in ("test", "novel"):
                    assert (key in original) == row["main"]
                if row["main"] and div != "dev":
                    if div == "train":
                        i = 100 + sum(
                            q["division"] == "train" and "i" in q for q in items
                        )
                    else:
                        i = original[key]["i"]
                        for k in ["task", "base", "initial", "new", "object", "ticks"]:
                            assert row[k] == original[key][k]
                    row["i"] = i
                    with np.load(
                        base / "physics" / (key + "_physics.npz"), allow_pickle=False
                    ) as z:
                        sim = z["sim"]
                        assert np.array_equal(pre, z["pre_actions"])
                    values = {"sim": sim, "hist": hist, "pre": pre, **paths}
                    if div != "train":
                        with np.load(
                            reference / "pairs" / f"{i:03d}.npz", allow_pickle=False
                        ) as z:
                            assert all(
                                np.array_equal(v, z[k]) for k, v in values.items()
                            )
                    np.savez_compressed(out / "pairs" / f"{i:03d}.npz", **values)
            items.append(row)
    assert ntrain == 453 and len(items) == 759
    selected = [r for r in items if "i" in r]
    cnt = Counter(r["division"] for r in selected)
    assert cnt == {"train": 19, "test": 8, "novel": 5}, cnt
    assert len({r["source"] for r in selected}) == 32
    assert (
        len(
            {
                (
                    np.load(out / "pairs" / f"{r['i']:03d}.npz", allow_pickle=False)[
                        "sim"
                    ][-1]
                ).tobytes()
                for r in selected
            }
        )
        == 32
    )
    save(out / "all.json", items)
    save(out / "pairs.json", sorted(selected, key=lambda r: r["i"]))
    print("pairs", len(items), "train", ntrain, "main", cnt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prepared", "pack", "out", "reference"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    records(**vars(p.parse_args()))
