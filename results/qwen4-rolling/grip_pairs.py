"""Collect private pre-opening states. Only the two sentences and pixels go to the VLM."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from selection import split


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))


def prepare(session, pack, out):
    assert not out.exists()
    (out / "pairs").mkdir(parents=True)
    numbers = {v["key"]: i for i, v in enumerate(read(session / "plan.json"))}
    counts = Counter()
    groups = {}
    pairs = []
    for file in sorted((session / "prepared").glob("train-*/targets/*.npz")):
        folder = file.parents[1]
        key = file.stem
        with np.load(file, allow_pickle=False) as z:
            task, demo = str(z["task"]), int(z["demo"])
            division = split(task, demo)
            if division not in {"test", "novel"}:
                continue
            counts["heldout"] += 1
            a, b = z["actual"][:, :, 6]
            if not (z["past"][-1, 6] > 0 and (a < 0).any() and (b > 0).all()):
                continue
            counts["early"] += 1
            pre = z["past"].copy()
            hist = z["past_state"].copy()
        item = next(
            q for q in read(folder / "observations" / "inputs.json") if q["id"] == key
        )
        with np.load(
            folder / "physics" / (key + "_physics.npz"), allow_pickle=False
        ) as z:
            data = {"sim": z["sim"], "pre": pre, "hist": hist}
            assert np.array_equal(z["pre_actions"], pre)
        ticks, objects, phases, xyz = [], [], [], []
        for j in (0, 1):
            with np.load(
                pack / folder.name / "rollouts" / f"{key}_{j}.npz", allow_pickle=False
            ) as z:
                commands = z["past"][1:]
                k = int(np.flatnonzero(commands[:, 6] < 0)[0])
                assert np.sign(commands[k, 6]) == np.sign(z["a"][k, 6]) == -1
                assert np.array_equal(hist[-2:], z["state"][:2]) and np.array_equal(
                    pre[-1], z["past"][0]
                )
                ticks.append(k)
                objects.extend([json.loads(z["held"][s]) for s in [0, k]])
                phases.append(z["phase"][k].decode())
                xyz.append(z["state"][k + 1, :3])
                data[f"a{j}"] = commands.copy()
                data[f"s{j}"] = z["state"][1:].copy()
        if (
            len(objects[0]) != 1
            or not all(v == objects[0] for v in objects)
            or phases != ["release"] * 2
        ):
            continue
        assert ticks[0] < 10 <= ticks[1]
        source = groups.setdefault((task, demo), len(groups))
        n = len(pairs)
        row = {
            "i": n,
            "source": source,
            "id": key,
            "base": folder.name,
            "suite": task.split("/")[0],
            "original": numbers.get(key),
            "division": division,
            "task": task,
            "object": objects[0][0],
            "ticks": ticks,
            "initial": item["initial"],
            "new": item["new"],
            "xy_mm": round(1000 * float(np.linalg.norm((xyz[0] - xyz[1])[:2])), 3),
        }
        np.savez_compressed(out / "pairs" / f"{n:03d}.npz", **data)
        pairs.append(row)
    assert counts == {"heldout": 248, "early": 65} and len(pairs) == 46
    assert sum(x["suite"] == "libero_object" for x in pairs) == 23
    save(out / "pairs.json", pairs)
    print(counts, len(pairs), len(groups), Counter(x["suite"] for x in pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "pack", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    prepare(**vars(p.parse_args()))
