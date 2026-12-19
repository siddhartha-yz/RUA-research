"""Capture control inputs and an independent open-name response at real three-goal forks."""

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from coverage_cases import read, save
from switch_goals import parse

ASK = "Object to pick up after putting the first item back (object name only):"
FORMS = ("uniform", "original")
PAIRS = ((0, 1), (0, 2), (1, 2))


def normalize(text):
    s = re.sub(r"[^a-z]+", " ", text.lower()).strip().removeprefix("the ")
    return {
        "chocolate pudding": "pudding",
        "alphabet soup": "soup can",
        "alphabet soup can": "soup can",
        "can of soup": "soup can",
        "bbq sauce": "barbecue sauce",
    }.get(s, s)


def make(a):
    from targets import inputs

    _, meta, z = inputs(
        argparse.Namespace(
            data=a.root / "prepared",
            source=a.root / "changed",
            features=a.root / "serial",
        )
    )
    paths = sorted((a.root / "changed").glob("train-*/targets/*.npz"))
    assert len(meta) == len(paths) == 378
    groups = defaultdict(list)
    for i, r in enumerate(meta):
        if r["suite"] == "libero_object":
            groups[r["family"]].append(i)
    assert len(groups) == 32
    a.inp.mkdir(parents=True, exist_ok=False)
    info, seen, yy, cond, local, age = [], set(), [], [], [], []
    for ids in groups.values():
        r = meta[ids[0]]
        assert len(ids) == 3 and all(meta[i] == r for i in ids)
        assert r["source"] not in seen
        seen.add(r["source"])
        if r["source_group"] == "dev":
            continue
        num = len(info)
        text, y, h = {}, {}, {}
        for u, (i, pair) in enumerate(zip(ids, PAIRS, strict=True)):
            path = paths[i]
            name = path.stem
            assert name.split("_")[1] == "".join(str(x) for x in pair)
            obs = path.parent.parent / "observations" / (name + ".json")
            q = read(obs)
            with Image.open(obs.with_suffix(".png")) as im:
                assert im.mode == "RGB" and im.size == (400, 200)
                if u == 0:
                    image = im.tobytes()
                    initial = q["initial"]
                    shutil.copyfile(obs.with_suffix(".png"), a.inp / f"{num:03d}.png")
                assert im.tobytes() == image and q["initial"] == initial
            for k in ("local", "age"):
                assert np.array_equal(z[k][i], z[k][ids[0]])
            for ix, b in enumerate(pair):
                line = q["new"][ix]
                assert text.setdefault(b, line) == line
                for d, k in ((y, "y"), (h, "h")):
                    v = z[k][i, ix]
                    assert np.array_equal(d.setdefault(b, v), v)
        goal = [parse(text[k]) for k in range(3)]
        assert len({obj for obj, _ in goal}) == 3
        info.append(
            {
                "train": r["source_group"] == "train",
                "source_type": r["source_group"],
                "initial": initial,
                "goals": goal,
                "offset": r["offset"],
                "uniform": [
                    f"Put it back first. Then place the {obj} {place}."
                    for obj, place in goal
                ],
                "original": [text[k] for k in range(3)],
            }
        )
        yy.append([y[k] for k in range(3)])
        cond.append([h[k] for k in range(3)])
        local.append(z["local"][ids[0]])
        age.append(z["age"][ids[0]])
    assert len(info) == 30 and sum(r["train"] for r in info) == 8
    assert len({q["initial"] for q in info}) > 1
    for train, count in ((True, 16), (False, 48)):
        assert (
            sum(
                r["goals"][a][1] == r["goals"][b][1]
                for r in info
                if r["train"] == train
                for a, b in PAIRS
            )
            == count
        )
    assert (np.array(local)[:, 15] < 0).all()
    save(a.inp / "items.json", info)
    np.savez_compressed(a.inp / "data.npz", y=yy, previous=cond, local=local, age=age)
    print("Checked three identical starts per source:", len(info))


def collect(a):
    from grip_query import Client, picture

    rows = read(a.inp / "items.json")
    a.out.mkdir(exist_ok=True, parents=True)
    log = a.out / "names.jsonl"
    c = Client(argparse.Namespace(model=a.model, capture=a.capture, out=log))
    try:
        count = 0
        for i, r in enumerate(rows):
            dest = a.out / f"{i:03d}.npz"
            if dest.exists():
                continue
            image = picture(a.inp / f"{i:03d}.png")
            data = {}
            for form in FORMS:
                table = []
                for b, text in enumerate(r[form]):
                    name = f"fork{i:03d}_{form}_{b}"
                    c.run(name, image, r["initial"], text)
                    report = c.run(name, image, r["initial"], text, "ask", ASK, 8, True)
                    assert (
                        report["diff"] == 0 and report["err"] == 0 and report["forced"]
                    )
                    h = np.load(a.capture / (name + "_raw.npy"), allow_pickle=False)
                    assert h.shape == (9, 2048) and np.isfinite(h).all()
                    table.append(h)
                    count += 1
                data[form] = np.stack(table)
            np.savez_compressed(dest, **data)
        print("Readouts completed", count, flush=True)
    finally:
        c.close()


def readouts(inp, out):
    import json

    lines = [json.loads(q) for q in (out / "names.jsonl").read_text().splitlines()]
    assert len(lines) == 360 and len({r["name"] for r in lines}) == 360
    scored = {r["name"]: r for r in lines if r["forced"]}
    rows = read(inp / "items.json")
    assert len(scored) == 180 and len(rows) == 30
    result = []
    for i, row in enumerate(rows):
        item = {k: row[k] for k in ("train", "offset", "source_type")}
        item["same_place"] = [
            row["goals"][a][1] == row["goals"][b][1] for a, b in PAIRS
        ]
        for form in FORMS:
            samples = [scored[f"fork{i:03d}_{form}_{b}_ask"] for b in range(3)]
            assert all(r["diff"] == 0 and r["err"] == 0 for r in samples)
            item[form] = [
                int(normalize(r["text"]) == row["goals"][b][0])
                for b, r in enumerate(samples)
            ]
        result.append(item)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inp", "model", "capture", "root", "out"):
        p.add_argument("--" + name, type=Path, required=name == "inp")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    (make if args.root else collect)(args)
