"""Language only. Can the model resolve which side of a real photograph holds the new object?"""

import argparse
import json
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_names import FORMS, PAIRS

KINDS = ("name", "locate", "explicit")


def prompts(cases, places):
    for i, (case, point) in enumerate(zip(cases, places, strict=True)):
        assert point["i"] == i
        for m, (u, v) in enumerate(PAIRS):
            if case["goals"][u][1] != case["goals"][v][1]:
                continue
            d = np.subtract(point["xy"][v], point["xy"][u])
            axis = int(np.argmax(abs(d)))
            assert d[axis] != 0
            words = tuple(case["goals"][k][0] for k in (u, v))
            left, right = sorted(words)
            opts = (("Further left", "Further right"), ("Higher up", "Lower down"))[
                axis
            ]
            neutral = f"In the left camera image, compare the {left} and the {right}. "
            for form in FORMS:
                for b, k in enumerate((u, v)):
                    target = words[b]
                    geometry = b if d[axis] > 0 else 1 - b
                    for kind in KINDS:
                        if kind == "name":
                            start = "After putting the original object back, which one does the latest instruction ask me to pick up?"
                            options = (left, right)
                            correct = options.index(target)
                        else:
                            label = (
                                "the " + target
                                if kind == "explicit"
                                else "the object requested after putting the original one back"
                            )
                            start = (
                                neutral
                                + f"Where is {label} relative to the other of these two in this image?"
                            )
                            options = opts
                            correct = geometry
                        for rev in (0, 1):
                            name = f"side{i:03d}_{m}_{form}_{k}_{kind}_{rev}"
                            prompt = (
                                start
                                + f"\nA. {options[rev]}.\nB. {options[1 - rev]}.\nMy choice:"
                            )
                            yield {
                                "i": i,
                                "slot": m,
                                "form": form,
                                "k": k,
                                "kind": kind,
                                "rev": rev,
                                "name": name,
                                "prompt": prompt,
                                "correct": correct ^ rev,
                            }


def observe(a):
    from grip_query import Observe, picture

    root = a.root
    cases = read(root / "names_in/items.json")
    points = read(root / "places/points.json")
    observer = Observe(a.model, a.capture)
    out = root / "sides"
    out.mkdir(exist_ok=True)
    file = out / f"worker{a.worker}.jsonl"
    todo = [
        t for j, t in enumerate(prompts(cases, points)) if (j // 24) % 3 + 1 == a.worker
    ]
    assert len(todo) == (528 if a.worker == 1 else 504)
    done = set()
    if file.is_file():
        done = {json.loads(s)["name"] for s in file.read_text().splitlines()}
    prev = None
    print("Expected", len(todo), flush=True)
    try:
        with file.open("a") as stream:
            for t in todo:
                tag = t["name"]
                if tag in done:
                    continue
                i = t["i"]
                if i != prev:
                    img = picture(root / f"names_in/{i:03d}.png")
                    q = cases[i]
                    with np.load(
                        root / f"conditions/{i:03d}.npz", allow_pickle=False
                    ) as f:
                        original = {key: f[key] for key in FORMS}
                    prev = i
                form = t["form"]
                b = t["k"]
                result = observer.request(
                    tag, img, q["initial"], q[form][b], t["prompt"], 1, True
                )
                h = np.load(a.capture / (tag + ".npy"), allow_pickle=False)
                assert np.array_equal(h, original[form][b]) and result["forced"]
                assert result["len"] == 1
                result["diff"] = 0
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                done.add(tag)
                if len(done) % 24 == 0:
                    print("Done", len(done), flush=True)
        assert done == {t["name"] for t in todo}
    finally:
        observer.s.close()


def compact(c):
    cases = read(c / "names_in/items.json")
    places = read(c / "places/points.json")
    answers = {}
    for j in range(1, 4):
        for line in (c / f"sides/worker{j}.jsonl").read_text().splitlines():
            r = json.loads(line)
            assert r["diff"] == 0 and r["name"] not in answers
            answers[r["name"]] = r
    assert len(answers) == 1536
    data = {}
    for t in prompts(cases, places):
        i, m = t["i"], t["slot"]
        point = places[i]
        u, v = PAIRS[m]
        diff = abs(np.subtract(point["xy"][v], point["xy"][u]))
        axis = int(np.argmax(diff))
        first, second = sorted((u, v), key=lambda k: cases[i]["goals"][k][0])
        before = point["xy"][first][axis] < point["xy"][second][axis]
        row = data.setdefault(
            (i, m),
            {
                "i": i,
                "slot": m,
                "train": cases[i]["train"],
                "axis": axis,
                "lex_first_before": before,
                "gap": int(max(diff)),
                "vis": min(point["pixels"][k] for k in (u, v)),
                "original": {},
                "uniform": {},
            },
        )
        r = answers.pop(t["name"])
        a, b, c1, d = r["scores"]
        q = [float(np.logaddexp(a, c1)), float(np.logaddexp(b, d))]
        target = t["correct"]
        delta = q[target] - q[1 - target]
        logs = np.array(r["scores"], float)
        mass = float(r["mass"] * np.exp(logs).sum() / np.exp(logs[:2]).sum())
        assert 0 <= mass < 1.001
        picked = int(r["picked"] % 2 == target) if r["picked"] >= 0 else -1
        row[t["form"]].setdefault(t["kind"], []).append(
            [round(delta, 8), picked, round(mass, 8)]
        )
    assert len(data) == 64 and not answers
    return {
        "pairs": list(data.values()),
        "reference": read(c / "places/goals.json"),
        "images": [
            {
                "mae": round(q["mae"], 5),
                "drift_mm": round(q["drift_mm"], 5),
                "min_lift_mm": round(min(q["raised"]) * 1000, 3),
                "min_visible": min(q["pixels"]),
                "age": q["age"],
            }
            for q in places
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "capture", "model"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--worker", type=int, choices=(1, 2, 3), required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    observe(p.parse_args())
