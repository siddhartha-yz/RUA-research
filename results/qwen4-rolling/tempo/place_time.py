"""Can the immediately preceding states supply a location before the first answer word?

Use the same 718 active training records and the old linear probe estimator.
This ablation is post-hoc. Stored means cover the last 16 states, including the answer.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from motor_map import Latent
from report import get
from state_fit import fit
from word_probe import SETS

from extract import read, save


def input_vectors(root, split):
    a = []
    for f in sorted((root / SETS[split]).rglob("*.json")):
        d = read(f)
        if split in ("train", "cards"):
            if not d["ready"]:
                continue
            with np.load(f.with_suffix(".npz")) as z:
                h = z["h"].astype("f")
                k = d["stop"]
                assert k >= 0
                x = np.r_[h[k], h[max(0, k - 15) : k + 1].mean(0)]
        else:
            j = next(
                (
                    j
                    for j, e in enumerate(d["signals"])
                    if e["stage"] == "dest" and e["active"]
                ),
                None,
            )
            if j is None:
                continue
            k = d["signals"][j]["token"] - 1
            with np.load(f.with_suffix(".npz")) as z:
                x = z["activations"][j]
        a.append((x, d["goal"], min(16, k + 1)))
    h, y, n = map(np.asarray, zip(*a, strict=True))
    assert h.shape[1] == 4096
    n = n[:, None]
    assert n.min() >= 1
    x, q = np.split(h.astype("d"), 2, axis=1)
    before = (q * n - x) / np.maximum(n - 1, 1)
    return {"answer": x, "mean": q, "previous": before, "goal": y, "n": n}


def act(v, head, methods):
    out = {}
    ob = v["mean"] @ head.i.T + head.bi
    for mode, (source, w, b) in methods.items():
        u = v[source]
        loc = u @ w.T + b
        s = loc[:, [0, 1, 2, 3, 2]] + ob[:, [0, 0, 0, 1, 1]]
        out[mode] = (s.argmax(1), loc.argmax(1))
    return out


def run(a):
    words = get(a.word)
    head = Latent(a.root / "depth/smooth.npz", factor=True)
    banks = {k: input_vectors(a.root, k) for k in words}
    tr = {
        k: np.concatenate([banks[s][k] for s in ("train", "cards")])
        for k in banks["train"]
    }
    y = tr["goal"]
    assert len(y) == 718
    place = np.where(y == 4, 2, y)
    models = {}
    for key in ["answer", "mean", "previous"]:
        w, b = fit(tr[key], place, 0.1)
        models[key] = (key, w, b)
        if key == "answer":
            np.testing.assert_allclose(w, head.u, atol=1e-6)
            np.testing.assert_allclose(b, head.bu, atol=1e-6)
    result = {}
    for k, v in banks.items():
        r = words[k]
        predictions = act(v, head, models)
        assert len(v["goal"]) == len(r)
        assert np.array_equal(v["goal"], [w["goal"] for w in r])
        assert np.array_equal(predictions["answer"][0], [w["selected"] for w in r])
        result[k] = [
            {
                **row,
                "states": int(v["n"][i, 0]),
                "variants": {
                    name: [int(z[i]), int(p[i])] for name, (z, p) in predictions.items()
                },
            }
            for i, row in enumerate(r)
        ]
    save(a.out, result)


def report(data):
    stats = {}
    for k, g in data.items():
        by = {}
        for w, grp in [
            ("all", g),
            ("rack", [x for x in g if x["form"] == 3]),
            ("wine", [x for x in g if x["form"] == 4]),
        ]:
            cases = {}
            for which in ("answer", "mean", "previous"):
                s = [v["variants"][which] for v in grp]
                cases[which] = [
                    sum(v["goal"] == p[0] for v, p in zip(grp, s, strict=True)),
                    sum(v["truth"] == p[1] for v, p in zip(grp, s, strict=True)),
                ]
            cases.update(
                n=len(grp),
                short=sum(x["states"] < 16 for x in grp),
                place_correct=sum(x["monitor"] == x["truth"] for x in grp),
            )
            by[w] = cases
        stats[k] = by
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--word", type=Path)
    a = p.parse_args()
    if a.root is not None:
        run(a)
    else:
        print(json.dumps(report(get(a.out)), indent=2, sort_keys=True))
