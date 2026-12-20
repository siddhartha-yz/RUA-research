"""Check first-use decisions. With private data, feed states directly without a stop index."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from hazard import Hazard, summary
from report import get
from state_fit import read

from extract import save


def first(model, states):
    model.reset()
    for i, x in enumerate(states, 1):
        y = model.observe(x)
        if y is not None:
            return i, int(model.proposal(y)[0].argmax())
    return None, None


def export(folder, source):
    held = read(source / "dev") + read(source / "points")
    training = read(source / "train") + read(source / "cards")
    assert len(held) == 145 and len(training) == 720
    for f in (
        lambda r: hashlib.sha256(r["h"][0].tobytes()).digest(),
        lambda r: hashlib.sha256(r["h"].tobytes()).digest(),
        lambda r: (r["family"], r["case"], r["pair"]),
    ):
        a = {f(r) for r in held}
        b = {f(r) for r in training}
        assert len(a) == 145 and not a & b
    out = get(folder / "fits.json")
    for name, entry in out.items():
        path = folder / (name + ".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest()[:16] == entry["hash"]
        model = Hazard(path)
        for r, v in zip(held, get(path.with_suffix(".json")), strict=True):
            i, k = first(model, r["h"])
            assert (i, k) == (v["at"], v["predicted"])
            assert 0 < i < r["think_end"] == v["stop"] and r["object"] == v["target"]
        entry["rows"] = get(path.with_suffix(".json"))
    return out


def recount(data):
    assert len(data) == 6
    out = {}
    reference = None
    for name, row in data.items():
        records = row["rows"]
        assert len(records) == 145
        ids = [
            (r["family"], r["case"], r["pair"], r["target"], r["stop"]) for r in records
        ]
        if reference is None:
            reference = ids
        assert len(set(ids)) == 145 and ids == reference
        for r in records:
            assert 16 <= r["at"] < r["stop"] and not r["at"] % 8
            assert r["correct"] == (r["predicted"] == r["target"])
            assert r["ahead"] == r["stop"] - r["at"]
        s = summary(records)
        assert s == row["dev"]
        out[name] = {
            "correct": sum(r["correct"] for r in records),
            "n": len(records),
            "dispatch": s["dispatch"],
            "all": s,
            "earliest_margin": int(np.min([r["ahead"] for r in records])),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--source", type=Path, default=Path("depth/verify"))
    a = p.parse_args()
    if a.folder:
        save(a.out, export(a.folder, a.source))
    print(json.dumps(recount(get(a.out)), sort_keys=True, indent=1, allow_nan=False))
