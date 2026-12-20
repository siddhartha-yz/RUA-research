"""Repeat the four corners of the placement test on two additional training seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
from cross_count import crossed, signatures
from report import get
from scene import frozen
from series import CROSS

from extract import export, save, summary


def fetch(base, old):
    sets = {}
    files = {}
    for seed in range(1, 4):
        weights = {
            k: summary(base / f"{k}{seed}" / "fit.json") for k in ("match", "pair")
        }
        for w in weights.values():
            assert (
                w["steps"] == 12000
                and w["seed"] == seed + 63194
                and w["episodes"] == 1176
            )
        files[seed] = weights
        new = {}
        for key in CROSS:
            part = f"twins/run{seed}/{key}"
            if seed != 1 or key.startswith("shift"):
                rs = export(base, [part], require_audit=True)[part]
            else:
                rs = []
            for r in rs:
                i, k, y = r["case"], r["at"], r["goal"]
                with np.load(base / part / f"t{k}" / str(i) / f"{y}.npz") as data:
                    assert (data["language"][:k, 2:] == 0).all()
                    assert (data["language"][k:, y + 2] == 1).all()
                    assert r["prefix"] == frozen(data["states"][: k + 1])[:16]
                    r.update(
                        command_prefix=frozen(data["actions"][:k])[:16],
                        prefix_hand=frozen(data["hand"][:k])[:16],
                        lifted_early=bool(data["checks"][:k, 3].any()),
                    )
            new[key] = rs
        sets[str(seed)] = {"runs": new}
    return {"studies": sets, "fits": files}


def score(x, old):
    result = {}
    groups = {}
    for seed, trial in x["studies"].items():
        book = {}
        for key in CROSS:
            rs = list(trial["runs"][key])
            if seed == "1":
                rs += [r for r in old["runs"][key] if r["at"] in (0, 4, 65)]
            ix = list(
                range(1300, 1316) if key.startswith("shift") else range(1200, 1224)
            )
            ticks = [0, 4, 65] if key[-1] == key[-2] else [4, 65]
            assert sorted((r["case"], r["at"], r["goal"]) for r in rs) == [
                (i, k, y) for i in ix for k in ticks for y in (3, 4)
            ]
            for r in rs:
                i = r["case"]
                assert groups.setdefault(i, r["reset"]) == r["reset"]
                assert len(signatures(r)) == 4
            book[key] = rs
        result[seed] = crossed({"runs": book})
    assert len(set(groups.values())) == len(groups) == 40
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--previous",
        type=Path,
        default=Path(__file__).with_name("additional_runs.json.gz"),
    )
    a = p.parse_args()
    old = get(a.previous)
    if a.root:
        data = fetch(a.root, old)
        score(data, old)
        save(a.out, data)
    else:
        result = score(get(a.out), old)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
