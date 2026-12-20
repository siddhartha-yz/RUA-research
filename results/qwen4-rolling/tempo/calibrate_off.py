"""An additional fairer no-thinking control: use the same labels and RGBs, refit the interface with thinking disabled."""

import argparse
from pathlib import Path

import numpy as np


def generate_data(a):
    from ground import Natural, generate

    def bank(conf):
        from collect import bank as lookup
        from compatibility import bank as matching

        for task, f, tag in (matching if conf.split == "cards" else lookup)(conf):
            assert tag == "low"
            yield task, f, "off"

    a.maximum = None
    a.both = True
    a.high = False
    a.style = "verify"
    a.count = 80 if a.split == "train" else 160
    generate(a, Natural(), bank)


def fit(a):
    from readiness import setup
    from state_fit import read

    rows = read(a.out / "verify" / "train") + read(a.out / "verify" / "cards")
    assert len(rows) == 720 and all(r["effort"] == "off" for r in rows)
    assert sum(r["family"] == "lookup" for r in rows) == 400
    assert sum(r["family"] == "cards" for r in rows) == 320
    assert all(r["ready"] for r in rows)
    result = setup(rows, "verify", "first", "paired", "all", 0.1, 1, 1)
    # No early branch is used for non-thinking inference.
    result["pickup"] = "mean16"
    result["disabled"] = True
    np.savez(a.out / "off.npz", **result)
    print(
        len(rows), sum(r["monitor"] == r["site"] for r in rows), result["place"].shape
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=("train", "cards", "fit"))
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--image-map", type=Path, default=Path("lookup.json"))
    args = p.parse_args()
    if args.split == "fit":
        fit(args)
    else:
        generate_data(args)
