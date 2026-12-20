"""Fit the site projection on the same window as the item. No test or development data."""

import argparse
from pathlib import Path

import numpy as np
from readiness import validate
from state_fit import fit, read, samples


def train(source, weights, target):
    rows = read(source / "train") + read(source / "cards")
    assert len(rows) == 720
    validate(rows)
    with np.load(weights) as z:
        base = {k: z[k] for k in z.files}
    assert int(base["history"]) == 16 and not base.get("temporal_site", False)
    for phase in ("answer", "interval16"):
        x, y, _ = samples(rows, phase, "site")
        assert len(x) == 718
        w, b = fit(x, y, float(base["reg"]))
        if phase == "answer":
            for u, v in ((w, base["place"]), (b, base["b0"])):
                np.testing.assert_allclose(u, v, atol=0.000001)
        else:
            base.update(place=w, b0=b, temporal_site=True)
    np.savez(target, **base)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    train(a.source, a.weights, a.target)
