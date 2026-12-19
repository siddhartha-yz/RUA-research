"""Check the previous 306-pair action diagnostic and export only the object-pair signs."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from switch_goals import inspect, publish, replay
from switch_goals_check import read, validate


def run(session, clean, train, batch, output):
    rows, groups = inspect(session)
    ix = groups["object"]
    families = {r[0] for r in rows}
    paths = [
        p
        for p in sorted((session / "changed").glob("train-*/targets/*.npz"))
        if p.stem.split("_")[0] in families
    ]
    entries = json.loads((batch / "labels.json").read_text())
    assert [e["index"] for e in entries[24:]] == ix
    with np.load(batch / "saved.npz", allow_pickle=False) as z:
        for j, i in enumerate(ix):
            with np.load(
                clean / "alternatives" / paths[i].name, allow_pickle=False
            ) as h:
                assert np.array_equal(h["h"], z["first"][j + 24])
    data = replay(clean, train, rows)
    assert data.shape == (2, 3, 2, 3, 306, 6)
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d) / "rows.json.gz"
        publish(rows, groups, data, temp)
        here = Path(__file__).parent
        validate(read(temp), read(here / "switch_moments.json.gz")["shared"])
    # Full, mean over training seeds after the mean over action noise draws.
    dot = data[1, :, 0].mean(0)[:, :, 2][:, ix]
    assert dot.shape == (3, 106)
    assert np.all(dot != 0)
    assert (dot > 0).sum(1).tolist() == [47, 50, 53]
    obj = {"signs": np.sign(dot.T).astype(int).tolist()}
    with output.open("x") as f:
        json.dump(obj, f)
    print("Reproduced object-pair action wins:", (dot > 0).sum(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("session", "clean", "train", "batch", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(a.session, a.clean, a.train, a.batch, a.out)
