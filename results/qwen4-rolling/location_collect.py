"""Build an anonymous, independently scorable export from the private simulation directory."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from coverage_balance import verify
from coverage_cases import read
from coverage_swap import directory, records
from location_replay import ESTIMATED, FOLLOWUP, MODES


def collect(c, work, followup=False, estimated=False):
    order = records(c)
    meta = read(work / "config.json")
    assert meta["order"] == [r["tag"] for r in order]
    assert meta["train"] == [i for i, d in enumerate(verify(c)) if d["used"]]
    logs = [read(work / (k + ".json")) for k in MODES]
    assert [v["tag"] for v in logs] == list(MODES)
    modes = MODES
    if followup:
        assert read(work / "followup/config.json") == meta
        logs.extend([read(work / "followup" / (k + ".json")) for k in FOLLOWUP])
        modes += FOLLOWUP
        assert [v["tag"] for v in logs] == list(modes)
        assert all(v["norm"] == logs[5]["norm"] for v in logs[6:])
    estimate = {}
    weak = {}
    if estimated:
        assert followup
        modes += ESTIMATED
        estimate = read(work / "estimated/fit.json")
        assert np.array(estimate["dxy"]).shape == (64, 2, 2, 2)
        weak = read(work / "weak/fit.json")
        assert weak["cv_by_source_mm"] == estimate["cv_by_source_mm"]
        assert weak["grid"] == estimate["grid"]
        assert np.array(weak["dxy"]).shape == (64, 2, 2, 2)
    for j, seed in enumerate(meta["seeds"]):
        assert all(v["fit"][j]["seed"] == seed for v in logs)
        assert len({v["fit"][j]["rng"] for v in logs}) == 1
    with np.load(c / "names_in/data.npz", allow_pickle=False) as z:
        hand = z["local"][:, :2]
    rows = []
    for j, q in enumerate(order):
        tag = q["tag"]
        directory_q = directory(c, q)
        views = read(directory_q / "view.json")
        targets = np.array([v["xyz"] for v in views])[..., :2]
        assert np.array_equal(targets[0], targets[1, ::-1])
        dxy = 1000 * (targets[0] - hand[q["i"]])
        with np.load(directory_q / "end.npz", allow_pickle=False) as f:
            demos = f["demo"][:, :2]
        outputs, start = [], None
        for name in modes:
            with np.load(work / "run" / name / (tag + ".npz"), allow_pickle=False) as f:
                assert f["mode"].item() == name and f["tag"].item() == tag
                if start is None:
                    start = f["begin"][:2]
                assert np.array_equal(start, f["begin"][:2])
                assert f["ends"].shape == (3, 4, 2, 2, 3)
                outputs.append(f["ends"][..., :2])
        offset = 1000 * (start - hand[q["i"]])
        assert np.linalg.norm(offset) <= views[0]["hand_mm"] + 1e-6
        rows.append(
            {
                "tag": tag,
                "train": q["train"],
                "used": j in meta["train"],
                "requests": q["ids"],
                "names": q["names"],
                "dxy": dxy.round(7).tolist(),
                "reset_minus_feature": offset.round(7).tolist(),
                "demo_mm": demos.round(7).tolist(),
                "move_mm": np.array(outputs).round(7).tolist(),
            }
        )
    return {
        "config": meta,
        "modes": modes,
        "training": logs,
        "rows": rows,
        "estimate": estimate,
        "weak": weak,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--followup", action="store_true")
    p.add_argument("--estimated", action="store_true")
    p.add_argument("--output", type=Path, default=Path("location_rows.json.gz"))
    a = p.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    data = collect(a.root, a.work, a.followup, a.estimated)
    b = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    a.output.write_bytes(gzip.compress(b, mtime=0))
