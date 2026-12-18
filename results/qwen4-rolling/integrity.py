"""Check controller restarts, shared initial motion and camera deadlines from archived runs."""

import argparse
import json
from pathlib import Path

import numpy as np


def measure(rows):
    fs = [f for r in rows for f in r["frames"]]
    q = [r for r in rows if not r["mode"].startswith("bit")]
    vf = [f for r in q for f in r["frames"]]
    return {
        "windows": len(rows),
        "all_encoded": len(fs),
        "all_le_100ms": sum(f["total"] <= 100 for f in fs),
        "full_feature_windows": len(q),
        "full_feature_offered": 9 * len(q),
        "full_feature_encoded": len(vf),
        "full_feature_le_100ms": sum(f["total"] <= 100 for f in vf),
        "full_feature_ready_by_boundary": sum(
            f["end"] <= 100 * (f["frame"] + 1) for f in vf
        ),
        "full_feature_encode_ms_p50_p95": np.round(
            np.percentile([f["total"] for f in vf], [50, 95]), 4
        ).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path("."), type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    result = {}
    initials = {}
    old_starts = {}
    for n, tag in enumerate(["live", "fast", "uncached", "restored"], 1):
        root = a.root / f"paired{n}"
        rows = list(map(json.loads, (root / "live.jsonl").read_text().splitlines()))
        expected = [192, 288, 288, 384][n - 1]
        assert len(rows) == expected and len({r["label"] for r in rows}) == expected
        first = {}
        for r in rows:
            i = r["index"]
            with np.load(root / (r["label"] + ".npz"), allow_pickle=False) as z:
                assert np.isclose(z["dt"], 0.02) and z["physics_dt"] == 0.002
                m = z["motion"]
                assert m.shape[0] == 51 and np.isfinite(m).all()
            assert np.array_equal(initials.setdefault(i, m[0]), m[0])
            key = i, r["mode"].split("/")[0]
            assert r["compute"][0]["version"] == -1
            assert np.array_equal(first.setdefault(key, m[:6]), m[:6])
            if n < 4:
                assert np.array_equal(old_starts.setdefault(key, m[:6]), m[:6])
        assert len(initials) == 24
        result[tag] = {
            **measure(rows),
            "distinct_starts": len(initials),
            "groups_by_start_and_head": len(first),
            "same_initial_state": True,
            "same_first_100ms_within_group": True,
        }
    a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
