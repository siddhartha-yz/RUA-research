"""Private evaluation-only dump of recorded simulator states for the fixed plan."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

from extract import load, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "pack": "pack",
        "plan": "plan.json",
        "data": "prepared",
        "shards": "shards",
        "dest": "reference_tail",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    a = ap.parse_args()
    meta = pairs.load_index("manifest.json", pairs.MANIFEST_HASH, a.shards)
    table = {
        hashlib.sha256(row["family_id"].encode()).hexdigest()[:24]: row
        for row in meta["pairs"]
        if row["paradigm"] == "direct_switch"
    }
    items = json.loads(a.plan.read_text())
    a.dest.mkdir(parents=True, exist_ok=False)
    for i, item in enumerate(items):
        key, folder = item["key"], item["folder"]
        pair = table[key]
        fork = int(pair["fork"]["physics_fork_tick"])
        with np.load(a.data / folder / "physics" / (key + "_physics.npz")) as f:
            initial = f["sim"][-1]
        with tarfile.open(a.shards / (folder + ".tar"), "r:") as tar:
            for b, label in enumerate(("reference", "intervention")):
                sample = load(tar, pair["branches"][label])
                sim = sample["sim"][fork:]
                assert np.array_equal(sim[0], initial)
                with np.load(a.pack / folder / "rollouts" / f"{key}_{b}.npz") as z:
                    assert len(sim) == len(z["a"]) + 1
                    assert np.array_equal(z["past"][1:], sample["past"][fork:])
                np.savez_compressed(a.dest / f"{i:03d}_{b}.npz", sim=sim)
    assert len(list(a.dest.glob("*.npz"))) == 48


if __name__ == "__main__":
    main()
