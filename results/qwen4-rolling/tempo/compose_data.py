"""Post-lift windows from exactly the five demonstrated source edges.

Preserve the original variable grasp, release and transport action sequences.
No actions, prompts, or success information from the evaluation domain are inputs.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scene import NEUTRAL


def paths(root):
    for name, start, n in (("teach", 50, 96), ("jitter", 200, 180)):
        for i in range(start, start + n):
            folder = root / name / f"{i:05d}"
            hits = []
            for f in sorted((root / "routes" / f"{i:05d}").glob("[0-9].json")):
                r = json.loads(f.read_bytes())
                assert r["i"] == i and r["upright"] and r["render"]
                if r["success"] and r["index"] < 3:
                    hits.append(f)
            assert len(hits) <= 1
            same = []
            for label in range(5):
                path = folder / f"{label}.json"
                meta = json.loads(path.read_bytes())
                assert (
                    meta["idx"] == i and meta["label"] == label and meta["chunk"] == 5
                )
                same.append((meta["initial"], meta["start"], meta["image"]))
                if label == 3:
                    if hits:
                        yield hits[0].with_suffix(".npz"), label
                elif meta["success"] and (label != 4 or hits):
                    yield path.with_suffix(".npz"), label
            assert len(set(same)) == 1


def episode(path, label):
    with np.load(path) as z:
        xyz = z["states"]
        hand = z["hand"]
        act = z["actions"].astype("f")
        flags = z["checks"]
        init = z["init"]
    item = int(label >= 3)
    p = (10, 24)[item]
    n = len(act)
    assert flags[-1, 9 + label] and len(xyz) >= n and hand.shape == (n, 9)
    lift = int(np.flatnonzero(flags[:, 2 + item])[0]) + 1
    # A few successful demonstrations close the gripper once more after
    # putting the item down. Use the first transition into the open command
    # after lifting. Keep all later actions in the unmodified data.
    assert act[lift - 1, 6] > 0
    idx = np.flatnonzero(act[lift:, 6] <= 0)
    release = lift + int(idx[0]) - 1 if len(idx) else n - 1
    assert lift - 1 <= release < n
    tray = xyz[:n, 31:34]
    obj = xyz[:n, p : p + 3]
    prev = np.vstack([NEUTRAL, act[:-1]])
    drift = hand[:, :3] - np.vstack([hand[0, :3], hand[:-1, :3]])
    return {
        "goal": np.full(n, label),
        "carried": obj,
        "plate": tray,
        "hand": hand,
        "prior": prev,
        "motion": drift,
        "actions": act,
        "lift": np.full(n, lift),
        "index": np.arange(n),
        "release": np.full(n, release),
        "total": np.full(n, n),
        "signature": np.frombuffer(
            hashlib.sha256(init.tobytes()).digest(), dtype=np.uint8
        )[None],
    }


def run(a):
    groups = {}
    count = []
    fixed = None
    link = hashlib.sha256()
    for root in a.sources:
        offset = sum(count)
        count.append(0)
        for path, k in paths(root):
            e = episode(path, k)
            if k == 3:
                fixed = e
            if k == 4:
                assert fixed is not None and np.array_equal(
                    e["signature"], fixed["signature"]
                )
                np.testing.assert_array_equal(e["actions"][:4], fixed["actions"][:4])
                fixed = None
            link.update(e["signature"].tobytes())
            link.update(e["actions"].tobytes())
            e["episode"] = np.full_like(e["goal"], offset + count[-1])
            for name, v in e.items():
                groups.setdefault(name, []).append(v)
            count[-1] += 1
            if not count[-1] % 250:
                print(root, count[-1], flush=True)
    d = {k: np.concatenate(seq) for k, seq in groups.items()}
    assert count == [1308, 1324] and len(d["actions"]) == 287812
    assert np.bincount(d["goal"][d["index"] == 0]).tolist() == [542, 544, 540, 503, 503]
    print(count, link.hexdigest(), flush=True)
    np.savez(a.out, **d)
    for k in range(5):
        take = (d["index"] == d["release"]) & (d["goal"] == k)
        h = d["hand"][take, :3]
        delta = h - d["carried"][take]

        def s(x):
            return np.round(1000 * np.median(x, axis=0), 1).tolist()

        print(k, take.sum(), s(h), s(delta), s(h - d["plate"][take]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    run(p.parse_args())
