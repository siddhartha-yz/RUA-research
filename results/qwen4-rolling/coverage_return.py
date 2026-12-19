"""Post hoc: did 'on the floor' put the first object near its own original location?"""

import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np

from coverage_cases import read, save


def states(a):
    from extract import load, pairs

    index = pairs.load_index(
        "manifest.json", pairs.MANIFEST_HASH, a.session / "changed"
    )
    shards = pairs.load_index("shards.json", pairs.SHARDS_HASH, a.session / "changed")[
        "shards"
    ]
    by_id = {
        hashlib.sha256(q["family_id"].encode()).hexdigest()[:24]: q
        for q in index["pairs"]
        if q["paradigm"] == "direct_switch"
    }
    c = a.root
    plans = read(c / "input/pairs.json")
    base = c / "origins"
    base.mkdir(exist_ok=True)
    total = 0
    for q in shards[6:12]:
        path = a.shards / Path(q["path"]).name
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == q["sha256"]
        with tarfile.open(path, mode="r:") as archive:
            for row in plans:
                if row["base"] != q["id"]:
                    continue
                rec = by_id[row["id"]]
                k = rec["fork"]["physics_fork_tick"]
                with np.load(
                    c / f"input/pairs/{row['i']:03d}.npz", allow_pickle=False
                ) as pair:
                    for b, branch in enumerate(("reference", "intervention")):
                        src = load(archive, rec["branches"][branch])
                        assert src["meta"]["task_key"] == row["task"]
                        assert np.array_equal(src["past"][k:], pair[f"a{b}"])
                        assert np.array_equal(src["sim"][k - 10 : k + 1], pair["sim"])
                        if not b:
                            start = src["sim"][: k + 1]
                        else:
                            assert np.array_equal(start, src["sim"][: k + 1])
                    np.savez_compressed(base / f"{row['i']:03d}.npz", state=start)
                total += 1
        print(q["id"], total, flush=True)
    assert total == 32


def slices(a):
    from contact import free_joints
    from world import make_env

    maps = {}
    for r in read(a.root / "input/pairs.json"):
        if r["task"] in maps:
            continue
        env = make_env(r["task"], 10, False)
        try:
            maps[r["task"]] = {k: int(v.start) for k, v in free_joints(env).items()}
        finally:
            env.close()
    save(a.root / "locations.json", maps)


def reduce(c, rows, records, lights=None):
    maps = read(c / "locations.json")
    layout = []
    for row, rec in zip(rows, records, strict=True):
        assert row["i"] == rec["i"]
        index = maps[row["task"]][row["object"] + "_joint0"]
        xyz = slice(index, index + 3)
        stem = f"{row['i']:03d}"
        with np.load(c / "origins" / (stem + ".npz"), allow_pickle=False) as f:
            hist = f["state"]
            start = hist[0, xyz]
            assert np.linalg.norm(start[:2] - hist[1, xyz][:2]) < 0.001
            rec["at_change_mm"] = round(
                float(1000 * np.linalg.norm(start[:2] - hist[-1, xyz][:2])), 4
            )
            rec["min_pre_height_mm"] = round(
                float((hist[-11:, xyz][:, 2].min() - start[2]) * 1000), 4
            )
            target = maps[row["task"]][row["target"] + "_joint0"]
            layout.append(np.stack([start[:2], hist[-1, target : target + 2]]) * 1000)

        def check(p, x, xyz=xyz, hist=hist, start=start):
            with np.load(p / "sim.npz", allow_pickle=False) as f:
                v = f["motion"]
            assert np.allclose(hist[-1], v[0], atol=1e-9, rtol=0)
            m = v[:, xyz]
            delta = 1000 * np.linalg.norm(m[-1, :2] - m[0, :2])
            assert abs(x["first"]["moved_mm"] - delta) < 0.001
            at = x["held_last_ms"] // 20
            x["gap_mm"] = round(float(np.linalg.norm(m[-1, :2] - start[:2]) * 1000), 4)
            x["height_mm"] = round(float((m[at, 2] - start[2]) * 1000), 4)

        check(c / "demos" / stem / "demogo", rec["replay"][1])
        for tag, x in rec["treatment"].items():
            name = tag + "go"
            d = c / "tracks" / stem / name
            if not (d / "complete.json").is_file():
                assert tag == "s2"
                d = c / "archive" / stem / name
            check(d, x["go"])
        if lights is not None:
            item = lights[stem]
            for k in ("s2fast", "repairfast", "w8fast", "s2slow", "repairslow"):
                check(c / "light" / stem / (k + "go"), item[k]["go"])
    for i, rec in enumerate(records):
        group = [
            layout[j]
            for j, r in enumerate(records)
            if r["split"] == "train" and i != j and rec["pair"] == r["pair"]
        ]
        rec["same_pair_training"] = len(group)
        rec["layout_gap_mm"] = (
            np.round(
                np.linalg.norm(layout[i] - np.mean(group, axis=0), axis=1), 4
            ).tolist()
            if group
            else None
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "session", "shards"):
        p.add_argument("--" + key, type=Path, required=key == "root")
    p.add_argument("--slices", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = p.parse_args()
    (slices if a.slices else states)(a)
