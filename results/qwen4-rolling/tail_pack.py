"""Rebuild the entire post-fork sequence of every direct-switch pair, for private use.

No future text, camera frame, fork timestamp or expert phase is given to the
policy. The first ten starts and existing frame at the fork are cross-checked
against the original short-window archive. Do not publish the cache.
"""

import argparse
import hashlib
import io
import json
import os
import tarfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from extract import load, pairs, utterances
from selection import split


def pack(tar, output, pair, prepared, records):
    key = hashlib.sha256(pair["family_id"].encode()).hexdigest()[:24]
    k = int(pair["fork"]["physics_fork_tick"])
    row = records[key]
    with np.load(prepared / "targets" / (key + ".npz"), allow_pickle=False) as init:
        assert k == int(init["ktick"]) and init["valid"].all()
        task, demo = str(init["task"]), int(init["demo"])
        original = {
            s: init[s] for s in ("paths", "target", "actual", "past_state", "past")
        }
    with Image.open(prepared / "observations" / (key + "_current.png")) as picture:
        current = np.array(picture)
    result = []
    for b, label in enumerate(("reference", "intervention")):
        eid = pair["branches"][label]
        obj = load(tar, eid)
        meta = obj["meta"]
        assert meta["family_id"] == pair["family_id"] and meta["task_key"] == task
        assert int(meta["scene"]["demo_id"]) == demo
        n = int(meta["clock"]["control_steps"]) - k
        assert len(obj["a"]) == n + k and n >= 19
        assert obj["state"].shape == (n + k + 1, 9) and obj["mask"].shape == (n + k,)
        assert np.array_equal(original["paths"][b], obj["state"][k : k + 11])
        assert np.array_equal(original["actual"][b], obj["past"][k : k + 10])
        assert np.array_equal(
            original["target"][b], obj["a"][k : k + 19].astype(np.float32)
        )
        assert np.array_equal(original["past_state"], obj["state"][k - 20 : k + 1])
        assert np.array_equal(original["past"], obj["past"][k - 20 : k])
        words = [row["initial"]] + ([row["new"]] if b else [])
        assert utterances(meta, k * pairs.SPT) == words
        assert utterances(meta, (k + n) * pairs.SPT) == words
        ticks = obj["ticks"].astype(np.int64)
        assert np.all(np.diff(ticks) > 0)
        use = (ticks >= k) & (ticks < k + n)
        ticks = ticks[use] - k
        pictures = obj["rgb"][use]
        assert ticks[0] == 0 and np.array_equal(np.hstack(pictures[0]), current)
        assert pictures.shape == (len(ticks), 2, 200, 200, 3)
        rgb = np.ascontiguousarray(
            pictures.transpose(0, 2, 1, 3, 4).reshape(len(ticks), 200, 400, 3)
        )
        q = np.searchsorted(ticks, np.arange(n), side="right") - 1
        assert (q >= 0).all() and np.all(ticks[q] <= np.arange(n))
        a = obj["a"][k:].astype(np.float32)
        valid = obj["mask"][k:].astype(bool)
        with h5py.File(
            io.BytesIO(tar.extractfile("episodes/" + eid + "/trajectory.h5").read()),
            "r",
        ) as f:
            phase = np.array(f["ground_truth/phase"][k:], dtype="S48")
            held = np.array(f["ground_truth/held_objects_json"][k:], dtype="S512")
        assert len(phase) == n and valid[:19].all() and np.isfinite(a[valid]).all()
        assert (
            np.isfinite(obj["past"][k - 1 :]).all()
            and np.isfinite(obj["state"][k - 1 :]).all()
        )
        stem = key + f"_{b}"
        save = output / "rollouts" / (stem + ".npz")
        np.savez_compressed(
            save,
            ticks=ticks.astype(np.int32),
            a=a,
            mask=valid,
            state=obj["state"][k - 1 :],
            past=obj["past"][k - 1 :],
            phase=phase,
            held=held,
            task=task,
            demo=demo,
        )
        # The cached feature at the split uses the exact same image and words.
        # Only later images enter the new encoder jobs.
        np.savez_compressed(output / "images" / (stem + ".npz"), rgb=rgb[1:])
        codes = phase.astype(str)
        moving = ~np.isin(codes, ["hold", "idle"])
        idx = np.flatnonzero(moving)
        diff = np.flatnonzero(
            np.sign(obj["past"][k:, 6]) != np.sign(obj["past"][k - 1 : -1, 6])
        )
        result.append(
            {
                "key": key,
                "branch": b,
                "split": split(task, demo),
                "stem": stem,
                "frames": len(rgb),
                "n": n,
                "valid": int(valid.sum()),
                "max_age": int((np.arange(n) - ticks[q]).max()),
                "extra_before10": int((ticks < 10).sum() - 1),
                "min_width": int(min(np.diff(ticks), default=0)),
                "last_motion": int(idx[-1]) if len(idx) else -1,
                "phase": dict(Counter(codes.tolist())),
                "grip_flips": diff.tolist(),
                "last_events": {
                    p: int(np.sum(codes == p))
                    for p in ("close", "release", "transport")
                },
                "old_goal_score": bool(meta["outcome"]["task_complete"]),
                "goal": meta["outcome"].get("goal_predicates"),
                "program": meta["source_program"],
            }
        )
    return result


def run(s, m, a):
    shard = s["id"]
    dst = a.dest / shard
    done = dst / "complete.json"
    if done.exists():
        return
    filename = a.shards / Path(s["path"]).name
    with filename.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == s["sha256"]
    ids = set(s["episode_ids"])
    pairs2 = [
        p
        for p in m["pairs"]
        if p["paradigm"] == "direct_switch" and p["branches"]["reference"] in ids
    ]
    for name in ("rollouts", "images"):
        (dst / name).mkdir(exist_ok=True, parents=True)
    pre = a.data / shard
    rows = {
        x["id"]: x
        for x in json.loads((pre / "observations" / "inputs.json").read_text())
    }
    assert len(rows) == len(pairs2)
    info = []
    with tarfile.open(filename, mode="r:") as tar:
        for pair in pairs2:
            info.extend(pack(tar, dst, pair, pre, rows))
    assert {x["key"] for x in info} == set(rows) and len(info) == 2 * len(rows)
    tmp = done.with_suffix(".part")
    tmp.write_text(json.dumps(info, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, done)
    print(
        shard,
        len(info),
        sum(v["n"] for v in info),
        sum(v["frames"] for v in info),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--dest", type=Path, default=Path("pack"))
    p.add_argument("--indices", nargs="+", type=int, default=list(range(24)))
    a = p.parse_args()
    meta = pairs.load_index("manifest.json", pairs.MANIFEST_HASH, a.shards)
    index = pairs.load_index("shards.json", pairs.SHARDS_HASH, a.shards)["shards"]
    for i in a.indices:
        assert 0 <= i < 24
        run(index[i], meta, a)
