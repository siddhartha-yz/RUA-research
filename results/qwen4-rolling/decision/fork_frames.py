"""Recover the pre-release frame from the exact multibranch episode.
Make an optional private archive for subsequent closed-loop work.
"""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import tarfile
import h5py
import numpy as np
from PIL import Image
from extract import STEP, load, get_frame, utterances, pairs
from selection import split
from commands import gripper


def held_at(tf, source):
    with h5py.File(
        io.BytesIO(tf.extractfile(f"episodes/{source}/trajectory.h5").read()), "r"
    ) as h:
        return [json.loads(x) for x in h["ground_truth/held_objects_json"][:]]


def cross(a, archives):
    manifest = pairs.load_index(
        "manifest.json", pairs.MANIFEST_HASH, a.session / "changed"
    )
    families = defaultdict(list)
    for e in manifest["pairs"]:
        if e["paradigm"] == "multibranch_switch":
            families[hashlib.sha256(e["family_id"].encode()).hexdigest()[:24]].append(e)
    ref = {}
    for p in (a.session / "prepared").glob("train-*/targets/*.npz"):
        with np.load(p, allow_pickle=False) as f:
            k = (str(f["task"]), int(f["demo"]))
            ref[k] = split(*k)
    spec = json.loads((a.root / "place_in/index.json").read_text())
    records = json.loads((a.root / "names_in/items.json").read_text())
    d = a.dest / "cross"
    d.mkdir(exist_ok=True)
    i = 0
    for shard, tf in archives:
        paths = sorted(
            (a.session / "changed" / shard["id"] / "targets").glob("*_01.npz")
        )
        for p in paths:
            with np.load(p, allow_pickle=False) as f:
                key = (str(f["task"]), int(f["demo"]))
                offset = int(f["offset"])
            if not key[0].startswith("libero_object/") or ref.get(key) == "dev":
                continue
            f = families[p.stem.split("_")[0]]
            assert len(f) == 3 and spec[i]["task"] == key[0]
            assert records[i]["train"] == (ref.get(key) == "train")
            k = f[0]["fork"]["physics_fork_tick"]
            data = [load(tf, b["branches"]["intervention"]) for b in f]
            q = data[0]
            tick, img = get_frame(q, k)
            assert tick == k
            for j, u in enumerate(data):
                eid = f[j]["branches"]["intervention"]
                assert np.array_equal(get_frame(u, k)[1], img)
                assert np.array_equal(u["state"][k], q["state"][k])
                assert utterances(u["meta"], k * STEP) == [
                    records[i]["initial"],
                    records[i]["original"][j],
                ]
                assert spec[i]["initial"] in held_at(tf, eid)[k]
                assert not held_at(tf, eid)[k + offset]
                with np.load(a.root / f"place_in/{i:03d}.npz", allow_pickle=False) as z:
                    assert np.array_equal(u["sim"][k + offset], z["start"])
            g = gripper(np.r_[q["state"][k], q["past"][k - 1]])
            assert g[1] == "close"
            Image.fromarray(np.hstack(img)).save(d / f"{i:03d}.png")
            (d / f"{i:03d}.json").write_text(json.dumps(dict(task=key[0], grip=g)))
            np.savez_compressed(
                d / f"{i:03d}.npz",
                start=q["sim"][k],
                pre=q["past"][k - 10 : k],
                sim=q["sim"][: k + 1],
                hist=q["state"][: k + 1],
            )
            i += 1
        print(shard["id"], "checked", i, flush=True)
        if a.collect:
            collect(tf, shard, a.dest)
    assert i == 30


def collect(tf, shard, d):
    # Archive numeric trajectories only. No training split is chosen here.
    f = d / "trajectories" / shard["id"]
    f.mkdir(parents=True, exist_ok=True)
    events = []
    for j, eid in enumerate(shard["episode_ids"]):
        obj = load(tf, eid)
        meta = obj["meta"]
        if not meta["task_key"].startswith("libero_object/"):
            continue
        tag = f"{j:03d}"
        active = held_at(tf, eid)
        info = {
            "tag": tag,
            "task": meta["task_key"],
            "demo": int(meta["scene"]["demo_id"]),
            "ok": meta["outcome"]["task_complete"],
            "outcome": meta["outcome"]["goal_predicates"],
            "held": active,
            "eid": eid,
            "type": meta["paradigms"],
        }
        events.append(info)
        np.savez_compressed(
            f / f"{tag}.npz",
            sim=obj["sim"],
            state=obj["state"],
            past=obj["past"],
            mask=obj["mask"],
        )
    (f / "events.json").write_text(json.dumps(events))
    print("cached", len(events), flush=True)


def each(a):
    shards = pairs.load_index("shards.json", pairs.SHARDS_HASH, a.session / "changed")[
        "shards"
    ]
    for shard in shards[6:12]:
        p = a.shards / Path(shard["path"]).name
        with p.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == shard["sha256"]
        with tarfile.open(p, mode="r:") as tf:
            yield shard, tf


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("session", "root", "shards", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    cross(a, each(a))
