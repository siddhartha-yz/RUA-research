"""Make causal offline readout examples from OmniDuplex training episodes only.

Keep all derived media, transcripts, features and per-episode labels local.
Run from results/folder with ../omniduplex-audit beside this directory.
"""

import argparse
import collections
import hashlib
import io
import itertools
import json
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0,
    str(
        HERE.parent
        / (
            "omniduplex-audit"
            if (HERE.parent / "omniduplex-audit").is_dir()
            else "dataset"
        )
    ),
)
import pairs

HZ = pairs.HZ
STEP = pairs.SPT
KINDS = {
    "direct_switch",
    "multibranch_switch",
    "paused_switch",
    "pause_resume",
    "paused_cancel",
    "afterdone_same_object",
}


def utterances(meta, t):
    lines = []
    for e in meta["events"]:
        if e["role"] != "user":
            continue
        words = [
            w["word"]
            for w in e["word_alignment"]
            if e["clip_start_sample"] + w["end_sample"] <= t
        ]
        if words:
            lines.append([int(e["voice_onset_sample"]), " ".join(words)])
    return [s for _, s in sorted(lines)]


def image_file(path, image):
    assert image.shape == (2, 200, 200, 3) and image.dtype == np.uint8
    Image.fromarray(np.hstack(image)).save(path, compress_level=1)


def load(tf, eid):
    def read(name):
        record = tf.getmember("episodes/" + eid + "/" + name)
        assert record.isfile() and record.size < 256 * (1 << 20)
        return tf.extractfile(record).read()

    meta = json.loads(read("episode.json"))
    assert meta["id"] == eid
    assert (
        meta["clock"]["control_hz"] == 10 and meta["clock"]["audio_sample_rate"] == HZ
    )
    assert meta["streams"]["rgb"]["cameras"] == ["agentview", "robot0_eye_in_hand"]
    with h5py.File(io.BytesIO(read("trajectory.h5")), "r") as f:
        a = f["actions"][:]
        past = f["executed_actions"][:]
        mask = f["action_mask"][:]
        state = np.concatenate(
            [
                f["states/" + name][:]
                for name in ("eef_pos", "eef_quat_xyzw", "gripper_qpos")
            ],
            axis=1,
        )
    with np.load(io.BytesIO(read("rgb.npz")), allow_pickle=False) as f:
        ticks = f["ticks"]
        rgb = f["images"]
    with h5py.File(io.BytesIO(read("extensions/mujoco/states.h5")), "r") as f:
        sim = f["sim_states"][:]
    return {
        "sim": sim,
        "meta": meta,
        "a": a,
        "past": past,
        "mask": mask,
        "state": state,
        "ticks": ticks,
        "rgb": rgb,
    }


def get_frame(record, tick):
    j = np.flatnonzero(record["ticks"] <= tick)
    if not len(j):
        return None, None
    idx = int(j[-1])
    return int(record["ticks"][idx]), record["rgb"][idx]


def process(group, tf, folder, stem):
    assert len({p["fork"]["physics_fork_tick"] for p in group}) == 1
    assert len({p["fork"]["audio_fork_sample"] for p in group}) == 1
    assert len({p["branches"]["reference"] for p in group}) == 1
    first = group[0]
    k = first["fork"]["physics_fork_tick"]
    b = first["fork"]["audio_fork_sample"]
    assert b < k * STEP and k >= 10
    family = first["family_id"]
    ids = [first["branches"]["reference"]] + [
        p["branches"]["intervention"] for p in group
    ]
    members = [load(tf, eid) for eid in ids]
    ref = members[0]
    old, prior_image = get_frame(ref, b // STEP)
    now, image = get_frame(ref, k)
    assert now == k
    prior = utterances(ref["meta"], b)
    tails = []
    for obj in members:
        assert obj["meta"]["family_id"] == family
        assert np.array_equal(obj["state"][: k + 1], ref["state"][: k + 1])
        assert np.array_equal(obj["past"][:k], ref["past"][:k])
        assert np.array_equal(get_frame(obj, k)[1], image)
        assert np.array_equal(get_frame(obj, b // STEP)[1], prior_image)
        assert obj["mask"][k : k + 10].all() and obj["a"].shape[0] >= k + 10
        assert utterances(obj["meta"], b) == prior
        texts = utterances(obj["meta"], k * STEP)
        assert texts[: len(prior)] == prior
        tails.append(texts[len(prior) :])
    if old is not None:
        image_file(folder / (stem + "_prior.png"), prior_image)
    image_file(folder / (stem + "_current.png"), image)
    meta = ref["meta"]
    if first["paradigm"] == "direct_switch":
        # For a separate rollout check only. Never supply simulator state as a feature.
        np.savez_compressed(
            folder / (stem + "_physics.npz"),
            sim=ref["sim"][k - 10 : k + 1],
            paths=np.stack([o["state"][k : k + 11] for o in members]),
            actual=np.stack([o["past"][k : k + 10] for o in members]),
            simulator_paths=np.stack([o["sim"][k : k + 11] for o in members]),
            pre_state=ref["state"][max(0, k - 20) : k + 1],
            pre_actions=ref["past"][max(0, k - 20) : k],
        )
    within = []
    for x, y in itertools.combinations(members[1:], 2):
        dx, dy = x["a"][k:], y["a"][k:]
        n = min(len(dx), len(dy))
        within.append(
            {
                "first": pairs.difference(dx, dy),
                "executed": pairs.difference(x["past"][k:], y["past"][k:]),
                "common_length": n,
                "mse10": float(np.mean(np.square(dx[:10] - dy[:10], dtype=np.float64))),
                "mse_until_shorter": float(
                    np.mean(np.square(dx[:n] - dy[:n], dtype=np.float64))
                ),
            }
        )
    label = {
        "within": within,
        "id": stem,
        "kind": first["paradigm"],
        "task": meta["task_key"],
        "demo": meta["scene"]["demo_id"],
        "tick": k,
        "old_tick": old,
        "audio_fork": b,
        "state": ref["state"][k].tolist(),
        "past": ref["past"][k - 10 : k].tolist(),
        "actions": [o["a"][k : k + 10].tolist() for o in members],
        "future": [o["a"][k : k + 60].tolist() for o in members],
        "masks": [o["mask"][k : k + 60].astype(int).tolist() for o in members],
        "determinations": [
            next(
                e["determination_sample"]
                for e in o["meta"]["events"]
                if e["id"] == p["intervention_event_id"]
            )
            for p, o in zip(group, members[1:], strict=True)
        ],
    }
    obs = {"id": stem, "prior": prior, "new": tails, "has_prior": old is not None}
    return obs, label


def measure(s, path, groups, out):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == s["sha256"]
    rows = []
    labels = []
    folder = out / s["id"]
    folder.mkdir(exist_ok=True)
    with tarfile.open(path, mode="r:") as tar:
        for g in groups:
            stem = hashlib.sha256(g[0]["family_id"].encode()).hexdigest()[:24]
            inputs, targets = process(g, tar, folder, stem)
            rows.append(inputs)
            labels.append(targets)
    for name, content in [("labels", labels), ("inputs", rows)]:
        temp = folder / (name + ".tmp")
        temp.write_text(json.dumps(content, sort_keys=True, ensure_ascii=False))
        temp.replace(folder / (name + ".json"))
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--shard-dir", type=Path)
    source.add_argument("--download", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=24)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index = pairs.load_index("manifest.json", pairs.MANIFEST_HASH, out)
    shards = pairs.load_index("shards.json", pairs.SHARDS_HASH, out)["shards"]
    mapping = collections.defaultdict(list)
    for p in index["pairs"]:
        if p["paradigm"] in KINDS:
            mapping[p["family_id"]].append(p)
    assert len(mapping) == 2310

    def run(s):
        folder = out / s["id"]
        if (folder / "inputs.json").exists():
            return
        ids = set(s["episode_ids"])
        groups = [g for g in mapping.values() if g[0]["branches"]["reference"] in ids]
        path = out / (s["id"] + ".tar")
        if args.shard_dir is not None:
            path = args.shard_dir / Path(s["path"]).name
        elif not path.exists():
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                part = Path(tmp) / "current.tar"
                pairs.download(s, part)
                part.replace(path)
        count = measure(s, path, groups, out)
        if args.download:
            path.unlink()
        print(s["id"], count, flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, shards[: min(24, args.limit)]))


if __name__ == "__main__":
    main()
