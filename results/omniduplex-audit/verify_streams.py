"""Inspect first RGB tick arrays in 44 shards + actual actions of the sample pairs.

Reads only public data, without executing dataset code. Requires numpy, requests and h5py.
The sample families are illustrative. They do not estimate population reaction times.
"""

import concurrent.futures
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

import h5py
import numpy as np
import requests

BASE = "https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/resolve/2c073f829d3b058643badf22ac3abde4ae53d949/"
SHARDS = Path(__file__).with_name("shards.json")


def fetch(path, length=None):
    for attempt in range(4):
        try:
            headers = {} if length is None else {"Range": f"bytes=0-{length - 1}"}
            with requests.get(
                BASE + path, timeout=55, headers=headers, stream=True
            ) as r:
                r.raise_for_status()
                if length is not None and (
                    r.status_code != 206
                    or not r.headers["Content-Range"].startswith(
                        f"bytes 0-{length - 1}/"
                    )
                ):
                    raise ValueError("Range unsupported or truncated")
                return r.content
        except (requests.RequestException, ValueError, KeyError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def inspect_rgb(row):
    path = "demonstrations/shards/" + row["shard"] + ".tar"
    for length in (5 << 20, 12 << 20):
        try:
            buf = fetch(path, length)
            with tarfile.open(fileobj=io.BytesIO(buf), mode="r:") as tf:
                for entry in tf:
                    if entry.name != "episodes/" + row["episode"] + "/rgb.npz":
                        continue
                    data = tf.extractfile(entry).read()
                    with np.load(io.BytesIO(data), allow_pickle=False) as z:
                        ticks = z["ticks"].astype(int)
                    assert len(ticks) == row["rgb_shape"][0]
                    assert ticks[0] == row["first"] and np.all(np.diff(ticks) > 0)
                    return {
                        "shard": row["shard"],
                        "episode": row["episode"],
                        "ticks": ticks.tolist(),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
        except tarfile.ReadError:
            pass
    raise RuntimeError(path)


def inspect_sample(episode):
    path = "sample/" + episode["path"]
    meta = json.loads(fetch(path))
    raw = fetch(path.rsplit("/", 1)[0] + "/trajectory.h5")
    with h5py.File(io.BytesIO(raw), "r") as f:
        streams = {
            key: f[key][:] for key in ["executed_actions", "actions", "action_mask"]
        }
        streams.update({"states/" + k: v[:] for k, v in f["states"].items()})
    return streams, meta, hashlib.sha256(raw).hexdigest()


def first_diff(a, b, eps):
    n = min(len(a), len(b))
    changed = np.flatnonzero(np.abs(a[:n] - b[:n]).max(axis=1) > eps)
    return int(changed[0]) if len(changed) else None


def main():
    shards = json.loads(SHARDS.read_text())["samples"]
    index = json.loads(fetch("sample/manifest.json"))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        sample = dict(
            zip(
                [e["id"] for e in index["episodes"]],
                pool.map(inspect_sample, index["episodes"]),
            )
        )
        rgb = list(pool.map(inspect_rgb, shards))
    pairs = []
    for p in index["pairs"]:
        name1, name2 = [p["branches"][b] for b in ("reference", "intervention")]
        a, b = sample[name1][0], sample[name2][0]
        k = p["fork"]["physics_fork_tick"]
        assert all(
            np.array_equal(a[f][:k], b[f][:k]) for f in ("actions", "executed_actions")
        )
        assert all(
            np.array_equal(a[f][: k + 1], b[f][: k + 1])
            for f in a
            if f.startswith("states/")
        )
        event = next(
            e
            for e in sample[name2][1]["events"]
            if e["id"] == p["intervention_event_id"]
        )
        det = event["determination_sample"] / 24000
        changes = {
            key: first_diff(a[key], b[key], 1e-6)
            for key in ("actions", "executed_actions")
        }
        delta = changes["executed_actions"]
        valid = (
            bool(a["action_mask"][k] and b["action_mask"][k])
            if k < min(len(a["actions"]), len(b["actions"]))
            else None
        )
        pairs.append(
            {
                "intervention": name2,
                "kind": p["paradigm"],
                "determination_s": round(det, 5),
                "fork_tick": k,
                "first_different_command_tick": changes,
                "both_action_masks_at_fork": valid,
                "logged_branch_difference_minus_determination_s": round(
                    delta / 10 - det, 5
                )
                if delta is not None
                else None,
            }
        )
    print(
        json.dumps(
            {
                "n_shards": len(rgb),
                "n_exact_10_tick_spacing": sum(
                    all(t2 - t1 == 10 for t1, t2 in zip(s["ticks"], s["ticks"][1:]))
                    for s in rgb
                ),
                "n_sample_prefixes_compared": len(pairs),
                "sample_pairs": pairs,
                "sample_trajectory_sha256": {k: v[2] for k, v in sample.items()},
                "rgb": rgb,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
