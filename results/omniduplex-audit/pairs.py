"""Recalculate branch-level timing and ambiguity on the 24 core demonstration shards.

Runs on Python 3.11+ with numpy, h5py and requests. Pass --shard-dir for local
tar files, or --download to process them one at a time (~24.27 GiB network).
The work directory holds per-shard measurements. Publish aggregate results only.
"""

import argparse
import collections
import hashlib
import io
import json
import math
import tarfile
import tempfile
import time
import wave
from pathlib import Path

import h5py
import numpy as np
import requests

REV = "2c073f829d3b058643badf22ac3abde4ae53d949"
BASE = f"https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/resolve/{REV}/demonstrations/"
MANIFEST_HASH = "a8faa2eabf5ba2c4cd84358ab3cc1d087ebee304a8be0f26a5f85b8023923f7e"
SHARDS_HASH = "c70a94c20e4969b0ba893b22a1d36e9ada5d7f6ea566acbbb98b0649f1033914"
HZ = 24000
SPT = 2400
EPS = 1e-6
VERSION = 1


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_index(file, digest, cache):
    local = cache / file
    if not local.exists():
        r = requests.get(BASE + file, timeout=60)
        r.raise_for_status()
        assert sha(r.content) == digest
        local.write_bytes(r.content)
    raw = local.read_bytes()
    assert sha(raw) == digest
    return json.loads(raw)


def download(shard, path):
    size = shard["bytes"]
    with requests.Session() as session, path.open("wb") as out:
        for start in range(0, size, 32 << 20):
            end = min(start + (32 << 20), size) - 1
            for attempt in range(6):
                try:
                    with session.get(
                        BASE + shard["path"],
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=100,
                        stream=True,
                    ) as rep:
                        if (
                            rep.status_code != 206
                            or rep.headers.get("Content-Range")
                            != f"bytes {start}-{end}/{size}"
                        ):
                            raise ValueError("Range missing or incorrect")
                        data = rep.content
                        if len(data) != end - start + 1:
                            raise ValueError("Truncated response")
                    break
                except (ValueError, requests.RequestException):
                    if attempt == 5:
                        raise
                    time.sleep(2**attempt)
            out.write(data)


def episode_data(tf, name, by_episode):
    prefix = "episodes/" + name + "/"

    def read(item):
        entry = tf.getmember(prefix + item)
        assert entry.isfile() and entry.size < (256 << 20)
        return tf.extractfile(entry).read()

    meta = json.loads(read("episode.json"))
    c = meta["clock"]
    assert c["control_hz"] == 10 and c["audio_sample_rate"] == HZ
    assert c["control_steps"] * SPT == c["audio_samples"] and meta["id"] == name
    with np.load(io.BytesIO(read("rgb.npz")), allow_pickle=False) as z:
        ticks = z["ticks"]
        assert np.all(np.diff(ticks) > 0) and ticks.size > 0
        p = by_episode[name]
        rgbs = z["images"] if p else None
    facts = {
        "first": int(ticks[0]),
        "regular": bool(np.all(np.diff(ticks) == 10)),
        "max_gap": int(np.max(np.diff(ticks), initial=0)),
        "captures": ticks.size,
        "steps": c["control_steps"],
    }
    if not p:
        return facts, None

    with h5py.File(io.BytesIO(read("trajectory.h5")), "r") as h:
        arrays = {k: h[k][:] for k in ("executed_actions", "actions", "action_mask")}
        arrays.update({"states/" + k: v[:] for k, v in h["states"].items()})
    with h5py.File(io.BytesIO(read("extensions/mujoco/states.h5")), "r") as h:
        arrays["sim_states"] = h["sim_states"][:]
    assert (
        arrays["actions"].shape
        == arrays["executed_actions"].shape
        == (c["control_steps"], 7)
    )
    assert (
        np.isfinite(arrays["actions"]).all()
        and np.isfinite(arrays["executed_actions"]).all()
    )
    pcm = {}
    for role in ("user", "robot"):
        with wave.open(io.BytesIO(read(role + ".wav")), "rb") as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (
                1,
                HZ,
                2,
            )
            pcm[role] = wav.readframes(c["audio_samples"])
            assert len(pcm[role]) == c["audio_samples"] * 2

    verification = {}
    for pair in p:
        fork = pair["fork"]
        k, s = fork["physics_fork_tick"], fork["audio_fork_sample"]
        assert 0 <= k <= c["control_steps"] and 0 <= s <= c["audio_samples"]
        n = int(np.searchsorted(ticks, k, side="right"))
        hashes = {
            "rgb_ticks": sha(ticks[:n].tobytes()),
            "rgb_frames": sha(rgbs[:n].tobytes()),
            **{role + "_pcm": sha(b[: 2 * s]) for role, b in pcm.items()},
            **{
                key: sha(
                    v[
                        : k + int(key.startswith("states/") or key == "sim_states")
                    ].tobytes()
                )
                for key, v in arrays.items()
                if key != "action_mask"
            },
        }
        expected = fork["prefix_sha256"]
        assert set(hashes) == set(expected) - {"user_text", "robot_text"}
        verification[pair["id"]] = {
            "wrong": sorted(key for key, v in hashes.items() if expected[key] != v),
            "hashes": hashes,
            "at_fork": {role: sha(b[: 2 * k * SPT]) for role, b in pcm.items()},
        }
    return facts, {
        "events": meta["events"],
        "ticks": ticks,
        "verified": verification,
        **{k: arrays[k] for k in ("actions", "executed_actions", "action_mask")},
    }


def difference(x, y):
    n = min(len(x), len(y))
    d = np.flatnonzero(np.max(np.abs(x[:n] - y[:n]), axis=1) > EPS)
    return int(d[0]) if d.size else None


def compare(p, a, b):
    pid = p["id"]
    pa, pb = a["verified"][pid], b["verified"][pid]
    k = p["fork"]["physics_fork_tick"]
    events = [e for e in b["events"] if e["id"] == p["intervention_event_id"]]
    assert len(events) == 1
    event = events[0]
    assert event["role"] == "user"
    det = event.get("determination_sample")
    offset = event["voice_offset_sample"]
    max_len = min(len(a["actions"]), len(b["actions"]))
    masks = (a["action_mask"][:max_len] & b["action_mask"][:max_len]).astype(bool)
    row = {
        "kind": p["paradigm"],
        "family": p["family_id"],
        "wrong": sorted(set(pa["wrong"] + pb["wrong"])),
        "mismatched": sorted(
            key for key, val in pa["hashes"].items() if pb["hashes"][key] != val
        ),
        "same_pcm": {
            r: pa["at_fork"][r] == pb["at_fork"][r] for r in ("robot", "user")
        },
        "k": k,
        "det": det,
        "offset": offset,
        "onset": event["voice_onset_sample"],
        "gap_camera": int(k - a["ticks"][a["ticks"] <= k][-1])
        if np.any(a["ticks"] <= k)
        else None,
        "first": {
            key: difference(a[key], b[key]) for key in ("actions", "executed_actions")
        },
        "shorter_end": max_len,
        "valid": bool(k < max_len and masks[k]),
        "valid10": bool(k + 10 <= max_len and masks[k : k + 10].all()),
    }
    for horizon in [1, 10]:
        if k + horizon <= max_len and masks[k : k + horizon].all():
            d = a["actions"][k : k + horizon] - b["actions"][k : k + horizon]
            row["floor" + str(horizon)] = float(
                np.mean(np.square(d, dtype=np.float64)) / 4
            )
    return row


def measure(shard, file, pairs):
    with file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == shard["sha256"]
    ids = set(shard["episode_ids"])
    ps = [p for p in pairs if p["branches"]["intervention"] in ids]
    by_episode = collections.defaultdict(list)
    for p in ps:
        for e in p["branches"].values():
            assert e in ids
            by_episode[e].append(p)
    facts, episodes = [], {}
    with tarfile.open(file, mode="r:") as tf:
        for name in shard["episode_ids"]:
            f, e = episode_data(tf, name, by_episode)
            facts.append(f)
            if e is not None:
                episodes[name] = e
    pairs_out = [
        compare(
            p,
            episodes[p["branches"]["reference"]],
            episodes[p["branches"]["intervention"]],
        )
        for p in ps
    ]
    return {
        "version": VERSION,
        "sha256": shard["sha256"],
        "name": shard["id"],
        "episodes": facts,
        "pairs": pairs_out,
    }


def quantiles(values):
    if not values:
        return None
    vals = np.quantile(values, [0.0, 0.05, 0.5, 0.95, 1.0], method="linear")
    return {
        name: round(float(x), 6)
        for name, x in zip(["min", "p05", "p50", "p95", "max"], vals, strict=True)
    }


def describe(rows):
    ok = [
        r
        for r in rows
        if r["det"] is not None and r["first"]["executed_actions"] is not None
    ]
    gaps = [(r["first"]["executed_actions"] * SPT - r["det"]) for r in ok]
    # Keep times in integer samples so exact-second boundaries cannot move.
    return {
        "n_pairs": len(rows),
        "families": len({r["family"] for r in rows}),
        "matched_prefix_fields": sum(
            not r["wrong"] and not r["mismatched"] for r in rows
        ),
        "different_user_identical_robot_pcm_at_fork": sum(
            not r["same_pcm"]["user"] and r["same_pcm"]["robot"] for r in rows
        ),
        "rgb_captured_on_fork": sum(r["gap_camera"] == 0 for r in rows),
        "label_and_executed_command_first_change_on_fork": sum(
            r["first"]["actions"] == r["first"]["executed_actions"] == r["k"]
            for r in rows
        ),
        "valid_pair_first_10": sum(r["valid10"] for r in rows),
        "determination_equals_voice_offset": sum(r["det"] == r["offset"] for r in rows),
        "timed_pairs": len(ok),
        "first_executed_change_minus_determination_s": quantiles(
            [g / HZ for g in gaps]
        ),
        "change_strictly_before_one_second": sum(g < HZ for g in gaps),
        "change_exactly_at_one_second": sum(g == HZ for g in gaps),
        "change_at_or_after_two_seconds": sum(g >= 2 * HZ for g in gaps),
        "declared_fork_matches_ceil_determination_plus_one_second": sum(
            r["det"] is not None and r["k"] == 10 * ((r["det"] + HZ - 1) // HZ + 1)
            for r in rows
        ),
        "histogram_first_minus_fork_ticks": {
            field: dict(
                collections.Counter(
                    str(r["first"][field] - r["k"])
                    if r["first"][field] is not None
                    else "missing"
                    for r in rows
                )
            )
            for field in ("actions", "executed_actions")
        },
        "matches_ceil_determination_plus_one_second": sum(
            r["first"]["executed_actions"] == 10 * ((r["det"] + HZ - 1) // HZ + 1)
            for r in ok
        ),
        "full_second_on_grid_before_fork": sum(
            r["det"] is not None
            and r["det"] <= (r["k"] - 10) * SPT
            and r["k"] % 10 == 0
            for r in rows
        ),
    }


def summarize(results):
    episodes = [e for r in results for e in r["episodes"]]
    pairs = [p for r in results for p in r["pairs"]]
    floor = {}
    for h in [1, 10]:
        key = "floor" + str(h)
        err = [
            r[key]
            for r in pairs
            if not r["wrong"]
            and not r["mismatched"]
            and r["same_pcm"]["robot"]
            and key in r
        ]
        floor[str(h)] = {
            "eligible_pairs": len(err),
            "mean_mse_lower_bound_per_entry": round(math.fsum(err) / len(err), 10)
            if err
            else None,
            "per_pair_mse_lower_bound": quantiles(err),
        }
    return {
        "snapshot": REV,
        "manifest_sha256": MANIFEST_HASH,
        "shards_sha256": SHARDS_HASH,
        "verified_core_shards": len(results),
        "core_episodes": len(episodes),
        "core_rgb": {
            "first_tick": dict(collections.Counter(str(e["first"]) for e in episodes)),
            "regular_10_tick_intervals": sum(e["regular"] for e in episodes),
            "at_least_one_gap_gt_10_ticks": sum(e["max_gap"] > 10 for e in episodes),
            "total_rgb_captures": sum(e["captures"] for e in episodes),
            "total_control_steps": sum(e["steps"] for e in episodes),
        },
        "epsilon": EPS,
        "all": describe(pairs),
        "per_paradigm": {
            kind: describe([r for r in pairs if r["kind"] == kind])
            for kind in sorted({r["kind"] for r in pairs})
        },
        "user_blind_squared_error_lower_bound_by_horizon": floor,
    }


def main():
    if not __debug__:
        raise SystemExit("Re-enable assertions before verifying")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Trusted local cache, separate from the source files",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--shard-dir", type=Path, help="Directory of unmodified train-00000.tar etc."
    )
    inputs.add_argument(
        "--download",
        action="store_true",
        help="Download the 24 core shards one at a time",
    )
    inputs.add_argument(
        "--summarize-only", action="store_true", help="Require cached measurements"
    )
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    index = load_index("manifest.json", MANIFEST_HASH, args.work)
    shards = load_index("shards.json", SHARDS_HASH, args.work)["shards"]
    ids = {p["branches"]["intervention"] for p in index["pairs"]}
    core = [s for s in shards if set(s["episode_ids"]) & ids]
    assert len(core) == 24 and sum(len(s["episode_ids"]) for s in core) == 6000
    results = []
    for s in core:
        cache = args.work / (s["id"] + ".json")
        if not cache.exists():
            if args.summarize_only:
                raise FileNotFoundError(cache)
            if args.download:
                with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                    source = Path(tmp) / Path(s["path"]).name
                    download(s, source)
                    result = measure(s, source, index["pairs"])
            else:
                result = measure(
                    s, args.shard_dir / Path(s["path"]).name, index["pairs"]
                )
            part = cache.with_suffix(".tmp")
            part.write_text(json.dumps(result, sort_keys=True))
            part.replace(cache)
        r = json.loads(cache.read_text())
        assert (
            r["name"] == s["id"]
            and r["sha256"] == s["sha256"]
            and r["version"] == VERSION
        )
        assert len(r["episodes"]) == len(s["episode_ids"])
        results.append(r)
    summary = summarize(results)
    assert summary["all"]["n_pairs"] == len(index["pairs"]) == 2562
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
