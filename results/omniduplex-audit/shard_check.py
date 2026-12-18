"""Read the first episode metadata from each public training shard via HTTP Range."""

import collections
import concurrent.futures
import hashlib
import io
import json
import tarfile
import time

import requests

repo = "https://huggingface.co/datasets/habaniu/Libero-OmniDuplex/resolve/2c073f829d3b058643badf22ac3abde4ae53d949/demonstrations/"


def inspect(s):
    for n in range(4):
        try:
            end = 2 ** (21 + min(1, n)) - 1
            with requests.get(
                repo + s["path"],
                headers={"Range": f"bytes=0-{end}"},
                timeout=40,
                stream=True,
            ) as r:
                if r.status_code != 206:
                    raise ValueError(r.status_code)
                buf = io.BytesIO(r.content)
            with tarfile.open(fileobj=buf, mode="r:") as tf:
                for m in tf:
                    if not m.name.endswith("/episode.json"):
                        continue
                    b = tf.extractfile(m).read()
                    j = json.loads(b)
                    assert j["id"] in s["episode_ids"]
                    rgb = j["streams"]["rgb"]
                    return {
                        "shard": s["id"],
                        "episode": j["id"],
                        "sha256": hashlib.sha256(b).hexdigest(),
                        "control_hz": j["clock"]["control_hz"],
                        "rgb_hz": rgb.get("sampling_hz"),
                        "rgb_shape": rgb["shape"],
                        "ticks_total": j["clock"]["control_steps"],
                        "first": rgb.get("first_tick"),
                        "replay": "mujoco.replay" in j.get("extensions", {}),
                    }
        except Exception:
            if n == 3:
                raise
            time.sleep(n + 1)
    raise ValueError(s["id"])


index = requests.get(repo + "shards.json", timeout=30)
index.raise_for_status()
shards = index.json()["shards"]
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    rows = list(pool.map(inspect, shards))
print(
    json.dumps(
        {
            "bytes_total": sum(s["bytes"] for s in shards),
            "n": len(rows),
            "rgb_hz": collections.Counter(r["rgb_hz"] for r in rows),
            "control_hz": collections.Counter(r["control_hz"] for r in rows),
            "n_replay": sum(r["replay"] for r in rows),
            "samples": rows,
        },
        indent=2,
    )
)
