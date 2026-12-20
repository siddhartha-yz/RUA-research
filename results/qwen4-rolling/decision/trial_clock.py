"""Collect only frame times from the public RoboColosseum evaluation viewer.

uv run --with pyarrow python trial_clock.py LOCAL_CACHE
The input is the 66 Ora comparisons in the three published groups. The only
saved fields are public comparison ID, side, policy name, nominal rate, count
and the timing / score fields. No images, raw joint traces or evaluator details.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, urljoin
from io import BytesIO
import argparse
import json
import time
import re

HERE = Path(__file__).resolve().parent
PUBLIC = "https://robocolosseum.ai/api/eval/review/"
PEERS = ("pi05-yam", "groot-n17-yam", "gpt-6-2-astra-yam")


def fetch(path):
    for t in range(3):
        try:
            req = Request(PUBLIC + path, headers={"Accept": "application/json"})
            with urlopen(req, timeout=35) as res:
                assert res.headers.get_content_type() == "application/json"
                return json.loads(res.read(10_000_000))
        except Exception as e:
            reason = type(e).__name__, getattr(e, "code", None)
            if reason[1] in (401, 403, 404):
                break
            time.sleep(1 + t)
    raise RuntimeError(reason) from None


def attachment(d, run, path):
    (entry,) = [x for x in d["files"] if x["path"] == path]
    link = urljoin(PUBLIC, entry["url"])
    u = urlsplit(link)
    if u.scheme == "http":
        u = u._replace(scheme="https")
        link = u.geturl()
    assert u.scheme == "https" and u.hostname in {
        "robocolosseum-api.onrender.com",
        "robocolosseum.ai",
    }
    assert u.path == f"/api/eval/review/runs/{run}/dataset/file"
    size = entry["size"]
    assert 0 < size <= 32_000_000
    for t in range(3):
        try:
            with urlopen(link, timeout=40) as res:
                value = res.read(size + 1)
                assert len(value) == size
                return value
        except Exception as e:
            reason = type(e).__name__, getattr(e, "code", None)
            if reason[1] in (401, 403, 404):
                break
            time.sleep(1 + t)
    raise RuntimeError(reason) from None


def shared_events(d, run, layout):
    import pyarrow.parquet as pq

    clock = layout["clock"]
    start = clock["episode_start_monotonic_s"]
    stop = clock["episode_end_monotonic_s"]
    assert clock["unit"] == "seconds" and stop > start
    payload = attachment(d, run, "meta/episodes/chunk-000/file-000.parquet")
    (rows,) = pq.read_table(BytesIO(payload), columns=["roboeval/shared"]).to_pylist()
    events = rows["roboeval/shared"]
    assert len(events) == clock["event_count"]
    assert [
        e["sample_monotonic_s"] for e in events if e["kind"] == "episode_start"
    ] == [start]
    assert [e["sample_monotonic_s"] for e in events if e["kind"] == "episode_end"] == [
        stop
    ]
    spans = []
    chunks = []
    missing = 0
    for e in events:
        if e["kind"] != "inference":
            continue
        a = e["observation_monotonic_s"]
        b = e["action_ready_monotonic_s"]
        if a is None or b is None:
            missing += 1
            continue
        assert start <= a <= b <= stop
        spans.append([a - start, b - start])
        detail = json.loads(e["details_json"])
        chunks.append([detail["start_step"], detail["executable_prefix_length"]])
    (ending,) = [
        json.loads(e["details_json"]) for e in events if e["kind"] == "episode_end"
    ]
    return dict(
        episode_s=stop - start,
        grid_s=layout["grid_end_monotonic_s"] - layout["grid_start_monotonic_s"],
        calls=spans,
        calls_missing=missing,
        chunks=chunks,
        executed=ending["control_steps"],
    )


def inspect(row, folder):
    ident = row["id"]
    assert re.fullmatch("ev_[a-f0-9]{32}", ident)
    file = folder / (ident + ".json")
    if file.exists():
        return
    datasets = fetch(f"assignments/{ident}/datasets")["datasets"]
    info = {"id": ident}
    for dataset in datasets:
        side = dataset["side"]
        policy = dataset["policy"].split("@")[0]
        assert side in ("A", "B") and side not in info
        assert policy in ("Ora", row["opponent"])
        item = {"policy": policy, "available": dataset["available"]}
        info[side] = item
        if not dataset["available"]:
            continue
        run = dataset["run_id"]
        assert re.fullmatch("run_[a-f0-9]{32}", run)
        d = fetch(f"runs/{run}/dataset")
        assert not d.get("test")
        n = d["frame_count"]
        fps = d["fps"]
        frames = d["frames"]
        assert len(frames) == n and n > 0 and fps > 0
        assert all(
            f["index"] == i and abs(f["timestamp"] - i / fps) < 1e-4
            for i, f in enumerate(frames)
        )
        item.update(frames=n, fps=fps, capture_s=[f["captured_at"] for f in frames])
        meta = json.loads(attachment(d, run, "meta/colosseum.json"))
        assert (
            meta["assignment_id"] == ident
            and meta["run_id"] == run
            and meta["side"] == side
        )
        assert meta["execution_enabled"] and not meta["test"]
        item["success"] = meta["outcome"]["success"]
        item["score"] = meta["outcome"]["partial_success"]
        item["horizon"] = meta["policy"]["model"].get("max_horizon")
        item["control_hz"] = meta["policy"]["model"].get("control_hz")
        if policy == "Ora":
            item["is_rl169"] = (
                meta["policy"]["model"].get("runtime_profile")
                == "rl169-yam-linear-fp8-20261204"
            )
        item["clock"] = meta["timestamp_semantics"]
        if "training_layout" in meta:
            item.update(shared_events(d, run, meta["training_layout"]))
        else:
            item["time_base"] = meta.get("capture_timestamp_semantics")
    temp = file.with_suffix(".part")
    temp.write_text(json.dumps(info, allow_nan=False) + "\n")
    temp.replace(file)


def batch(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(inspect, r, folder): r for r in rows}
        for i, f in enumerate(as_completed(pending), 1):
            try:
                f.result()
            except Exception as e:
                ident = pending[f]["id"][-6:]
                import traceback

                print(
                    "Could not verify",
                    ident,
                    type(e).__name__,
                    traceback.extract_tb(e.__traceback__)[-1].lineno,
                    str(e)[:55] if isinstance(e, RuntimeError) else "",
                    flush=True,
                )
                failures.append(ident)
            if i % 10 == 0 or i == len(rows):
                print(i, "of", len(rows), "processed", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} incomplete pairs")


def snapshot():
    return [
        q
        for q in json.loads((HERE / "results/external_audit.json").read_text())[
            "robocolosseum"
        ]["rows"]
        if q["opponent"] in PEERS
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    batch(snapshot(), a.folder)
