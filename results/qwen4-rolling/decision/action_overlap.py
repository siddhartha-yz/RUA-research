"""Inspect the order of requests and commands in public task logs.

from the directory of this script:
uv run --with pyarrow python action_overlap.py CACHE --fetch
The cache stores derived end-effector displacement, relative times and counters.
No messages, raw poses, images, evaluator details or robot settings are saved.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from collections import Counter, defaultdict
from statistics import median
from bisect import bisect_left, bisect_right
import math
import json
import re
import argparse
from trial_clock import HERE, fetch, attachment, PEERS


def compact_motion(d, run, root, key):
    """Read only the time grid and two measured end-effector positions."""
    import pyarrow.parquet as pq

    file = root / (key + ".motion.json")
    if file.exists():
        return
    layout = json.loads(attachment(d, run, "meta/colosseum.json"))["training_layout"]
    assert layout["units"]["observation.eef_position"] == "m"
    clock = layout["clock"]
    offset = layout["grid_start_monotonic_s"] - clock["episode_start_monotonic_s"]
    binary = attachment(d, run, "data/chunk-000/file-000.parquet")
    rows = pq.read_table(
        BytesIO(binary), columns=["timestamp", "observation.eef_position"]
    ).to_pylist()
    assert len(rows) == d["frame_count"]
    assert all(
        abs(t["timestamp"] - i / 30) < 1e-5 and len(t["observation.eef_position"]) == 6
        for i, t in enumerate(rows)
    )
    xyz = [e["observation.eef_position"] for e in rows]
    # Per 100 ms, keep just the larger of two net translations. No absolute pose.
    motion = [
        max(math.dist(a[:3], b[:3]), math.dist(a[3:], b[3:])) * 1000
        for a, b in zip(xyz, xyz[3:])
    ]
    file.write_text(
        json.dumps(dict(offset=offset, travel_mm=motion), allow_nan=False) + "\n"
    )


def fetch_pair(r, root):
    import pyarrow.parquet as pq

    key = r["id"]
    assert re.fullmatch("ev_[0-9a-f]{32}", key)
    cache = root / (key + ".json")
    if cache.exists() and (root / (key + ".motion.json")).exists():
        return
    links = fetch(f"assignments/{key}/datasets")["datasets"]
    assert len(links) == 2
    out = {}
    for ref in links:
        assert ref["available"]
        name = ref["policy"].split("@")[0]
        assert name in ("Ora", r["opponent"])
        side = "ora" if name == "Ora" else "peer"
        if side != "ora" and cache.exists():
            continue
        run = ref["run_id"]
        assert re.fullmatch("run_[0-9a-f]{32}", run)
        record = fetch(f"runs/{run}/dataset")
        assert not record["test"]
        if side == "ora":
            compact_motion(record, run, root, key)
        if cache.exists():
            continue
        payload = attachment(record, run, "meta/episodes/chunk-000/file-000.parquet")
        (rec,) = pq.read_table(
            BytesIO(payload), columns=["roboeval/shared", "roboeval/actions"]
        ).to_pylist()
        events = rec["roboeval/shared"]
        (start,) = [
            e["sample_monotonic_s"] for e in events if e["kind"] == "episode_start"
        ]
        (stop,) = [
            e["sample_monotonic_s"] for e in events if e["kind"] == "episode_end"
        ]
        calls = []
        for e in events:
            if e["kind"] != "inference":
                continue
            detail = json.loads(e["details_json"])
            calls.append(
                dict(
                    obs=e["observation_monotonic_s"] - start,
                    request=e["sample_monotonic_s"] - start,
                    ready=e["action_ready_monotonic_s"] - start,
                    plan=e["plan_id"],
                    count=detail["executable_prefix_length"],
                    step=detail["start_step"],
                )
            )
        actions = rec["roboeval/actions"]
        sent = []
        for a in actions:
            if a["kind"] != "sent_command":
                continue
            sent.append(
                [
                    a["command_monotonic_s"] - start,
                    a["plan_id"],
                    a["control_step"],
                    a["chunk_index"],
                    a["arm_id"],
                ]
            )
        out[side] = dict(calls=calls, sent=sent, elapsed=stop - start)
    if cache.exists():
        return
    assert set(out) == {"ora", "peer"}
    cache.write_text(json.dumps(out, allow_nan=False) + "\n")


def targets():
    return [
        r
        for r in json.loads((HERE / "results/task_time.json").read_text())["pairs"]
        if (r["ora"] or {}).get("method") == "episode"
    ]


OUTPUT = HERE / "results/action_overlap.json"
FIELDS = [
    "request",
    "ready",
    "first_cmd",
    "last_cmd",
    "next_first_cmd",
    "issued_before_request",
    "early_mm",
    "late_mm",
    "issued_ms",
]


def extract(row, side, batch, motion):
    """One row per *subsequent* request. Both arms must have an SDK send."""
    exp = row[side]
    assert abs(exp["s"] - batch["elapsed"]) < 1e-6
    calls = batch["calls"]
    assert len(calls) == exp["response"]["n"]
    assert (
        abs(sum(e["ready"] - e["obs"] for e in calls) - exp["response"]["sum"]) < 1e-5
    )
    first = defaultdict(dict)
    for t, plan, step, j, arm in batch["sent"]:
        if step is None:
            continue
        prev = first[step].get(arm)
        if prev is None or prev[0] > t:
            first[step][arm] = t, plan, j
    n = exp["executed"]
    assert set(first) == set(range(n))
    assert all(set(x) == {"left", "right"} for x in first.values())
    steps = [max(t for t, _, _ in first[i].values()) for i in range(n)]
    assert all(a < b for a, b in zip(steps, steps[1:]))
    assert calls[0]["step"] == 0
    for e in calls:
        assert 0 <= e["obs"] <= e["request"] <= e["ready"] <= exp["s"]
        for j in range(e["count"]):
            i = e["step"] + j
            if i >= n:
                break
            assert all(
                p == e["plan"] and h == j and t >= e["ready"]
                for t, p, h in first[i].values()
            )
    if motion:
        starts = [motion["offset"] + i / 30 for i in range(len(motion["travel_mm"]))]
    selected = []
    for previous, current in zip(calls, calls[1:]):
        i = current["step"]
        assert i == previous["step"] + previous["count"] and i <= n
        first_t = steps[previous["step"]]
        t4 = steps[i - 1]
        req = current["request"]
        resp = current["ready"]
        later = steps[i] if i < n else None
        assert resp > t4
        # Verify that the same order holds even if we take the other arm
        # or start the clock at observation availability.
        for t, _, _ in first[i - 1].values():
            assert (req < t4) == (req < t) == (current["obs"] < t)
        before = sum(t < req for t in steps[previous["step"] : i])
        if side == "ora":
            assert previous["count"] == 5
            assert all(
                sum(first[l][arm][0] < req for l in range(previous["step"], i))
                == before
                for arm in ("left", "right")
            )
        early = late = None
        if motion:
            a = bisect_left(starts, req)
            b = bisect_right(starts, resp - 0.1) - 1
            assert 0 <= a <= b - 3 and b < len(starts)
            assert (
                0 <= starts[a] - req < 1 / 30 and 0 <= resp - (starts[b] + 0.1) < 1 / 30
            )
            early = motion["travel_mm"][a]
            late = motion["travel_mm"][b]

        def ms(t):
            return round(t * 1000, 6) if t is not None else None

        selected.append(
            [
                ms(req),
                ms(resp),
                ms(first_t),
                ms(t4),
                ms(later),
                before,
                None if early is None else round(early, 6),
                None if late is None else round(late, 6),
                [ms(t) for t in steps[previous["step"] : i]],
            ]
        )
    return selected


def measure(rs):
    def summary(v):
        return dict(
            n=len(v),
            median=round(median(v), 4),
            min=round(min(v), 4),
            max=round(max(v), 4),
        )

    m = [dict(zip(FIELDS, q, strict=True)) for q in rs]
    for item in m:
        ticks = item["issued_ms"]
        assert item["first_cmd"] == ticks[0] and item["last_cmd"] == ticks[-1]
        assert all(a < b for a, b in zip(ticks, ticks[1:]))
        assert sum(t < item["request"] for t in ticks) == item["issued_before_request"]
    assert all(
        r["first_cmd"] < r["request"] < r["ready"] and r["last_cmd"] < r["ready"]
        for r in m
    )
    assert all(
        r["ready"] < r["next_first_cmd"] for r in m if r["next_first_cmd"] is not None
    )
    out = dict(
        n=len(m),
        previous_not_finished=sum(t["request"] < t["last_cmd"] for t in m),
        ready_by_next_tick=sum(t["ready"] <= t["last_cmd"] + 1000 / 30 for t in m),
        before={
            str(x): y
            for x, y in sorted(Counter(t["issued_before_request"] for t in m).items())
        },
        request_after_first=summary([t["request"] - t["first_cmd"] for t in m]),
        request_before_last=summary([t["last_cmd"] - t["request"] for t in m]),
        ready_minus_request=summary([t["ready"] - t["request"] for t in m]),
        ready_past_next_tick=summary(
            [t["ready"] - t["last_cmd"] - 1000 / 30 for t in m]
        ),
        last_to_next=summary(
            [
                t["next_first_cmd"] - t["last_cmd"]
                for t in m
                if t["next_first_cmd"] is not None
            ]
        ),
        first_to_next=summary(
            [
                t["next_first_cmd"] - t["first_cmd"]
                for t in m
                if t["next_first_cmd"] is not None
            ]
        ),
    )
    if m[0]["early_mm"] is not None:
        out.update(
            early_mm=summary([t["early_mm"] for t in m]),
            late_mm=summary([t["late_mm"] for t in m]),
            smaller_late=sum(t["late_mm"] < t["early_mm"] for t in m),
        )
    return out


def recount(rows):
    reference = targets()
    assert [(r["id"], r["opponent"]) for r in rows] == [
        (r["id"][-6:], r["opponent"]) for r in reference
    ]
    groups = defaultdict(list)
    for r, ref in zip(rows, reference, strict=True):
        for side in ("ora", "peer"):
            assert len(r[side]) == ref[side]["response"]["n"] - 1
            assert all(x[4] is not None for x in r[side][:-1])
            assert all(x[4] == y[2] for x, y in zip(r[side], r[side][1:]))
            assert all(len(x[-1]) == ref[side]["horizon"] for x in r[side])
            groups["Ora" if side == "ora" else r["opponent"]].extend(r[side])
    assert set(groups) == {"Ora", *PEERS[:2]}
    return {k: measure(v) for k, v in groups.items()}


def publish(root, output):
    pairs = []
    for r in targets():
        raw = json.loads((root / (r["id"] + ".json")).read_text())
        motion = json.loads((root / (r["id"] + ".motion.json")).read_text())
        pairs.append(
            dict(
                id=r["id"][-6:],
                opponent=r["opponent"],
                ora=extract(r, "ora", raw["ora"], motion),
                peer=extract(r, "peer", raw["peer"], None),
            )
        )
    obj = {
        "fields": FIELDS,
        "units": "ms relative to episode start, step count, mm",
        "pairs": pairs,
        "summary": recount(pairs),
    }
    output.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    rows = targets()
    if args.fetch:
        if args.root is None:
            p.error("--fetch needs a private cache directory")
        args.root.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i, _ in enumerate(
                pool.map(lambda r: fetch_pair(r, args.root), rows), 1
            ):
                print(i, "of", len(rows), flush=True)
    if args.root:
        publish(args.root, args.out)
    data = json.loads(args.out.read_text())
    assert data["fields"] == FIELDS and data["summary"] == recount(data["pairs"])
    if args.html:
        template = (HERE / "overlap_template.html").read_text()
        assert template.count("__DATA__") == 1
        payload = json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", r"\u003c")
        args.html.write_text(template.replace("__DATA__", payload))
    for k, v in data["summary"].items():
        print(
            k,
            v["previous_not_finished"],
            "/",
            v["n"],
            "next requests before the prior final command",
        )
        print("  request to response (ms)", v["ready_minus_request"])
