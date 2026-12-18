"""Interleaved 10 s tests of actual LIBERO camera throughput on the same policy.

One hundred publications at 10 Hz and one final control tick per trial. Only
timing is assessed. These rollouts extend far past the training distribution.
"""

import argparse
import gzip
import json
import random
from pathlib import Path

from clocks import scrub
from summarize import stats


def run(a):
    import torch

    from encode import Encoder, sample
    from evaluate import checkpoint
    from live import episode, launch, load_past

    if not a.model or not a.libero_python:
        raise ValueError("Please supply both interpreters and model path")
    assert not a.source.exists()
    torch.backends.cuda.matmul.allow_tf32 = True
    a.horizon = 101
    a.lead = 25
    a.revise = 6
    a.gripper = "history"
    cases = (2, 17, 21)
    task = json.loads(a.plan.read_text())
    encoder = Encoder(a.model)
    assert encoder.compact
    nets = {"repair": checkpoint(a.checkpoints / f"repair-{a.seed}" / "best.pt")}
    if a.action_graph:
        from replay_action import Captured

        nets["repair"] = Captured(nets["repair"])
    for item in task[:2]:
        row, *_ = load_past(a, item)
        encoder.get(*sample(row, a.data / item["folder"] / "observations", "prior"))
    conn, proc = launch(a.libero_python)
    records = []
    order = [True, False] * 3
    random.Random(20261219).shuffle(order)
    try:
        for n, (i, b) in enumerate((i, b) for i in cases for b in [0, 1]):
            for flag in [order[n], not order[n]]:
                encoder.unfiltered = a.events or flag
                a.on_ready = a.events and flag
                a.revise = 1 if a.on_ready else 6
                x = episode(
                    a, task[i], "repair/retain+late", b, nets, encoder, conn, None
                )
                x.update(index=i)
                entry = scrub(x)
                entry.update(
                    png_filter_zero=encoder.unfiltered, action_graph=a.action_graph
                )
                if a.events:
                    entry.update(on_ready=a.on_ready, revise_ms=a.revise)
                for f, s in zip(entry["frames"], x["frames"], strict=True):
                    f.update(
                        pre=s["pre"], reported=s["reported"], published=s["published"]
                    )
                for s, d in zip(entry["steps"], x["steps"], strict=True):
                    s["published"] = d["published"]
                records.append(entry)
                print(
                    i,
                    b,
                    flag,
                    len(x["frames"]),
                    len({d["version"] for d in x["compute"] if d["version"] >= 0}),
                    flush=True,
                )
                a.source.write_bytes(
                    gzip.compress(
                        "".join(
                            json.dumps(r, separators=(",", ":")) + "\n" for r in records
                        ).encode(),
                        mtime=0,
                    )
                )
    finally:
        try:
            conn.send(("close",))
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        conn.close()
        proc.wait(timeout=60)
        if proc.returncode:
            raise RuntimeError("Simulator failed")


def summarize(rows):
    costs = []
    pre = []
    server = []
    publish = []
    ages = []
    by_deadline = []
    per = []
    deadlines = {
        k: {"offered": 0, "used_next": 0}
        for k in (
            "by_revision",
            "between_revision_and_tick",
            "after_tick",
            "never_encoded",
        )
    }
    longest_by_run = []
    delays = []
    calls = []
    slot = []
    publish_err = []
    total = unique = missed = prev = attempts = accepted = processed = ready = 0
    for r in rows:
        assert (
            len(r["steps"]) == len(r["compute"]) == 101 and r["physics_steps"] == 5050
        )
        assert r["sim_ms"] == 10100
        seen = set()
        longest = consecutive = 0
        lead = r.get("revise_ms", 6)
        lookup = {f["frame"]: f for f in r["frames"]}
        assert len(lookup) == len(r["frames"])
        processed += len(r["frames"])
        attempts += len(r["revisions"])
        accepted += sum(v["accepted"] for v in r["revisions"])
        for f in r["frames"]:
            j = f["frame"]
            assert j < 100 and f["published"] == r["steps"][j]["published"]
            costs.append(f["total"])
            delays.append(f["start"] - f["published"])
            pre.append(f["pre"])
            server.append(f["reported"])
            publish.append(f["end"] - f["published"])
            by_deadline.append(f["end"] <= 100 * (j + 1))
            ready += int(f["end"] <= 10000)
        for j, (s, q) in enumerate(zip(r["steps"], r["compute"], strict=True)):
            assert j == s["tick"] == q["command"]
            if j < 100:
                publish_err.append(s["published"] - 100 * j)
            if j == 0:
                continue
            total += 1
            calls.append(q["compute_ms"])
            missed += int(s["missed"])
            v = q["version"]
            f = lookup.get(j - 1)
            if f is None:
                band = "never_encoded"
            elif f["end"] <= j * 100 - lead:
                band = "by_revision"
            elif f["end"] <= j * 100:
                band = "between_revision_and_tick"
            else:
                band = "after_tick"
            on_time = not s["missed"] and v == j - 1
            deadlines[band]["offered"] += 1
            deadlines[band]["used_next"] += int(on_time)
            consecutive = 0 if on_time else consecutive + 1
            longest = max(longest, consecutive)
            if s["missed"] or v < 0:
                continue
            assert v < j and lookup[v]["end"] <= q["sent"] + 0.001
            slot.append(j - v)
            ages.append(s["applied"] - lookup[v]["capture"])
            prev += int(v == j - 1)
            seen.add(v)
        longest_by_run.append(longest)
        unique += len(seen)
        per.append(len(seen))
    return {
        "runs": len(rows),
        "offered": total,
        "processed_including_drain": processed,
        "dropped": total - processed,
        "ready_by_end_of_10s": ready,
        "ready_per_s": round(ready / (10 * len(rows)), 3),
        "published_after_nominal_ms": stats(publish_err),
        "queued_ms": stats(delays),
        "client_before_post_ms": stats(pre),
        "server_reported_ms": stats(server),
        "encoder_ms": stats(costs),
        "encoder_le_100ms": sum(t <= 100 for t in costs),
        "publication_to_ready_ms": stats(publish),
        "ready_by_next_nominal_tick": sum(by_deadline),
        "previous_frame_used": prev,
        "distinct_consumed": unique,
        "ready_vs_nominal_cutoff": deadlines,
        "longest_consecutive_misses_of_next_tick": longest_by_run,
        "consumed_per_s": round(unique / (10 * len(rows)), 3),
        "per_10s_consumed": per,
        "age_at_action_ms": stats(ages),
        "lag_slots": stats(slot),
        "sent_ms": stats(calls),
        "missed_actions": missed,
        "revision_attempts": attempts,
        "accepted": accepted,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--features", type=Path, default=Path("embeddings"))
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--plan", type=Path, default=Path("plan.json"))
    ap.add_argument("--model", type=Path)
    ap.add_argument("--libero-python")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--action-graph", action="store_true")
    ap.add_argument(
        "--events",
        action="store_true",
        help="Compare revision upon arrival up to -1 ms with the -6 ms poll. Use filter zero in both arms.",
    )
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--source", type=Path, default=Path("sustain.jsonl.gz"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.collect:
        run(a)
    rows = list(
        map(json.loads, gzip.decompress(a.source.read_bytes()).decode().splitlines())
    )
    assert len(rows) == 12 and len({r["action_graph"] for r in rows}) == 1
    result = {
        "action_graph": rows[0]["action_graph"],
        "settings": {
            "seed": a.seed,
            "ticks": 101,
            "offer_frames": 100,
            "lead_ms": 25,
            "revise_ms": 6,
            "gripper": "history",
            "indices": [2, 17, 21],
        },
    }
    assignment = "png_filter_zero"
    labels = ["pillow", "filter_zero"]
    if "on_ready" in rows[0]:
        assert all(
            r["png_filter_zero"] and r["revise_ms"] == (1 if r["on_ready"] else 6)
            for r in rows
        )
        result["settings"]["revise_ms"] = [6, 1]
        assignment = "on_ready"
        labels = ["poll", "on_ready"]
    for flag, name in zip((False, True), labels, strict=True):
        g = [r for r in rows if r[assignment] == flag]
        assert [(r["index"], r["branch"]) for r in g] == [
            (i, b) for i in (2, 17, 21) for b in (0, 1)
        ]
        result[name] = summarize(g)
    if a.out:
        a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    main()
