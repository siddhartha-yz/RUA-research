"""First-second timing audit. No inference of real-time whole-task success."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from revision_report import HERE, at, objective, quantiles, raw_check, read, validate


def attach_unmatched(folder, observations):
    """Use the same camera and prediction. Replay the actually applied delay."""
    paths = sorted((folder / "check").glob("[0-9][0-9][0-9]"))
    for x in observations:
        if x["match"] is not None:
            continue
        i, k = x["source"], x["trial"]
        name = paths[i].name
        p = Path(name) / f"{k:02d}"
        logs = folder / "continuation" / p
        paired = folder / "check" / p
        assert read(folder / "cont-audit" / p / "measured.json")["verified"]
        case = read(folder / "continuation" / f"{i:02d}-{k}.json")
        info = read(logs / "measured.json")
        with np.load(paths[i] / "initial.npz", allow_pickle=False) as start:
            ref = raw_check(paired / "keep.npz", read(paired / "keep.json"), start)[0]
            entry = raw_check(logs / "measured.npz", info, start, ref)
        assert entry["t"] == x["submit"] and entry["lag"] == x["first"] - x["submit"]
        assert case == {"source": i, "trial": k, "lag": entry["lag"], **info["score"]}
        with (
            np.load(logs / "measured.npz", allow_pickle=False) as m,
            np.load(paired / "fresh.npz", allow_pickle=False) as f,
        ):
            np.testing.assert_array_equal(m["extra"], f["extra"])
            np.testing.assert_array_equal(m["plans"][1], f["plans"][1])
        x["continuation"] = case


def combined(records, study):
    validate(study)
    rows = {
        (r["source"], r["trial"]): r
        for r in study["rows"]
        if r["trial"] != 8 and "fresh" in r
    }
    assert len(rows) == len(records) > 0
    lead = []
    send = []
    data = []
    inserted = []
    times = []
    missed = 0
    missed_rounds = 0
    trace = []
    pairs = Counter()
    continued = Counter({"lift": 0, "success": 0, "saved": 0, "lost": 0})
    unchanged = [
        r
        for r in study["rows"]
        if r["trial"] != 8 and not r["blocked"] and "fresh" not in r
    ]
    for x in records:
        assert set(x) == {
            "source",
            "trial",
            "event",
            "submit",
            "first",
            "request_ms",
            "begin_ms",
            "read_ms",
            "ready_ms",
            "sent_ms",
            "observed_ms",
            "end_ms",
            "match",
        } | ({"continuation"} if x["match"] is None else set())
        r = rows.pop((x["source"], x["trial"]))
        event = x["event"]
        t = x["submit"]
        first = x["first"]
        assert event == r["trigger"] and t == at(event)
        assert 1 <= t <= first <= 10
        req = x["request_ms"]
        ready = x["ready_ms"]
        assert 100 * t <= req <= x["begin_ms"] <= x["read_ms"] <= ready
        issued = x["sent_ms"]
        observations = x["observed_ms"]
        assert len(issued) == len(observations) == 10
        assert req <= issued[t]
        assert x["end_ms"] >= 1000
        n = 0
        for j, (s, e) in enumerate(zip(issued, observations, strict=True)):
            assert 100 * j <= s <= e <= (issued[j + 1] if j < 9 else x["end_ms"])
            if j >= first:
                assert ready <= s
            send.append(s - 100 * j)
            data.append(e - s)
            n += int(e > 100 * (j + 1))
        missed += n
        missed_rounds += int(n > 0)
        times.append(ready - req)
        inserted.append(10 - first)
        lead.append(10 - t)
        if first < 10:
            trace.append(issued[first] - event)
        label = (
            "keep"
            if first == 10
            else "late2"
            if first == t + 2
            else "fresh"
            if first == t
            else None
        )
        assert x["match"] == label
        pairs[label or "different"] += 1
        if label is None:
            v = x["continuation"]
            assert set(v) == {
                "source",
                "trial",
                "lag",
                "first",
                "second",
                "seen",
                "lift",
            }
            assert v["source"] == r["source"] and v["trial"] == r["trial"]
            assert v["lag"] == first - t
            assert all(type(v[k]) is bool for k in ("first", "second", "seen", "lift"))
        else:
            v = r[label]
        old = objective(r, "keep", "success")
        new = int(v["first"] and v["second"])
        continued["lift"] += int(v["lift"])
        continued["success"] += new
        continued["saved"] += int(new > old)
        continued["lost"] += int(new < old)
    assert not rows
    return {
        "n": len(records),
        "with_simulated_followup": {
            "on_trigger": dict(continued),
            "n_including_untriggered": len(records) + len(unchanged),
            **{
                k: continued[k] + sum(objective(r, "keep", k) for r in unchanged)
                for k in ("success", "lift")
            },
        },
        "matches": dict(pairs),
        "replacement_used": sum(x > 0 for x in inserted),
        "opportunities": sum(lead),
        "commands_used": sum(inserted),
        "pred_ms": quantiles(times),
        "within_100": sum(t <= 100 for t in times),
        "within_200": sum(t <= 200 for t in times),
        "read_ms": quantiles([x["read_ms"] - x["request_ms"] for x in records]),
        "sim_event_to_issued_ms": quantiles(trace),
        "launch_to_command_ms": quantiles(
            [
                x["sent_ms"][x["first"]] - x["request_ms"]
                for x in records
                if x["first"] < 10
            ]
        ),
        "ms_after_boundary": quantiles(send),
        "step_sim_ms": quantiles(data),
        "overrun_steps": missed,
        "overrun_rounds": missed_rounds,
        "duration_ms": quantiles([x["end_ms"] for x in records]),
        "slots_until_use": dict(
            Counter(x["first"] - x["submit"] for x in records if x["first"] < 10)
        ),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--study", type=Path, default=HERE / "revision_scores.json.gz")
    a = p.parse_args()
    group = json.loads(gzip.decompress(a.study.read_bytes()))
    observations = (
        [read(path) for path in sorted(a.raw.glob("??-?.json"))]
        if a.raw
        else json.loads(
            gzip.decompress((HERE / "revision_clock_scores.json.gz").read_bytes())
        )
    )
    if a.raw:
        attach_unmatched(a.raw.parent, observations)
    result = combined(observations, group)
    if a.export:
        a.export.write_bytes(
            gzip.compress(
                json.dumps(observations, allow_nan=False, sort_keys=True).encode(),
                mtime=0,
            )
        )
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
