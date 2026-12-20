"""Recount the Ora timing comparison without pooling the two benchmarks.

python task_time.py --build FOLDER --out OUTPUT
python task_time.py --check PATH
The check is offline. Public data contains only scores, durations, counts and
evaluation keys. Absolute monotonic values are meaningful only inside a run.
"""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import math
import bench_clock
from trial_clock import HERE, PEERS, snapshot

OUTPUT = HERE / "results/task_time.json"
REFERENCE = HERE / "results/external_audit.json"


def stats(xs):
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "sum": round(math.fsum(xs), 6),
        "mean": round(mean(xs), 6),
        "median": round(median(xs), 6),
        "min": round(min(xs), 6),
        "max": round(max(xs), 6),
    }


def time_one(q):
    if not q["available"]:
        return None
    n = q["frames"]
    assert q["fps"] == q["control_hz"] == 30
    t = q["capture_s"]
    assert len(t) == n
    assert (q["score"] == 1) == q["success"]
    if q["policy"] == "Ora":
        assert q["is_rl169"] and q["horizon"] == 5
    out = dict(frames=n, horizon=q["horizon"], recorded_s=round(n / q["fps"], 9))
    if "episode_s" in q:
        assert q["clock"] == "30 Hz real elapsed grid after first successful action"
        assert all(x is None for x in t) and not q["calls_missing"]
        calls = q["calls"]
        assert len(calls) == len(q["chunks"])
        assert all(0 <= a <= b <= q["episode_s"] for a, b in calls)
        assert all(x[1] <= y[0] for x, y in zip(calls, calls[1:]))
        assert abs(q["grid_s"] - n / 30) < 0.04
        prefix = [z[1] for z in q["chunks"]]
        out.update(
            method="episode",
            s=q["episode_s"],
            executed=q["executed"],
            returned_steps={str(h): c for h, c in sorted(Counter(prefix).items())},
            response=stats([b - a for a, b in calls]),
        )
    else:
        assert q["time_base"] == "original seconds since recorder start"
        assert q["clock"] == "frame_index / nominal control FPS; no resampling"
        assert all(math.isfinite(x) and x >= 0 for x in t)
        assert all(a < b for a, b in zip(t, t[1:]))
        out.update(method="last_capture", s=t[-1], first_capture_s=t[0])
        if q["policy"] == "Ora":
            assert n % 5 == 0
            d = [b - a for a, b in zip(t, t[1:])]
            out["between_fives"] = stats(d[4::5])
            out["inside_five"] = stats([x for i, x in enumerate(d, 1) if i % 5])
    return out


def build(root):
    ref = json.loads(REFERENCE.read_text())
    pairs = []
    for r in snapshot():
        q = json.loads((root / "verified" / (r["id"] + ".json")).read_text())
        assert q["id"] == r["id"]
        o, p = sorted([q["A"], q["B"]], key=lambda v: v["policy"] != "Ora")
        assert o["policy"] == "Ora" and p["policy"] == r["opponent"]
        for who, score in [(o, r["ora"]), (p, r["peer"])]:
            if who["available"]:
                assert who["score"] == score
        pairs.append(
            dict(
                id=r["id"],
                opponent=r["opponent"],
                ora_score=r["ora"],
                peer_score=r["peer"],
                ora=time_one(o),
                peer=time_one(p),
            )
        )
    folder = root / "robocurve"
    assert (
        hashlib.sha256((folder / "rcdata.json").read_bytes()).hexdigest()
        == ref["robocurve"]["source"]
    )
    curve = []
    for r in bench_clock.validate(folder, False):
        astra = r["model"] == bench_clock.MODELS[2]
        entry = {k: r[k] for k in ["model", "task", "trial", "score"]}
        assert (r["score"] == 1) == (r["outcome"] == "complete")
        if astra:
            s = r["minutes"] * 60
            display = float(
                (
                    folder / (r["log"].split("/")[-1].split(".")[0] + ".seconds")
                ).read_text()
            )
            assert abs(display - s) <= 0.051 and "wall_clock_s" not in r
            entry.update(log_duration_s=display, method="minutes_x60")
        else:
            s = r["wall_clock_s"]
            entry.update(method="wall_clock_s", time_to_score_s=r["time_to_score_s"])
        entry["s"] = s
        if r["model"] == bench_clock.MODELS[0]:
            entry.update(operator=r["operator_score"], stop=r["termination"])
        curve.append(entry)
    data = dict(
        source_robocurve_sha256=ref["robocurve"]["source"], pairs=pairs, runs=curve
    )
    data["totals"] = recount(data)
    return data


def matched(rows):
    comparable = [r for r in rows if r["ora"] is not None and r["peer"] is not None]
    for r in comparable:
        assert r["ora"]["method"] == r["peer"]["method"]
    return dict(
        available=len(comparable),
        all=len(rows),
        ora=stats([r["ora"]["s"] for r in comparable]),
        peer=stats([r["peer"]["s"] for r in comparable]),
        ora_shorter=sum(r["ora"]["s"] < r["peer"]["s"] for r in comparable),
        ora_full=sum(r["ora_score"] == 1 for r in comparable),
        peer_full=sum(r["peer_score"] == 1 for r in comparable),
    )


def shared(rows, who):
    events = [r[who] for r in rows]
    total = sum(q["s"] for q in events)
    wait = sum(q["response"]["sum"] for q in events)
    return dict(
        n=len(events),
        elapsed_s=stats([q["s"] for q in events]),
        response_s=stats([q["response"]["sum"] for q in events]),
        response_fraction=round(wait / total, 8),
        calls=sum(q["response"]["n"] for q in events),
        steps=sum(q["executed"] for q in events),
    )


def recount(data):
    pairs = data["pairs"]
    ref = snapshot()
    assert [
        (r["id"], r["opponent"], r["ora_score"], r["peer_score"]) for r in pairs
    ] == [(r["id"], r["opponent"], r["ora"], r["peer"]) for r in ref]
    assert len({r["id"] for r in pairs}) == len(pairs) == 66
    for r in pairs:
        for k in ("ora", "peer"):
            q = r[k]
            if not q:
                continue
            assert q["s"] > 0 and abs(q["recorded_s"] - q["frames"] / 30) < 1e-6
            if q["method"] == "episode":
                assert q["response"]["n"] == sum(q["returned_steps"].values())
                assert 0 < q["response"]["sum"] <= q["s"]
            else:
                assert 0 <= q["first_capture_s"] < q["s"]
                if k == "ora":
                    a, b = q["between_fives"], q["inside_five"]
                    assert a["n"] + b["n"] == q["frames"] - 1
                    assert (
                        abs(q["first_capture_s"] + a["sum"] + b["sum"] - q["s"]) < 2e-6
                    )
                    assert b["max"] < 1 < a["min"]
    out = {}
    for peer in [*PEERS, "combined"]:
        sel = [q for q in pairs if peer == "combined" or q["opponent"] == peer]
        full = [q for q in sel if q["ora_score"] == q["peer_score"] == 1]
        caps = [
            q
            for q in sel
            if q["ora"] and q["ora"]["method"] == "last_capture" and q["peer"]
        ]
        events = [
            q for q in sel if q["ora"] and q["ora"]["method"] == "episode" and q["peer"]
        ]
        same = [
            q for q in events if q["ora"]["executed"] == q["peer"]["executed"] == 800
        ]
        group = dict(
            paired=matched(sel),
            both_full=matched(full),
            capture_only=matched(caps),
            episode_only=matched(events),
            same_800=matched(same),
        )
        for label, subset in [("episode", events), ("same800", same)]:
            if subset:
                group[label + "_by_side"] = {
                    w: shared(subset, w) for w in ["ora", "peer"]
                }
        if caps:
            for label, subset in [
                ("all", caps),
                ("both_full", [q for q in caps if q in full]),
            ]:
                if subset:
                    group[label + "_capture_gaps"] = {
                        k: dict(
                            n=sum(q["ora"][k]["n"] for q in subset),
                            s=round(sum(q["ora"][k]["sum"] for q in subset), 5),
                        )
                        for k in ("between_fives", "inside_five")
                    }
        out[peer] = group
    assert out["combined"]["paired"]["available"] == 64
    assert out["combined"]["capture_only"]["available"] == 53
    assert out["combined"]["episode_only"]["available"] == 11
    assert out["combined"]["same_800"]["available"] == 9
    assert out["combined"]["both_full"]["available"] == 6
    assert out[PEERS[2]]["both_full"]["available"] == 5
    rc = {}
    baseline = json.loads(REFERENCE.read_text())["robocurve"]
    assert data["source_robocurve_sha256"] == baseline["source"]
    rc_index = {(r["task"], r["trial"]): r for r in baseline["runs"]}
    assert len(data["runs"]) == 360
    for model in bench_clock.MODELS:
        rows = [r for r in data["runs"] if r["model"] == model]
        by_key = {(r["task"], r["trial"]): r for r in rows}
        assert len(rows) == len(by_key) == 120 and set(by_key) == set(rc_index)
        for key, r in by_key.items():
            assert r["s"] > 0
            if model == bench_clock.MODELS[0]:
                base = rc_index[key]
                assert (r["s"], r["score"], r["time_to_score_s"], r["operator"]) == (
                    base["wall_clock_s"],
                    base["score"],
                    base["time_to_score_s"],
                    base["operator_score"],
                )
            if model == bench_clock.MODELS[2]:
                assert (
                    r["method"] == "minutes_x60"
                    and abs(r["log_duration_s"] - r["s"]) <= 0.051
                )
        complete = [r for r in rows if r["score"] == 1]
        group = dict(
            all=stats([r["s"] for r in rows]),
            full=stats([r["s"] for r in complete]),
            other=stats([r["s"] for r in rows if r["score"] != 1]),
            by_task={
                k: dict(
                    full=sum(r["score"] == 1 for r in rows if r["task"] == k),
                    s=stats([r["s"] for r in rows if r["task"] == k]),
                )
                for k in sorted({r["task"] for r in rows})
            },
        )
        if model == bench_clock.MODELS[0]:
            group.update(
                to_full=stats([r["time_to_score_s"] for r in complete]),
                operator_full=stats(
                    [r["s"] for r in rows if r["operator"] == "success"]
                ),
                time_limit=sum(r["stop"] == "time_limit" for r in rows),
            )
        rc[model] = group
    return dict(robocolosseum=out, robocurve=rc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    if a.build:
        a.out.write_text(
            json.dumps(build(a.build), ensure_ascii=False, allow_nan=False, indent=1)
            + "\n"
        )
    v = json.loads((a.check or a.out).read_text())
    assert recount(v) == v["totals"]
    print("Verified 66 comparisons, 64 paired durations and 360 RoboCurve records")
    print(v["totals"]["robocolosseum"]["combined"]["paired"])
