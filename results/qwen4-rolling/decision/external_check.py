"""Recount public scores of two external robot evaluations of Ora.

Provide a private scratch directory for the original public pages. Share only
numeric summaries and record identifiers, not full pages, videos or comments.
The RoboColosseum board and comparison index are live and will change.
"""

from pathlib import Path
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
from statistics import mean, median
import subprocess

RC = "https://robocurve.org/all-runs/runs.75dd4d3d42c4.json"
AB = "https://robocolosseum.ai/api/list_ab_evaluations"
RANK = "https://robocolosseum.ai/api/leaderboard?robot=yam&track=open"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p, url, fetch):
    if fetch and not p.exists():
        tmp = p.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--max-time",
                "60",
                "--max-filesize",
                "55000000",
                "--retry",
                "3",
                "--retry-delay",
                "3",
                "--proto",
                "=https",
                "-sSf",
                "-H",
                "Accept: application/json"
                if p.suffix == ".json"
                else "Accept: text/html",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        if p.suffix == ".json":
            json.loads(tmp.read_bytes())
        tmp.replace(p)
    return p


def calls(row, root, fetch):
    url = row["log"]
    assert re.fullmatch(
        r"https://runs\.robocurve\.org/omni-2026-12-05/logs/[\w-]+\.html", url
    )
    p = load(root / url.rsplit("/", 1)[1], url, fetch)
    s = p.read_text()

    # Numeric summary fields only. Text is optional and individual replies
    # may include a status; this is not a reasoning-turn counter.
    def number(key):
        m = re.search(r"<dt>" + key + r"</dt>\s*<dd>([\d.]+)(?: s)?</dd>", s)
        return float(m[1]) if m else None

    m = re.search(r"(\d+) of (\d+) replies had text", s)
    n = re.search(r"<th[^<>]*>Model calls</th>\s*<td[^<>]*>(\d+)", s)
    if n:
        assert int(n[1]) == row["calls"]
    return dict(
        sha=digest(p),
        mean_ms=number("mean inference latency") * 1000
        if number("mean inference latency") is not None
        else None,
        horizon=number("action_horizon"),
        duration=number("duration"),
        replies=int(m[2]) if m else None,
        with_text=int(m[1]) if m else None,
    )


def numeric(vals):
    a = [x for x in vals if x is not None]
    if not a:
        return dict(n=0)
    return dict(
        n=len(a),
        mean=round(mean(a), 6),
        median=round(median(a), 6),
        minimum=round(min(a), 6),
        maximum=round(max(a), 6),
    )


def rc_summary(rows):
    assert all((q["score"] == 1) == (q["outcome"] == "complete") for q in rows)
    result = dict(
        n=len(rows),
        instructions=len(set(q["instruction"] for q in rows)),
        score=numeric([x["score"] for x in rows]),
        outcome=dict(Counter(x["outcome"] for x in rows)),
        operator=dict(Counter(x["operator_score"] for x in rows)),
        both=sum(x["score"] == 1 and x["operator_score"] == "success" for x in rows),
        end=dict(Counter(x["termination"] for x in rows)),
        to_score=numeric([x["time_to_score_s"] for x in rows]),
        wall=numeric([x["wall_clock_s"] for x in rows]),
        requests=sum(x["calls"] for x in rows),
    )
    # Retrospective counts only. Neither censoring nor stopping the real
    # experiment at these thresholds was randomized.
    result["full_by_second"] = {
        k: {
            str(t): sum(
                x["score"] == 1 and x[k] is not None and x[k] <= t for x in rows
            )
            for t in (30, 60, 90, 120, 150, 180, 200)
        }
        for k in ("time_to_score_s", "wall_clock_s")
    }
    if rows and "log_values" in rows[0]:
        logs = [x["log_values"] for x in rows]
        fields = ("mean_ms", "horizon", "duration", "replies", "with_text")
        result["per_run"] = {k: numeric([q[k] for q in logs]) for k in fields}
        means = [q["mean_ms"] for q in logs if q["mean_ms"] is not None]
        result["mean_above_chunk_period"] = sum(x > 1000 / 6 for x in means)
        result["matched_text_counts"] = sum(
            x["calls"] == x["log_values"]["replies"] for x in rows
        )
        result["text"] = sum(x["with_text"] or 0 for x in logs)
        result["replies_counted"] = sum(x["replies"] or 0 for x in logs)
    return result


def robocurve(root, fetch, per_run):
    p = load(root / "rcdata.json", RC, fetch)
    r = json.loads(p.read_bytes())
    rows = [
        q
        for q in r["runs"]
        if r["models"].get(q["model"]) == "Ora"
        and q["benchmark"] == "robodojo-rc-tier-1"
    ]
    assert rows and len(set(x["id"] for x in rows)) == len(rows)
    assert len(set((x["task"], x["trial"]) for x in rows)) == len(rows)
    if per_run:
        directory = root / "rc_logs"
        directory.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=2) as ex:
            for row, nums in zip(
                rows, ex.map(lambda r: calls(r, directory, fetch), rows)
            ):
                row["log_values"] = nums

    def groups(field):
        return {
            k: rc_summary([x for x in rows if x[field] == k])
            for k in sorted(set(q[field] for q in rows))
        }

    out = dict(
        source=digest(p),
        versions=sorted({q["model"] for q in rows}),
        judges=sorted({q["grade_id"] for q in rows}),
        all=rc_summary(rows),
        task=groups("task"),
        outcome=groups("outcome"),
    )
    if per_run:
        out["runs"] = [
            {
                **{
                    k: r[k]
                    for k in (
                        "task",
                        "trial",
                        "calls",
                        "score",
                        "time_to_score_s",
                        "wall_clock_s",
                        "operator_score",
                        "termination",
                        "log",
                    )
                },
                **r["log_values"],
            }
            for r in rows
        ]
    return out


def comparison(q):
    a, b = ("A", "B") if q["policyA"] == "Ora" else ("B", "A")
    win = "tie" if q["winner"] == "tie" else "win" if q["winner"] == a else "loss"
    assert q["winner"] in ("tie", a, b)
    return dict(
        ora=q["partialSuccess" + a],
        peer=q["partialSuccess" + b],
        opponent=q["policy" + b].split("@")[0],
        result=win,
        has_feedback=bool(q["feedback"]),
        id=q["id"],
        count=q.get("taskDifficultyObservations"),
    )


def vs(rows):
    wins = [q for q in rows if q["result"] == "win"]
    return dict(
        n=len(rows),
        feedback=sum(q["has_feedback"] for q in rows),
        verdict=dict(Counter(q["result"] for q in rows)),
        ora_full=sum(q["ora"] == 1 for q in rows),
        other_full=sum(q["peer"] == 1 for q in rows),
        both=sum(q["ora"] == q["peer"] == 1 for q in rows),
        win_not_full=sum(q["ora"] != 1 for q in wins),
        win_zero=sum(q["ora"] == 0 for q in wins),
    )


def colosseum(root, fetch):
    p = load(root / "col_all.json", AB, fetch)
    rating = load(root / "board.json", RANK, fetch)
    pairs = json.loads(p.read_bytes())["evaluations"]
    rows = [
        comparison(q)
        for q in pairs
        if q["finalized"]
        and not q["test"]
        and (q.get("track") or "open") == "open"
        and q["robotId"] == "yam"
        and "Ora" in (q["policyA"], q["policyB"])
    ]
    assert rows and len({x["id"] for x in rows}) == len(rows)
    rated = [q for q in rows if (q["count"] or 0) > 0]
    keys = (
        "rank",
        "evals",
        "ratingEvals",
        "wins",
        "losses",
        "ties",
        "fullSuccesses",
        "successRate",
        "ratingComputedAt",
    )
    standings = json.loads(rating.read_bytes())["board"]
    board = {
        x["policy"].split("@")[0]: {k: x.get(k) for k in keys}
        for x in standings
        if x["policy"] in ("Ora", "qwen4-35b-a3b-yam@rig-v1")
        or x["policy"].startswith("pi05-yam@")
    }

    def grouped(a):
        return {
            j: vs([q for q in a if q["opponent"] == j])
            for j in sorted(set(q["opponent"] for q in a))
        }

    return dict(
        source=digest(p),
        rating=digest(rating),
        board=board,
        ranked_open=sum(
            x.get("status") != "pending"
            and (x.get("evals") or 0) > 0
            and type(x.get("score")) in (float, int)
            for x in standings
        ),
        rows=rows,
        public=vs(rows),
        positive_difficulty_count=vs(rated),
        public_by_opponent=grouped(rows),
        positive_by_opponent=grouped(rated),
        pi05=[q for q in rows if q["opponent"] == "pi05-yam"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--per-run",
        action="store_true",
        help="Also read the public numerical summaries of all 120 run pages.",
    )
    a = p.parse_args()
    a.directory.mkdir(exist_ok=True, parents=True)
    data = dict(
        robocurve=robocurve(a.directory, a.fetch, a.per_run),
        robocolosseum=colosseum(a.directory, a.fetch),
    )
    print(data["robocurve"]["all"])
    print(data["robocolosseum"]["public_by_opponent"].get("pi05-yam"))
    a.output.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
