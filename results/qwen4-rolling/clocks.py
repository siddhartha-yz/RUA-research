"""Export only timestamps, frame numbers and deadline flags. Check the public timing table."""

import argparse
import gzip
import json
from pathlib import Path

from summarize import latency


def scrub(r):
    out = {
        k: r[k]
        for k in ("mode", "branch", "index", "elapsed_ms", "sim_ms", "physics_steps")
    }
    out["steps"] = [
        {k: s[k] for k in ("tick", "applied", "step_end", "missed")} for s in r["steps"]
    ]
    out["compute"] = [
        {k: s[k] for k in ("command", "sent", "version", "compute_ms")}
        for s in r["compute"]
    ]
    out["frames"] = [
        {k: s[k] for k in ("frame", "capture", "start", "end", "total")}
        for s in r["frames"]
    ]
    if "revisions" in r:
        out["revisions"] = [
            {
                "accepted": t["accepted"],
                **{
                    q: {
                        k: t[q][k] for k in ("command", "sent", "version", "compute_ms")
                    }
                    for q in ("primary", "alternative")
                },
            }
            for t in r["revisions"]
        ]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--table", type=Path, default=Path("clocks.jsonl.gz"))
    p.add_argument("--report", type=Path, default=Path("live.json"))
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    if args.source:
        lines = [
            json.dumps(scrub(json.loads(s)), sort_keys=True, separators=(",", ":"))
            for s in args.source.read_text().splitlines()
        ]
        args.table.write_bytes(
            gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)
        )
    logs = list(
        map(json.loads, gzip.decompress(args.table.read_bytes()).decode().splitlines())
    )
    report = json.loads(args.report.read_text())
    assert report["all"] == latency(logs)
    qwen = [r for r in logs if not r["mode"].startswith("bit")]
    assert report["qwen_only"] == latency(qwen)
    assert report["qwen_switch_only"] == latency([r for r in qwen if r["branch"]])
    assert len({(r["mode"], r["branch"], r["index"]) for r in logs}) == len(logs)
    for mode, group in report.get("updates", {}).items():
        subset = [r for r in qwen if r["mode"].endswith("+late") == (mode == "late")]
        assert group["all"] == latency(subset)
        assert group["switch"] == latency([r for r in subset if r["branch"]])
        revisions = [q for r in subset for q in r["revisions"]]
        assert group["attempts"] == len(revisions)
        assert group["accepted"] == sum(q["accepted"] for q in revisions)
        for r in subset:
            for q in r["revisions"]:
                assert q["primary"]["version"] < q["alternative"]["version"]
                assert (
                    r["compute"][q["primary"]["command"]]
                    == q["alternative" if q["accepted"] else "primary"]
                )
    for mode, table in report["timing"].items():
        subset = [r for r in logs if r["mode"] == mode]
        assert table["all"] == latency(subset)
        assert table["switch"] == latency([r for r in subset if r["branch"]])
        for r in subset:
            c = report["outcomes"][mode]["scenes"][r["index"]]
            b = r["branch"]
            assert c["feature_ms"][b] == r["frames"][0]["end"]
            first = next(
                (
                    s["applied"]
                    for s, d in zip(r["steps"], r["compute"], strict=True)
                    if d["version"] >= 0 and not s["missed"]
                ),
                None,
            )
            assert c["first_ms"][b] == first
    print(
        "Verified all timing aggregates and per-branch update timestamps for",
        len(logs),
        "windows.",
    )


if __name__ == "__main__":
    main()
