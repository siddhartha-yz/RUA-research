"""Build the offline Ora evidence viewer from the two numeric summaries."""

import argparse
import json
from pathlib import Path
import re


def comparisons(snapshot):
    """Match editorial notes to the score and anonymous comparison ID."""
    groups = snapshot["public_by_opponent"]
    matches = snapshot["rows"]
    fields = ["ora", "peer", "result", "opponent"]
    rows = {v["id"][-6:]: {k: v[k] for k in fields} for v in matches}
    assert len(rows) == len(matches)
    notes = {}
    page = (Path(__file__).parent / "community.md").read_text()
    for line in page.splitlines():
        if not re.match(r"^\| [0-9a-f]{6} \|", line):
            continue
        ident, title, score, *rest = [s.strip() for s in line.strip("|").split("|")]
        if ident not in rows:
            continue
        row = rows[ident]
        assert round(row["ora"] * 100) == int(score)
        if len(rest) == 3:
            assert row["opponent"] == "pi05-yam"
            assert round(row["peer"] * 100) == int(rest[0])
            assert row["result"] == {"Ora": "win", "平": "tie", "π0.5": "loss"}[rest[1]]
        notes.setdefault(ident, dict(title=title, note=rest[-1], **row))
    return dict(
        groups=groups, all=snapshot["public"], notes=notes, sequence=list(notes)
    )


def build(folder):
    def read(name):
        return json.loads((folder / name).read_text())

    external = read("external_audit.json")
    ora = read("ora_audit.json")
    keep = (
        "trial",
        "task",
        "operator_score",
        "score",
        "wall_clock_s",
        "time_to_score_s",
        "log",
    )
    rows = [{k: x[k] for k in keep} for x in external["robocurve"]["runs"]]
    assert len(rows) == 120
    clips = {"全部 36 份日志": ora["total"]}
    for k, v in ora["clips"].items():
        if "counts" in v:
            clips[k] = v["counts"]

    def short(z):
        return {
            g: {
                **{k: [z[g][k]["p50"], z[g][k]["p95"]] for k in ("age", "rtt", "gap")},
                "n": z[g]["n"],
                "repeat": z[g]["repeat"],
                "hold": z[g]["command"]["three_steps"]["unchanged"],
            }
            for g in ("direct", "after_text")
        }

    data = dict(
        rows=rows,
        clips={k: short(v) for k, v in clips.items()},
        ab=comparisons(external["robocolosseum"]),
    )
    return (
        (Path(__file__).parent / "audit_template.html")
        .read_text()
        .replace(
            "/*PAYLOAD*/null",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(build(a.results))
