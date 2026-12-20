"""Build a self-contained reader for elapsed vs nominal presentation time."""

from pathlib import Path
import argparse
import json
from task_time import OUTPUT, HERE, recount


def build(source, dest):
    data = json.loads(source.read_text())
    assert recount(data) == data["totals"]
    short = {"pairs": [], "runs": []}
    for p in data["pairs"]:
        d = {k: p[k] for k in ["id", "opponent", "ora_score", "peer_score"]}
        for side in ("ora", "peer"):
            raw = p[side]
            d[side] = (
                {
                    k: raw[k]
                    for k in ("s", "recorded_s", "method", "executed")
                    if k in raw
                }
                if raw
                else None
            )
        short["pairs"].append(d)
    for r in data["runs"]:
        short["runs"].append({k: r[k] for k in ("task", "model", "score", "s")})
    text = json.dumps(
        short, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = (HERE / "timing_template.html").read_text()
    assert template.count("__RECORDS__") == 1
    dest.write_text(template.replace("__RECORDS__", text))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=OUTPUT)
    a = p.parse_args()
    build(a.source, a.output)
