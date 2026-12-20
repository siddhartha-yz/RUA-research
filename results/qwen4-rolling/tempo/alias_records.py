"""Match the original and temporal action interfaces on the predeclared synonym test."""

import argparse
from pathlib import Path

from alias_tasks import generate
from amend_effect import collect as replay
from amend_records import collect

from extract import save

PLAN = {
    "current": ("noun1", "role", "depth/smooth.npz"),
    "temporal": ("noun16", "role", "depth/temporal.npz"),
    "brief": ("noun_fast", "brief", "depth/temporal.npz"),
    "ora": ("noun_ora", "brief", "ora_plain/smooth.npz"),
    "direct": ("noun_pi", "direct", None),
    "raw": ("noun_pi", "raw", None),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--only", nargs="+", choices=list(PLAN))
    p.add_argument("--skip-replay", action="store_true")
    a = p.parse_args()
    jobs = generate()
    data = {}
    for k in a.only or PLAN.keys():
        data[k] = [collect(a.root, x, PLAN[k]) for x in jobs]
        print(k, len(data[k]), sum(x["ok"] for x in data[k]), flush=True)
    raw = {}
    if not a.skip_replay:
        raw = replay(a.root, "noun1", "nounX", data["current"], ("identical", "mean"))
    save(a.output, {"runs": data, "replays": raw})
