"""Independent physics check of stationary and displaced rollouts, including the exact event."""

import argparse
import json
from pathlib import Path

from bag_audit import read, validate
from slip_world import Slip


def run(a):
    t = Slip(False)
    try:
        trials = sorted(
            f
            for d in a.dirs
            for f in d.rglob("*.json")
            if f.with_suffix(".npz").is_file()
        )
        for j, f in enumerate(trials):
            if j % a.workers != a.rank:
                continue
            g = a.out / f
            if g.exists():
                continue
            r = read(f)
            e = r["event"]
            t.choose(e["item"], e["tick"], e["direction"], e["mm"])
            score = validate(t, f)
            assert t.entry == r["event"]
            score.update(event=t.entry)
            g.parent.mkdir(parents=True, exist_ok=True)
            g.with_suffix(".tmp").write_text(json.dumps(score) + "\n")
            g.with_suffix(".tmp").replace(g)
            print(str(f), score["steps"], score["success"], score["still"], flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
