"""Why did a qualifying placement stop qualifying when we held longer?"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from demos import store
from pulse_task import Display
from scene import NEUTRAL


def after(env, f, row):
    g = row["goal"]
    env.configure(row["windows"], row["colors"], row["tint"])
    target = int(g >= 3)
    with np.load(f.with_suffix(".npz")) as z:
        env.reset(z["initial"])
        a = z["actions"]
        s = z["states"]
        assert len(a) == row["steps"]
        for j, u in enumerate(a):
            env.step(u)
            np.testing.assert_array_equal(env.snapshot(), s[j + 1])
        assert env.end[g] == len(a)
        keep = NEUTRAL.copy()
        keep[-1] = a[-1, 6]
    start = env.xyz()[target]
    events = []
    for _k in range(50):
        _, flags = env.step(keep)
        diff = env.xyz()[target] - start
        events.append(
            (
                int(flags[9 + g]),
                int(flags[4 + g]),
                int(flags[target]),
                round(1000 * float(np.linalg.norm(diff)), 3),
                round(1000 * float(diff[2]), 3),
            )
        )
    data = np.array(events)
    check = json.loads((Path("audit") / f).read_bytes())
    still, _valid, _contact, l2, z = data.T
    assert int(still.sum()) == check["still"] and l2.max() == check["max_drift_mm"]
    return {
        "case": row["case"],
        "pair": row["pair"],
        "goal": g,
        "steps": len(a),
        "marks": events,
    }


def run(a):
    table = Display(False)
    try:
        sources = [f for folder in a.source for f in sorted(folder.rglob("*.json"))]
        for j, f in enumerate(sources):
            if j % a.workers != a.rank:
                continue
            assert not f.is_absolute()
            dest = a.out / f.with_suffix("")
            if dest.with_suffix(".json").is_file():
                continue
            r = json.loads(f.read_bytes())
            if r["success"] and r["pair"] % 5 < 4:
                store(dest, after(table, f, r), None)
                print(f, flush=True)
    finally:
        table.close()


def combine(a):
    d = {}
    for name in a.source:
        rows = [
            json.loads(f.read_bytes()) for f in sorted((a.out / name).rglob("*.json"))
        ]
        d[str(name)] = rows
        print(name, len(rows))
    a.combine.write_bytes(
        gzip.compress(
            json.dumps(
                d, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode(),
            mtime=0,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--combine", type=Path)
    a = p.parse_args()
    (combine if a.combine else run)(a)
