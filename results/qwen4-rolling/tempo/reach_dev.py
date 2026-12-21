"""Five demonstrated skills only. Perturbations defined without reading test cases."""

import argparse
import json
from pathlib import Path

import numpy as np
from compose_dev import roll
from demos import store
from pose import varying
from reach_actor import policies
from scene import Table


def shifts(table, case, suite):
    z = varying(table.train_start(case, 0.012), case, 0.02, 22916)
    bowl, bottle = [table.joints[k] for k in table.moving]
    x, y = z[bowl].copy(), z[bottle].copy()
    if suite == "swap":
        z[bowl][:2] = y[:2]
        z[bottle][:2] = x[:2]
    elif suite == "offset":
        z[bowl][1] -= 0.086
        z[bottle][1] += 0.095
    else:
        assert suite == "normal"
    return z


def run(a):
    table = Table()
    try:
        heads = policies(a.modes, seed=a.seed, folder=a.model, vision=a.vision)
        for i in range(a.count):
            case = a.start + i
            for b, suite in enumerate(a.suite):
                for k, y in enumerate(a.goal):
                    if ((i * len(a.suite) + b) * len(a.goal) + k) % a.workers != a.rank:
                        continue
                    init = shifts(table, case, suite)
                    for mode, policy in heads.items():
                        path = a.out / suite / str(case) / str(y) / mode
                        if path.with_suffix(".json").exists():
                            assert all(
                                json.loads(path.with_suffix(".json").read_bytes()).get(
                                    key
                                )
                                == val
                                for key, val in policy.card.items()
                            )
                            continue
                        row, buf = roll(table, policy, init, y, limit=a.limit)
                        start = buf["states"][0]
                        actual = np.stack(
                            [start[table.joints[name]] for name in table.movables[:3]]
                        )
                        err = None
                        if mode != "aligned":
                            err = np.round(
                                1e3 * (policy.grab.points[:, :2] - actual[:, :2]), 3
                            ).tolist()
                        row.update(suite=suite, case=case, error=err)
                        store(path, row, buf)
                        print(
                            suite,
                            case,
                            y,
                            mode,
                            row["lifted"],
                            row["handoff"],
                            row["success"],
                            row["steps"],
                            flush=True,
                        )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--modes",
        nargs="+",
        default=["moved", "local", "world_moved", "world", "aligned"],
    )
    p.add_argument("--start", type=int, default=48700)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--suite", nargs="+", default=["normal", "swap", "offset"])
    p.add_argument("--model", type=Path, default=Path("reachFit"))
    p.add_argument("--vision", type=Path, default=Path("reachVision"))
    p.add_argument("--goal", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--seed", type=int, default=1935)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
