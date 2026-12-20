"""Development with the five trained edges and fresh resets. No timing claims."""

import argparse
import json
from pathlib import Path

import numpy as np
from act import form
from compose_actor import Deliver, Grab
from compose_map import OBJECTS, SITES
from demos import store
from scene import NEUTRAL, Table, camera, frozen


def roll(table, motor, init, y, limit=180):
    obs = table.reset(init)
    motor.reset()
    condition = np.zeros(7, dtype="f")
    item = OBJECTS[y]
    condition[item] = 1.0
    condition[2 + SITES[y]] = 1.0
    actions = []
    plans = []
    prev = NEUTRAL.copy()
    old = None
    stack = []
    physical = [table.snapshot()]
    trace = []
    checks = []
    for t in range(limit):
        u = stack.pop(0) if stack else NEUTRAL.copy()
        if not stack:
            packet, old = form(obs, old, prev, condition)
            next_plan = motor.predict(packet)
            plans.append(next_plan)
            skip = int(t != 0)
            stack.extend(next_plan[skip : skip + 4])
            trace.append([t, *motor.status[-1]])
        else:
            old = camera(obs, "")["hand"]
        obs, flags = table.step(u)
        physical.append(table.snapshot())
        actions.append(u)
        prev = u.copy()
        checks.append(flags)
        if table.end[y] > 0:
            break
    timeline = np.array(trace)
    started = np.flatnonzero(timeline[:, 4])
    lifted = np.flatnonzero(np.array(checks)[:, 2 + item])
    release = np.flatnonzero(np.diff(np.array(actions)[:, 6]) < 0)

    def first(seq):
        return int(seq[0]) if len(seq) else -1

    info = dict(
        goal=y,
        init=frozen(init),
        success=bool(table.end[y] > 0),
        handoff=first(timeline[started, 0]),
        lifted=first(lifted + 1),
        released=first(release + 1),
        high=float(timeline[:, 3].max()),
        **table.outcome(),
        **motor.card,
    )
    return info, {
        "initial": init,
        "plans": plans,
        "trace": trace,
        "actions": actions,
        "checks": checks,
        "states": physical,
    }


def run(a):
    table = Table()
    try:
        grasp = Grab(a.weights)
        models = {s: Deliver(a.model / s, grasp, a.threshold) for s in a.name}
        for case in range(a.start, a.start + a.count):
            if (case - a.start) % a.workers != a.rank:
                continue
            init = table.train_start(case, 0.015)
            for y in a.goal:
                for name, m in models.items():
                    file = a.out / name / str(case) / str(y)
                    if file.with_suffix(".json").exists():
                        assert (
                            json.loads(file.with_suffix(".json").read_bytes())["digest"]
                            == m.card["digest"]
                        )
                        continue
                    info, z = roll(table, m, init, y)
                    store(file, info, z)
                    print(
                        case,
                        y,
                        name,
                        *(
                            info[k]
                            for k in (
                                "success",
                                "steps",
                                "lifted",
                                "handoff",
                                "released",
                            )
                        ),
                        flush=True,
                    )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--name",
        nargs="+",
        default=["factored-3107", "translated-3107", "aligned-3107"],
    )
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument(
        "--goal", type=int, nargs="+", choices=range(5), default=list(range(5))
    )
    p.add_argument("--start", type=int, default=37200)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
