"""Release a decision at a comparable physical event, not a fixed word count or time.

An evaluator intervention, with exact physics replays. It is not a deployed
event detector or timed score. When no lift occurs, both branches count as
failures and the full blind attempt is retained.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from scene import NEUTRAL, Table
from student import prep
from twins import rollout


def initial(t, z, model, hold):
    obs = t.reset(z)
    hand = None
    queue = []
    u = NEUTRAL.copy()
    outputs = {
        "initial": z,
        "states": [t.snapshot()],
        "actions": [],
        "hand": [],
        "checks": [],
        "language": [],
    }
    pick = prep(1)
    first = -1
    for j in range(240):
        v, hand = form(obs, hand, u, pick)
        if not queue:
            queue = list(model.predict(v)[:4])
        u = queue.pop(0)
        obs, bits = t.step(u)
        outputs["states"].append(t.snapshot())
        outputs["actions"].append(u)
        outputs["checks"].append(bits)
        outputs["hand"].append(hand)
        outputs["language"].append(pick)
        if first < 0 and bits[3]:
            first = j + 1
        if (t.end > 0).any():
            break
        if first > 0 and j + 1 >= first + hold:
            break
    return first, outputs, t.outcome()


def run(a):
    models = {k: Infer(Path(k) / "12000.pt") for k in a.names.split(",")}
    delays = list(map(int, a.delays.split(",")))
    t = Table()
    try:
        jobs = [(name, i) for name in models for i in range(a.start, a.start + a.count)]
        random.Random(77410).shuffle(jobs)
        for index, (key, i) in enumerate(jobs):
            if index % a.workers != a.rank:
                continue
            model = models[key]
            case = t.train_start(4000 + i, a.spread)
            first, shared, observed = initial(t, case, model, max(delays))
            for pause in delays:
                at = first + pause if first > 0 else 240
                missing = (
                    first < 0
                    or at >= 240
                    or at > len(shared["actions"])
                    or any(0 < k <= at for k in observed["stable"])
                )
                if missing:
                    at = len(shared["actions"])
                    assert all(k < 0 for k in observed["stable"])
                for y in (3, 4):
                    target = a.out / key / f"pause{pause}" / str(i) / str(y)
                    if target.with_suffix(".json").exists():
                        continue
                    if missing:
                        trace = shared
                        stats = observed
                    else:
                        trace = rollout(t, case, model, y, shared["actions"], at)
                        stats = t.outcome()
                        np.testing.assert_array_equal(
                            trace["states"][: at + 1], shared["states"][: at + 1]
                        )
                    success = not missing and stats["stable"][y] > 0
                    score = dict(
                        **stats,
                        case=i,
                        y=y,
                        at=at,
                        first_lift=first,
                        missing=missing,
                        pause=pause,
                        success=bool(success),
                    )
                    store(target, score, trace)
                    print(
                        key,
                        i,
                        y,
                        first,
                        at,
                        pause,
                        int(success),
                        stats["steps"],
                        flush=True,
                    )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--names", default="resume-control,resumed,match1,pair1")
    p.add_argument("--start", type=int, default=1200)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--delays", default="0,15")
    p.add_argument("--spread", type=float, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
