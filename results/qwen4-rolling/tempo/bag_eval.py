"""Development-only mechanical test with target identities known in advance.
No planner, time feedback, simulator reward or task transition enters the policy.
"""

import argparse
from pathlib import Path

import numpy as np
from act import Infer
from bag_model import Arm, intent
from bag_world import Basket
from demos import pixels, store
from pose import varying
from scene import NEUTRAL, frozen

DEV = ("01", "10", "26", "62", "50", "14", "04", "15")
PROTECTED = ("02", "20", "16", "61", "25", "52", "46", "64")


def outcome(t, items):
    targets = list(items)
    b = t.first[targets]
    chronological = (b > 0).all() and (np.diff(b) > 0).all()
    visited = [i for i in np.argsort(t.first) if t.first[i] > 0]
    lifted = np.flatnonzero(t.lifted).tolist()
    return {
        "targets": targets,
        "first": t.first.tolist(),
        "end": t.end.tolist(),
        "last": t.latest.tolist(),
        "lift": t.lifted.tolist(),
        "contact": t.contact.tolist(),
        "success": t.done(targets),
        "steps": t.n,
        "ordered": bool(chronological),
        "native": bool(t.hits[targets].all()),
        "wrong": any(j not in targets for j in visited),
        "extra_lift": any(i not in targets for i in lifted),
    }


def trial(t, net, init, items, a):
    obs = t.reset(init)
    track = Arm()
    prev = NEUTRAL.copy()
    states = [t.snapshot()]
    actions = []
    checks = []
    marks = []
    queue = []
    code = intent(items)
    for i in range(a.limit):
        h = track.observe(obs, prev)
        if not queue:
            plan = net.predict((pixels(obs), h, code))
            assert plan.shape == (8, 8) and np.all(plan[:, 7] == plan[0, 7])
            marks.append([i, float(plan[0, 7])])
            queue = list(plan[: a.chunk, :7])
        prev = queue.pop(0)
        actions.append(prev)
        obs, b = t.step(prev)
        states.append(t.snapshot())
        checks.append(b)
        if t.done(items):
            break
    r = outcome(t, items)
    r.update(
        initial=frozen(init),
        start=frozen(states[0]),
        alpha=np.round(marks, 5).tolist(),
        chunk=a.chunk,
        limit=a.limit,
    )
    z = {"init": init, "states": states, "actions": actions, "checks": checks}
    return r, z


def run(a):
    nets = [(p.parent.name, Infer(p)) for p in a.weights]
    assert len(nets) == len({k for k, v in nets}) and 1 <= a.chunk <= 8
    t = Basket()
    try:
        codes = a.codes.split(",")
        if not a.authorized_test:
            assert not set(codes) & set(PROTECTED) and a.start >= 22500
        for j in range(a.start, a.start + a.count):
            init = varying(t.train_start(j, a.spread), j, a.sigma, a.seed)
            for k, key in enumerate(codes):
                if ((j - a.start) * len(codes) + k) % a.workers != a.rank:
                    continue
                items = list(map(int, key))
                assert len(set(items)) == len(items) and 1 <= len(items) <= 2
                for name, net in nets:
                    f = a.dest / name / str(j) / key
                    if f.with_suffix(".json").exists():
                        continue
                    row, z = trial(t, net, init, items, a)
                    row.update(case=j, sigma=a.sigma, spread=a.spread, seed=a.seed)
                    store(f, row, z)
                    print(
                        name,
                        j,
                        key,
                        int(row["success"]),
                        row["steps"],
                        row["first"],
                        row["end"],
                        flush=True,
                    )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--codes", default=",".join(DEV))
    p.add_argument("--start", type=int, default=22500)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--seed", type=int, default=72981)
    p.add_argument("--sigma", type=float, default=0.020)
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--authorized-test", action="store_true")
    run(p.parse_args())
