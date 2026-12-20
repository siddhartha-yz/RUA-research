"""Development only. Known answers and simulated delivery times isolate the low-level policy."""

import argparse
from pathlib import Path

from act import Infer, form
from demos import store
from scene import NEUTRAL, Table
from student import known, prep


def trial(table, net, case, y, arrive, chunk, cap, prefix=None):
    obs = table.reset(case)
    prev = NEUTRAL.copy()
    hand = None
    act = []
    history = []
    states = [table.snapshot()]
    samples = []
    checks = []
    q = []
    for i in range(cap):
        f = known(y) if i >= arrive else prep(int(y >= 3))
        v, hand = form(obs, hand, prev, f)
        if not q or i == arrive:
            policy = prefix if prefix is not None and i < arrive else net
            out = policy.predict(v)
            q = list(out[:chunk])
        prev = q.pop(0)
        act.append(prev)
        history.append(hand)
        samples.append(f)
        obs, flags = table.step(prev)
        checks.append(flags)
        states.append(table.snapshot())
        if table.end[y] > 0:
            break
    return {
        "actions": act,
        "language": samples,
        "hand": history,
        "states": states,
        "checks": checks,
        "initial": case,
    }


def main(a):
    net = Infer(a.weights)
    prefix = Infer(a.prefix) if a.prefix else None
    t = Table()
    try:
        for j in range(a.start, a.start + a.count):
            case = t.train_start(j + 4000, a.spread)
            for y in map(int, a.labels):
                for tick in map(int, a.arrive.split(",")):
                    root = a.dest / f"t{tick}" / f"{j:03d}" / str(y)
                    if root.with_suffix(".json").exists():
                        continue
                    data = trial(t, net, case, y, tick, a.chunk, a.cap, prefix)
                    score = t.outcome()
                    ok = bool(t.end[y] > 0)
                    store(root, dict(**score, y=y, case=j, at=tick, success=ok), data)
                    print(
                        j,
                        y,
                        tick,
                        int(ok),
                        score["steps"],
                        score["lift"],
                        score["first"],
                        flush=True,
                    )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--prefix", type=Path)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--labels", default="01234")
    p.add_argument("--arrive", default="0,65")
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--cap", type=int, default=210)
    main(p.parse_args())
