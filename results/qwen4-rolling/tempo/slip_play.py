"""Replay a fixed-delay (not wall-clock) policy facing an unannounced object perturbation."""

import argparse
from pathlib import Path

import numpy as np
from act import Infer
from bag_eval import outcome
from bag_model import Arm, intent
from demos import pixels, store
from scene import NEUTRAL, frozen
from slip_world import Slip, initial


def act(world, net, init, items, lag, direction, when, chunk, limit, mm=30):
    world.choose(items[0], when, direction, mm)
    obs = world.reset(init)
    arm = Arm()
    prev = NEUTRAL.copy()
    condition = intent(items)
    states, commands, flags, frames = [world.snapshot()], [], [], []
    queue = []
    wait = None
    calls, trace, marks = [], [], []
    for i in range(limit):
        h = arm.observe(obs, prev)
        if wait is not None:
            queue.extend(wait)
            wait = None
        if i >= lag and len(queue) <= 1:
            view = pixels(obs)
            pred = net.predict((view, h, condition))
            start = len(queue)
            wait = [(i, k, pred[k, :7].copy()) for k in range(start, start + chunk)]
            calls.append((i, start))
            marks.append([i, float(pred[0, 7])])
            frames.append(frozen(view)[:16])
        if queue:
            idx, offset, u = queue.pop(0)
        else:
            idx = offset = -1
            u = NEUTRAL.copy()
            u[-1] = prev[-1]
        obs, b = world.step(u)
        commands.append(u)
        trace.append((idx, offset))
        states.append(world.snapshot())
        flags.append(b)
        prev = u.copy()
        if world.done(items):
            break
    assert world.entry is not None
    row = outcome(world, items)
    row.update(
        initial=frozen(init),
        start=frozen(states[0]),
        event=world.entry,
        lag=lag,
        alpha=np.round(marks, 5).tolist(),
        limit=limit,
        chunk=chunk,
        begin=0,
    )
    return row, {
        "init": init,
        "states": states,
        "checks": flags,
        "actions": commands,
        "calls": calls,
        "trace": trace,
        "images": frames,
    }


def run(a):
    world = Slip()
    try:
        models = {p.parent.name: Infer(p) for p in a.weights}
        assert len(models) == len(a.weights)
        items = list(map(int, a.items))
        assert len(set(items)) == len(items) and 1 <= len(items) <= 2
        for j in range(a.start, a.start + a.count):
            if (j - a.start) % a.workers != a.rank:
                continue
            init = initial(world, j)
            for name, net in models.items():
                for chunk in a.chunks:
                    for when in a.when:
                        before = None
                        for direction in a.dirs:
                            f = (
                                a.dest
                                / (name + "-n" + str(chunk) + "-t" + str(when))
                                / str(j)
                                / str(direction)
                            )
                            if f.with_suffix(".json").exists():
                                continue
                            r, z = act(
                                world,
                                net,
                                init,
                                items,
                                a.lag,
                                direction,
                                when,
                                chunk,
                                a.limit,
                                a.mm,
                            )
                            here = frozen(np.array(z["states"][: when + 1]))
                            if before is not None:
                                assert here == before
                            before = here
                            r.update(
                                layout=j,
                                kind=name,
                                direction=direction,
                                when=when,
                                mm=a.mm,
                            )
                            store(f, r, z)
                            print(
                                name,
                                j,
                                chunk,
                                when,
                                direction,
                                r["success"],
                                r["steps"],
                                r["lift"][items[0]],
                                r["event"]["overlap"],
                                flush=True,
                            )
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--items", default="6")
    p.add_argument("--start", type=int, default=27000)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--when", nargs="+", type=int, default=[24, 32])
    p.add_argument("--dirs", nargs="+", type=int, default=[-1, 0, 2, 4, 6])
    p.add_argument("--chunks", nargs="+", type=int, default=[4])
    p.add_argument("--mm", type=int, default=30)
    p.add_argument("--lag", type=int, default=7)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    a = p.parse_args()
    assert all(1 <= n <= 7 for n in a.chunks)
    run(a)
