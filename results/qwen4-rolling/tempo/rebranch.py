"""Query a new visual policy from the actual pose reached before the target became clear.

All actions up to the boundary are replayed to reconstruct the full controller state.
Only the continuation can become a label for the new request. The same starting scene,
initial motion and query seed are used for the possible continuations.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import pixels, store
from options import OPTIONS, prefix
from pose import varying
from scene import NEUTRAL, STOCK, Table, camera, frozen
from wire import pi


def proposal(t, net, init, mode, k):
    obs = t.reset(init)
    prior = NEUTRAL.copy()
    last = None
    u = []
    poses = [t.snapshot()]
    queue = []
    for _ in range(k):
        state, last = form(obs, last, prior, np.zeros(7, "f"))
        if not queue:
            queue = list(prefix(net, state, mode)[:4])
        prior = queue.pop(0)
        u.append(prior)
        obs, _ = t.step(prior)
        poses.append(t.snapshot())
    return np.stack(u), np.stack(poses)


def rollout(t, worker, init, y, plan, poses, seed, cap):
    obs = t.reset(init)
    states = [t.snapshot()]
    actions = []
    hand = []
    rgb = []
    checks = []
    k = len(plan)
    sent = 0

    def execute(v):
        nonlocal obs
        hand.append(camera(obs, "")["hand"])
        rgb.append(pixels(obs))
        actions.append(v.copy())
        obs, flags = t.step(v)
        checks.append(flags)
        states.append(t.snapshot())

    for u in plan:
        execute(u)
    np.testing.assert_array_equal(poses, states)
    assert t.n == k and not (t.end > 0).any()
    while t.n < cap and not (t.end > 0).any():
        worker.send([camera(obs, STOCK[y])], seed if sent == 0 else None)
        acts, _ = worker.get()
        sent += 1
        for v in acts[0, :5]:
            execute(v)
            if t.n >= cap or (t.end > 0).any():
                break
    success = bool(t.end[y] > 0)
    row = dict(
        **t.outcome(),
        goal=y,
        success=success,
        seed=seed,
        at=k,
        calls=sent,
        prefix=frozen(poses)[:16],
        start=frozen(poses[0]),
        initial=frozen(init),
        moved=[int(z) for z in np.max(np.array(checks[:k])[:, :4], axis=0)],
    )
    data = {"init": init, "states": states, "actions": actions, "checks": checks}
    if success:
        data.update(rgb=rgb, hand=hand)
    return row, data


def samples(a):
    for j in range(a.start, a.start + a.count):
        if a.random:
            rng = np.random.default_rng(a.salt + j)
            mode = rng.choice(a.modes.split(","))
            k = int(rng.choice(list(map(int, a.arrive.split(",")))))
            yield j, str(mode), k
        else:
            for mode in a.modes.split(","):
                for k in map(int, a.arrive.split(",")):
                    yield j, mode, k


def run(a):
    native = bool(os.getenv("OPENPI_LIBERO"))
    teacher = pi(10, 10) if native else pi(5, 5)
    world = None
    try:
        print(teacher.meta, flush=True)
        net = Infer(a.weights)
        world = Table()
        for i, (j, mode, k) in enumerate(samples(a)):
            if i % a.workers != a.rank:
                continue
            init = varying(world.train_start(j, a.spread), j, a.sigma, a.salt)
            plan, poses = proposal(world, net, init, mode, k)
            for y in map(int, a.labels):
                target = a.out / mode / f"t{k}" / str(j) / str(y)
                if target.with_suffix(".json").exists():
                    continue
                row, z = rollout(
                    world, teacher, init, y, plan, poses, a.seed + 17 * j, a.limit
                )
                row.update(
                    case=j, mode=mode, native=native, sigma=a.sigma, spread=a.spread
                )
                store(target, row, z)
                print(
                    j,
                    mode,
                    k,
                    y,
                    int(row["success"]),
                    row["steps"],
                    row["moved"],
                    flush=True,
                )
    finally:
        if world:
            world.close()
        teacher.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=13000)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--arrive", default="16,32")
    p.add_argument("--modes", default=",".join(OPTIONS))
    p.add_argument("--labels", default="01234")
    p.add_argument("--limit", type=int, default=240)
    p.add_argument("--seed", type=int, default=73931182)
    p.add_argument("--sigma", type=float, default=0.020)
    p.add_argument("--salt", type=int, default=7031563)
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--random", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args())
