"""Collect single legs and physical continuations in one scene, for training only."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from bag_world import PROMPTS, Basket
from demos import pixels, store
from pose import varying
from scene import camera, frozen
from wire import pi


def advance(t, obs, worker, prompt, targets, seed, limit):
    checks, states, actions, rgb, hand = [], [t.snapshot()], [], [], []
    begin = t.n
    calls = 0
    while t.n < begin + limit and not t.done(targets):
        worker.send([camera(obs, prompt)], seed if not calls else None)
        acts, _ = worker.get()
        calls += 1
        for u in acts[0, :5]:
            hand.append(camera(obs, "")["hand"])
            rgb.append(pixels(obs))
            actions.append(u.copy())
            obs, f = t.step(u)
            checks.append(f)
            states.append(t.snapshot())
            if (
                t.done(targets)
                or t.n >= begin + limit
                or (sum(t.latest) > 0 and len(targets) == 1)
            ):
                break
        if len(targets) == 1 and sum(t.latest) > 0:
            break
    row = {
        "targets": list(targets),
        "seed": seed,
        "success": t.done(targets),
        "calls": calls,
        "start": frozen(states[0]),
        "begin": begin,
        "steps": t.n - begin,
        "total": t.n,
        "first": t.first.tolist(),
        "end": t.end.tolist(),
        "last": t.latest.tolist(),
        "lift": t.lifted.tolist(),
        "contact": t.contact.tolist(),
    }
    d = {"states": states, "actions": actions, "checks": checks}
    if row["success"]:
        d.update(rgb=rgb, hand=hand)
    return obs, row, d


def show(row):
    print(
        row["j"],
        row["targets"],
        int(row["success"]),
        row["steps"],
        np.flatnonzero(row["lift"]).tolist(),
        np.flatnonzero(row["last"]).tolist(),
        flush=True,
    )


def run(a):
    native = bool(os.getenv("OPENPI_LIBERO"))
    worker = pi(10, 10) if native else pi(5, 5)
    t = None
    try:
        t = Basket()
        print(worker.meta, flush=True)
        for i in range(a.start, a.start + a.count):
            for k, tag in enumerate(a.items):
                if ((i - a.start) * len(a.items) + k) % a.workers != a.rank:
                    continue
                v = int(tag)
                init = varying(t.train_start(i, a.spread), i, a.sigma, a.salt)
                name = a.out / "one" / str(i) / tag
                state = {
                    "j": i,
                    "native": native,
                    "initial": frozen(init),
                    "sigma": a.sigma,
                    "spread": a.spread,
                }
                if not name.with_suffix(".json").exists():
                    obs = t.reset(init)
                    obs, r, d = advance(
                        t, obs, worker, PROMPTS[v], [v], a.seed + 31 * i, a.limit
                    )
                    d["init"] = init
                    r.update(state)
                    store(name, r, d)
                    show(r)
                else:
                    r = json.loads(name.with_suffix(".json").read_text())
                    assert all(r[f] == b for f, b in state.items())
                    obs = None
                if not r["success"]:
                    continue
                choices = [int(x[1]) for x in a.edges.split(",") if x.startswith(tag)]
                assert v not in choices
                for w in choices:
                    to = a.out / "two" / str(i) / (tag + str(w))
                    if to.with_suffix(".json").exists():
                        continue
                    if obs is None:
                        with np.load(name.with_suffix(".npz")) as z:
                            obs = t.reset(init)
                            states = [t.snapshot()]
                            for u in z["actions"]:
                                obs, _ = t.step(u)
                                states.append(t.snapshot())
                            np.testing.assert_array_equal(z["states"], states)
                    assert t.done([v])
                    _, s, h = advance(
                        t,
                        obs,
                        worker,
                        PROMPTS[w],
                        [v, w],
                        a.seed + 31 * i + 1 + v,
                        a.limit,
                    )
                    s.update(state)
                    store(to, s, h)
                    show(s)
                    obs = None
    finally:
        if t is not None:
            t.close()
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=21100)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--items", default="0123456")
    p.add_argument("--edges", default="")
    p.add_argument("--limit", type=int, default=230)
    p.add_argument("--seed", type=int, default=7184300)
    p.add_argument("--salt", type=int, default=9023131)
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
