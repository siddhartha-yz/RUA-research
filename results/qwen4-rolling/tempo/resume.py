"""Branch a recorded teacher rollout and query the visual policy again from live pixels.

This is offline data generation. The new teacher sees the same observations as the
unaltered teacher. No target poses, velocity correction, or replay of a suffix.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from demos import pixels, store
from scene import STOCK, Table, camera, frozen
from wire import pi


def source(idx, y):
    home = "teach" if idx < 200 else "jitter"
    return Path(home) / f"{idx:05d}/{y}.npz"


def trial(t, agent, path, new, when, seed, limit, keep, controller):
    with np.load(path) as f:
        ref = {k: f[k] for k in ("init", "states", "checks", "actions", "hand", "rgb")}
    old = int(path.stem)
    code = int(old >= 3)
    assert int(new >= 3) == code
    cue = (2 + code) if when == "lift" else code
    k = (
        int(np.flatnonzero(ref["checks"][:, cue])[0]) + 1
        if when in ("lift", "contact")
        else int(when)
    )
    assert 0 <= k < min(limit, len(ref["actions"]))
    init = ref["init"]
    obs = t.reset(init)
    x, image, u, flags = [], [], [], []
    states = [t.snapshot()]
    renders = 0

    def step(v, replay=False):
        nonlocal obs, renders
        pose = camera(obs, STOCK[new])["hand"]
        rgb = pixels(obs)
        if replay:
            np.testing.assert_array_equal(pose, ref["hand"][t.n])
            if not np.array_equal(rgb, ref["rgb"][t.n]):
                renders += 1
                rgb = ref["rgb"][t.n]
        x.append(pose)
        image.append(rgb)
        u.append(v.copy())
        obs, bits = t.step(v)
        flags.append(bits)
        states.append(t.snapshot())

    for v in ref["actions"][:k]:
        step(v, True)
    np.testing.assert_array_equal(ref["states"][: k + 1], states)
    if k:
        np.testing.assert_array_equal(ref["checks"][:k], flags)
    issued = 0
    while t.n < limit and not (t.end > 0).any():
        agent.send([camera(obs, STOCK[new])], seed if not issued else None)
        cmd, _ = agent.get()
        issued += 1
        for v in cmd[0, :5]:
            step(v)
            if t.n >= limit or (t.end > 0).any():
                break
    g = t.end > 0
    assert len(states) == t.n + 1
    score = dict(
        initial=frozen(init),
        success=bool(g[new]),
        old=old,
        goal=new,
        stage=when,
        fork=k,
        seed=seed,
        renders=renders,
        requests=issued,
        policy=controller,
        **t.outcome(),
    )
    z = None
    if score["success"] or keep:
        z = {
            "init": init,
            "hand": x,
            "actions": u,
            "rgb": image,
            "checks": flags,
            "states": states,
        }
    return score, z


def main(a):
    import os

    native = bool(os.getenv("OPENPI_LIBERO"))
    label = "openpi" if native else "rlinf"
    agent = pi(steps=10 if native else 5, chunk=10 if native else 5)
    t = Table()
    try:
        for begin in a.begin:
            for i in range(begin, begin + a.count):
                if i % a.workers != a.rank:
                    continue
                for old, new in a.directions.split(","):
                    path = source(i, int(old))
                    if (
                        not path.exists()
                        or not json.loads(path.with_suffix(".json").read_bytes())[
                            "success"
                        ]
                    ):
                        continue
                    for stamp in a.at.split(","):
                        for r in range(a.attempts):
                            dest = a.out / f"{old}{new}" / stamp / f"{i:05d}" / str(r)
                            if dest.with_suffix(".json").exists():
                                if (
                                    json.loads(dest.with_suffix(".json").read_bytes())[
                                        "success"
                                    ]
                                    and not a.all
                                ):
                                    break
                                continue
                            info, z = trial(
                                t,
                                agent,
                                path,
                                int(new),
                                stamp,
                                a.seed + 103 * i + 1013 * r,
                                a.cap,
                                a.keep,
                                label,
                            )
                            info.update(idx=i, attempt=r)
                            store(dest, info, z)
                            print(
                                i,
                                old,
                                new,
                                stamp,
                                r,
                                info["fork"],
                                info["steps"],
                                int(info["success"]),
                                info["stable"],
                                flush=True,
                            )
                            if info["success"] and not a.all:
                                break
    finally:
        t.close()
        agent.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--begin", type=int, nargs="+", default=[50, 200])
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--directions", default="43,34")
    p.add_argument("--at", default="lift")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--seed", type=int, default=7477901)
    p.add_argument("--cap", type=int, default=200)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--all", action="store_true")
    p.add_argument("--keep", action="store_true")
    main(p.parse_args())
