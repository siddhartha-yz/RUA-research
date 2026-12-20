"""Offline trajectory synthesis. No function here may be used as an evaluation policy.

Try to make a successful cabinet demonstration usable for either placement.
Follow the identical prefix. Fit a smooth object path to terminal poses seen in
the rack demonstrations. Reject failures by rolling out the actual physics.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from demos import pixels, store
from scene import Table
from scipy.spatial.transform import Rotation


def hand(obs):
    return np.r_[
        obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
    ]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def path(x, b, goal, tilt, clear=0.09, duration=54):
    f = np.arange(duration + 1) / duration
    # In the approach, reach the height of the support before reaching its front edge.
    p = b[None, :3] + smooth((f[:, None] - 0.29) / 0.67) * (goal[None, :] - b[None, :3])
    p[:, 2] = (
        b[2]
        + smooth(f / 0.77) * (goal[2] + clear - b[2])
        - smooth((f - 0.76) / 0.24) * clear
    )
    # Rotate the held object smoothly. Yaw about its own long axis is free.
    axis = Rotation.from_quat(b[[4, 5, 6, 3]]).apply([0.0, 0.0, 1.0])
    aim = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
    rot, _ = Rotation.align_vectors(aim[None], axis[None])
    move = Rotation.from_rotvec(
        rot.as_rotvec()[None] * smooth((f[:, None] - 0.22) / 0.65)
    )
    return p + move.apply(x[:3] - b[:3]), move * Rotation.from_quat(x[3:7])


def tracking(obs, p, r, k, engaged):
    x = hand(obs)
    j = min(k + 1, len(p) - 1)
    k = min(k, len(p) - 1)
    dx = p[j] - p[k]
    err = p[k] - x[:3]
    w = (r[j] * r[k].inv()).as_rotvec()
    a = (r[k] * Rotation.from_quat(x[3:7]).inv()).as_rotvec()
    out = np.r_[
        (dx + 0.32 * err) / 0.013, (w + 0.32 * a) / 0.13, 1.0 if engaged else -1.0
    ]
    return out.clip(-1.0, 1.0)


def record(table, src, params, save=False):
    init = src["init"]
    obs = table.reset(init)
    x = []
    images = []
    u = []
    states = [table.snapshot()]
    events = []

    def step(action):
        nonlocal obs
        if save:
            images.append(pixels(obs))
        x.append(hand(obs))
        u.append(np.asarray(action).copy())
        obs, flags = table.step(action)
        states.append(table.snapshot())
        events.append(flags)

    for action in src["actions"]:
        step(action)
        if table.lifted[1]:
            break
    start = table.n
    assert start == np.flatnonzero(src["checks"][:, 3])[0] + 1
    np.testing.assert_allclose(states[-1], src["states"][start], atol=1e-8)
    target, tilt, clear, n, lag = params
    xx = hand(obs)
    p, r = path(xx, states[-1][24:31], np.array(target), np.deg2rad(tilt), clear, n)
    for k in range(n + lag + 24):
        step(tracking(obs, p, r, k, k < n + lag))
        if np.any(table.end >= 0):
            break
    meta = {
        "steps": table.n,
        "success": bool(table.end[3] > 0),
        "fork": start,
        "before": states[start][24:27].round(4).tolist(),
        "release": states[min(table.n, start + n + lag)][24:27].round(4).tolist(),
        "end": states[-1][24:27].round(4).tolist(),
        "stable": table.end.tolist(),
        "parameters": params,
    }
    data = {
        "init": init,
        "hand": x,
        "rgb": images,
        "actions": u,
        "states": states,
        "checks": events,
    }
    return meta, data


PARAMS = [
    ((-0.17, -0.195, 1.19), 58, 0.058, 52, 2),
    ((-0.17, -0.195, 1.19), 35, 0.058, 52, 2),
    ((-0.17, -0.195, 1.19), 10, 0.058, 52, 2),
    ((-0.17, -0.195, 1.19), 0, 0.058, 52, 2),
    ((-0.17, -0.195, 1.19), 70, 0.058, 52, 2),
]

# Pilot actions 0..4 sampled different release tilts. Prefer a consistent
# upright release after seeing training-only pilot successes and stability.
UPRIGHT = [
    ((-0.17, -0.195, 1.19), 0, 0.058, 52, 2),
    ((-0.18, -0.195, 1.163), 0, 0.058, 55, 3),
    ((-0.16, -0.206, 1.164), 4, 0.055, 54, 3),
]


def main(a):
    t = Table(render=a.render)
    try:
        for i in range(a.start, a.start + a.count):
            if i % a.workers != a.rank:
                continue
            home = "dry" if i < 50 else ("teach" if i < 200 else "jitter")
            s = Path(home) / f"{i:05d}" / "4.npz"
            if not s.exists():
                continue
            with np.load(s) as z:
                src = {k: z[k] for k in ("init", "actions", "states", "checks")}
            for j, param in enumerate((UPRIGHT if a.upright else PARAMS)[: a.tries]):
                stem = a.out / f"{i:05d}" / str(j)
                if stem.with_suffix(".json").exists():
                    if (
                        not a.all
                        and json.loads(stem.with_suffix(".json").read_bytes())[
                            "success"
                        ]
                    ):
                        break
                    continue
                meta, data = record(t, src, param, a.render)
                ok = meta["success"]
                print(
                    i,
                    j,
                    int(ok),
                    meta["fork"],
                    meta["release"],
                    meta["end"],
                    meta["stable"],
                    flush=True,
                )
                meta.update(
                    i=i, source=home, index=j, upright=a.upright, render=a.render
                )
                store(stem, meta, data if ok or a.keep else None)
                if ok and not a.all:
                    break
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--tries", type=int, default=len(PARAMS))
    for arg in ["all", "render", "keep", "upright"]:
        p.add_argument("--" + arg, action="store_true")
    main(p.parse_args())
