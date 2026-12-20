"""Train-time paired examples with a consistent vacant corner for the second item."""

import argparse
from pathlib import Path

import numpy as np
from bag_link import Follow, command, pose, read, retarget
from bag_tasks import ITEMS, TRAIN
from bag_world import Basket
from demos import pixels, store
from scene import frozen


def place(t, f, a, offset):
    with np.load(f.with_suffix(".npz")) as z:
        init, act, hand = z["init"], z["actions"], z["hand"]
        g = int(f.name)
        new = retarget(hand, act, z["states"], g, offset, a.first_z)
    obs = t.reset(init)
    states = [t.snapshot()]
    actions, checks, poses, imgs = [], [], [], []

    def step(u):
        nonlocal obs
        if a.render:
            imgs.append(pixels(obs))
        h = np.r_[
            obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]
        ]
        poses.append(h)
        actions.append(u)
        obs, b = t.step(u)
        states.append(t.snapshot())
        checks.append(b)

    for v, target, previous in zip(act, new, hand, strict=True):
        u = v.copy()
        if not np.array_equal(target, previous):
            current = np.r_[obs["robot0_eef_pos"], obs["robot0_eef_quat"]]
            correction = command(target[:3], pose(target), current)
            u[:6] = (u[:6] + correction * np.r_[[a.gain] * 3, [a.rotate] * 3]).clip(
                -1, 1
            )
        step(u)
        if t.done([g]):
            break
    for _ in range(15):
        if t.done([g]):
            break
        step(np.array([0.0] * 6 + [-1.0]))
    loc = states[-1][10:66].reshape(-1, 7)
    row = {
        "initial": frozen(init),
        "start": frozen(states[0]),
        "targets": [g],
        "success": t.done([g]),
        "first": t.first.tolist(),
        "last": t.latest.tolist(),
        "end": t.end.tolist(),
        "begin": 0,
        "steps": t.n,
        "lift": t.lifted.tolist(),
        "contact": t.contact.tolist(),
        "land": (loc[g, :3] - loc[-1, :3]).round(5).tolist(),
    }
    data = {"init": init, "states": states, "actions": actions, "checks": checks}
    if t.done([g]) and a.render:
        data.update(hand=poses, rgb=imgs)
    return row, data


def choices(a):
    if a.edges == "cycle":
        # Three available continuations per first item. Cycle through them
        # regardless of the observed single or paired success outcomes.
        edges = TRAIN
    else:
        edges = a.edges.split(",") if a.edges else TRAIN
    for i in range(a.start, a.start + a.count):
        good = {}
        for k in ITEMS:
            f = a.root / "one" / str(i) / k
            assert f.with_suffix(".json").exists(), f
            if read(f)["success"]:
                good[k] = f
        for k in ITEMS:
            if k not in good:
                continue
            allowed = [x[1] for x in edges if x.startswith(k)]
            if a.edges == "cycle":
                allowed = [allowed[(i + int(k)) % len(allowed)]]
            if allowed:
                yield i, k, good[k], [(v, good[v]) for v in allowed if v in good]


def run(a):
    t = Basket(render=a.render)
    p = np.asarray(a.offset) / 1000
    meta = {
        "source_offset": p.tolist(),
        "first_z": a.first_z,
        "second_z": a.second_z,
        "gain": a.gain,
        "rotate": a.rotate,
        "k": a.k,
        "r": a.r,
        "clearance": a.raise_by,
        "render": a.render,
    }

    def done(path):
        if not path.with_suffix(".json").exists():
            return False
        desc = read(path)
        assert all(desc[k] == v for k, v in meta.items())
        return True

    try:
        for j, k, source, rights in choices(a):
            if ((j - a.start) * len(ITEMS) + ITEMS.index(k)) % a.workers != a.rank:
                continue
            left = a.dest / "one" / str(j) / k
            if not done(left):
                row, d = place(t, source, a, p)
                row.update(j=j, **meta)
                store(left, row, d)
                print(j, k, int(row["success"]), row["steps"], row["land"], flush=True)
            if not read(left)["success"]:
                continue
            for v, right in rights:
                code = k + v
                assert code not in ("02", "20", "16", "61")
                out = a.dest / "two" / str(j) / code
                if done(out):
                    continue
                tr = Follow(t, left, right, [int(k), int(v)], -p, a.second_z)
                s, y = tr.play(a)
                s.update(j=j, **meta)
                store(out, s, y)
                print(
                    j,
                    code,
                    int(s["success"]),
                    s["steps"],
                    np.flatnonzero(s["lift"]).tolist(),
                    s["grasp_error_mm"],
                    flush=True,
                )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--start", type=int, default=21500)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--edges", default="")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--render", action="store_true")
    p.add_argument("--k", type=float, default=50.0)
    p.add_argument("--r", type=float, default=5.0)
    p.add_argument("--raise-by", type=float, default=0.072)
    p.add_argument("--gain", type=float, default=35.0)
    p.add_argument("--rotate", type=float, default=2.0)
    p.add_argument("--offset", nargs=2, type=float, default=[-27, 27])
    p.add_argument("--first-z", type=float, default=0.005)
    p.add_argument("--second-z", type=float, default=0.028)
    run(p.parse_args())
