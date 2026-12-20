"""Synthesize demonstrations only on the training resets, with geometry used off policy.

Physically execute the old prefix, shift one product, and react with a delayed reach
adjustment. No state reset at the change. Subsequent imitation uses only steps
where the changed image has already arrived. No planner or pose target at deployment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_eval import outcome
from bag_link import command, pose
from demos import pixels, store
from scene import frozen
from scipy.spatial.transform import Slerp
from slip_world import Slip, xy


def hand(o):
    return np.r_[o["robot0_eef_pos"], o["robot0_eef_quat"], o["robot0_gripper_qpos"]]


def trial(t, file, side, when, wait, mm, scheme, render):
    with np.load(file.with_suffix(".npz")) as z:
        init, u, h, ref = (z[k] for k in ("init", "actions", "hand", "states"))
    y = int(file.stem)
    grip = np.flatnonzero(u[:, 6] > 0)
    first = int(grip[0])
    stop = int(np.flatnonzero((u[:, 6] <= 0) & (np.arange(len(u)) > first))[0])
    begin = first - when
    cut = begin + wait
    assert 0 < begin < cut <= first
    t.choose(y, begin, side, mm)
    obs = t.reset(init)
    actions, states, bits, images, hands = [], [t.snapshot()], [], [], []

    def take(a):
        nonlocal obs
        a = np.array(a, dtype="d")
        hands.append(hand(obs))
        if render:
            images.append(pixels(obs))
        actions.append(a.copy())
        obs, b = t.step(a)
        states.append(t.snapshot())
        bits.append(b)

    for i in range(cut):
        take(u[i])
    np.testing.assert_array_equal(np.asarray(states[: begin + 1]), ref[: begin + 1])
    offset = xy(side, mm)
    # The task changes the grasp pose, not the eventual basket location.
    # Each profile uses only the source demonstration and state feedback.
    gap, speed, loft = [(7, 8, 0.009), (10, 11, 0.020), (6, 7, 0.022)][scheme]
    src = min(first - gap, cut)
    xyz = h[src, :3].copy()
    xyz[:2] += offset
    origin = hand(obs)
    tau = np.linspace(0, 1, speed + 1)[1:]
    eased = tau * tau * (3 - 2 * tau)
    path = origin[None, :3] + (xyz - origin[:3])[None, :] * eased[:, None]
    path[:, 2] += loft * np.sin(np.pi * tau)
    rot = Slerp([0, 1], pose(np.stack([origin, h[src]])))(eased)
    for x, q in zip(path, rot, strict=True):
        du = command(x, q, hand(obs)) * np.r_[[50.0] * 3, [5.0] * 3]
        take(np.r_[np.clip(du, -1, 1), -1.0])
    for i in range(src, len(u)):
        p = h[i, :3].copy()
        fraction = np.clip((i - first - 9) / max(1, stop - first - 18), 0, 1)
        p[:2] += offset * (1 - fraction * fraction * (3 - 2 * fraction))
        corr = command(p, pose(h[i]), hand(obs)) * np.r_[[35.0] * 3, [2.0] * 3]
        a = u[i].astype("d")
        a[:6] = (a[:6] + corr).clip(-1, 1)
        take(a)
        if t.done([y]):
            break
    for _ in range(12):
        if t.done([y]):
            break
        take(np.r_[np.zeros(6), -1.0])
    row = outcome(t, [y])
    row.update(
        event=t.entry,
        initial=frozen(init),
        start=frozen(states[0]),
        begin=0,
        cut=cut,
        when=when,
        wait=wait,
        original=first,
        source=src,
        adjust=speed,
        scheme=scheme,
        side=side,
        mm=mm,
        render=render,
        layout=int(file.parent.name),
    )
    z = {
        "init": init,
        "states": states,
        "checks": bits,
        "hand": hands,
        "actions": actions,
    }
    if render:
        z["rgb"] = images
    return row, z


def run(a):
    assert 21500 <= a.start < a.start + a.count <= 21644
    t = Slip(a.render)
    try:
        for j in range(a.start, a.start + a.count):
            if (j - a.start) % a.workers != a.rank:
                continue
            f = a.source / "one" / str(j) / str(a.item)
            if not f.with_suffix(".json").exists():
                continue
            old = json.loads(f.with_suffix(".json").read_bytes())
            if not old["success"]:
                continue
            with np.load(f.with_suffix(".npz")) as z:
                closed = z["actions"][:, 6] > 0
                first = np.flatnonzero(closed)[0]
                if np.sum(closed[first : first + 15]) < 15:
                    continue
            for rel in a.lead:
                for k, side in enumerate(a.directions):
                    lag = 1 + ((j + rel + 2 * k) % min(rel - 1, 5))
                    mm = a.mm[(j + 3 * k + rel) % len(a.mm)]
                    dst = a.dest / f"t{rel}-d{side}" / str(j) / str(a.item)
                    if dst.with_suffix(".json").exists():
                        continue
                    for scheme in a.profiles:
                        r, z = trial(t, f, side, rel, lag, mm, scheme, a.render)
                        if r["success"] or r["event"]["overlap"]:
                            break
                    if getattr(a, "compact", False):
                        assert a.render
                        lo = r["cut"]
                        z["rgb"] = z["rgb"][lo : lo + 32]
                        z["rgb_first"] = lo
                        r["rgb_first"] = lo
                    store(dst, r, z)
                    print(
                        j,
                        side,
                        rel,
                        lag,
                        mm,
                        scheme,
                        r["success"],
                        r["event"]["overlap"],
                        flush=True,
                    )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--item", type=int, default=6)
    p.add_argument("--start", type=int, default=21500)
    p.add_argument("--count", type=int, default=144)
    p.add_argument("--lead", nargs="+", type=int, default=[8, 14])
    p.add_argument("--directions", nargs="+", type=int, default=[1, 3, 5, 7])
    p.add_argument("--mm", nargs="+", type=int, default=[25, 36])
    p.add_argument("--profiles", nargs="+", type=int, default=[0, 1])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--render", action="store_true")
    p.add_argument("--compact", action="store_true")
    p.add_argument("--items")
    args = p.parse_args()
    if args.items:
        for item in args.items:
            args.item = int(item)
            run(args)
    else:
        run(args)
