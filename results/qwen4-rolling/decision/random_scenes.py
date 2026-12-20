"""Randomized, instruction-free LIBERO images. Train and dev seeds are separate.

The arm is posed from the training partition with small joint perturbations.
After settling canonical objects, independently sample x,y and reject contacts.
This produces labeled pictures, not robot demonstrations.
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from commands import object_id
from world import make_env
from contact import free_joints
from tail_goals import restore, touches
from coverage_colors import linear


def train_arms(c):
    data = json.loads((c / "names_in/items.json").read_text())
    states = []
    for i, r in enumerate(data):
        if not r["train"]:
            continue
        with np.load(c / f"place_in/{i:03d}.npz", allow_pickle=False) as u:
            states.extend([u["start"][1:10], u["image"][1:10]])
            for k in range(3):
                states.extend(u[f"audit{k}"][::6, 1:10])
    return np.array(states)


def sample_xy(rng, xy):
    if rng.random() < 0.5:
        for _ in range(15):
            places = xy[rng.permutation(6)] + rng.uniform(-0.024, 0.024, (6, 2))
            d = np.linalg.norm(places[:, None] - places[None, :], axis=-1)
            if (d + np.eye(6)).min() > 0.088:
                return places
    out = []
    for _ in range(200):
        z = rng.uniform([-0.224, -0.269], [0.183, 0.085])
        if all(np.linalg.norm(z - p) > 0.100 for p in out):
            out.append(z)
            if len(out) == 6:
                return np.array(out)
    raise RuntimeError("Unable to sample a layout")


def render(env):
    return np.hstack(
        [
            env.sim.render(width=200, height=200, camera_name=name)[::-1]
            for name in ("agentview", "robot0_eye_in_hand")
        ]
    ).copy()


def generate(a):
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    linear()
    env = make_env(f"libero_object/t{a.task:02d}", 10, True)
    try:
        arms = train_arms(a.root)
        q = free_joints(env)
        parts = {
            n.removesuffix("_joint0"): ix for n, ix in q.items() if "basket" not in n
        }
        assert len(parts) == 6
        ids = [object_id(s) for s in parts]
        # Settle all objects on the table. Re-use their height and orientation.
        for _ in range(14):
            env.step(np.array([0.0, 0, 0, 0, 0, 0, -1.0]))
        home = env.get_sim_state().copy()
        home[52 + 7 :] = 0
        assert len(home) == 110
        canonical = np.stack([home[s][:2] for s in parts.values()])
        assert np.isfinite(canonical).all()
        cam = get_camera_transform_matrix(env.sim, "agentview", 200, 200)
        a.out.mkdir(exist_ok=True, parents=True)
        for part, n, seed in (
            ("train", a.train, 8743),
            ("dev", a.dev, 932316),
            ("test", a.test, 550711),
        ):
            if not n:
                continue
            dest = a.out / f"{part}{a.task:02d}.npz"
            if dest.exists():
                with np.load(dest) as z:
                    assert len(z["sim"]) == n
                continue
            t = time.monotonic()
            rng = np.random.default_rng(seed + 100 * a.task)
            rgb = np.empty((n, 200, 400, 3), dtype=np.uint8)
            pos = np.full((n, 10, 3), np.nan)
            px = np.full((n, 10, 2), np.nan)
            sim = np.empty((n, len(home)))
            rej = 0
            for i in range(n):
                for trial in range(200):
                    z = home.copy()
                    if rng.random() < 0.91:
                        z[1:10] = arms[rng.integers(0, len(arms))]
                        z[1:8] += rng.normal(0, 0.052, 7)
                    places = sample_xy(rng, canonical)
                    for xy, s in zip(places, parts.values(), strict=True):
                        z[s][:2] = xy
                    restore(env, z)
                    if any(touches(env, k) - {"floor"} for k in parts):
                        rej += 1
                        continue
                    if any(
                        "gripper" in k or "finger" in k
                        for k in touches(env, "basket_1")
                    ):
                        rej += 1
                        continue
                    break
                else:
                    raise RuntimeError((a.task, i, {k: touches(env, k) for k in parts}))
                points = np.stack([z[s] for s in parts.values()])
                projected = np.c_[points, np.ones(6)] @ cam.T
                pixels = projected[:, :2] / projected[:, 2:3]
                assert (pixels > 0).all() and (pixels < 200).all()
                rgb[i] = render(env)
                pos[i, ids] = points
                px[i, ids] = pixels
                sim[i] = z
            print(
                part,
                a.task,
                n,
                "rejected",
                rej,
                "seconds",
                round(time.monotonic() - t, 2),
                "height",
                np.round(pos[0, ids, 2], 3),
                flush=True,
            )
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(f, rgb=rgb, xyz=pos, px=px, sim=sim)
            dest.with_suffix(".part").rename(dest)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("task", type=int)
    p.add_argument("--train", type=int, default=768)
    p.add_argument("--dev", type=int, default=64)
    p.add_argument("--test", type=int, default=64)
    a = p.parse_args()
    generate(a)
