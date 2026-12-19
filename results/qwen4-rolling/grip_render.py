"""Reproduce the same held object at the two demonstrated opening sites in LIBERO."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from contact import free_joints
from tail_goals import finger_contact, touches
from world import initialize, make_env, state, views


def branch(env, row, z, side, dest):
    obj = row["object"]
    basket = row["suite"] == "libero_object"
    env.seed(2026)
    env.reset()
    j = row["ticks"][side]
    q = free_joints(env)[obj + "_joint0"]
    states = z["s" + str(side)]
    commands = z["a" + str(side)]
    start = z["sim"]
    assert len(start) == 11 and len(commands) >= j + 10
    previous = []
    for k in range(j - 10, 0):
        previous.append(views(env.set_init_state(start[k + 10].copy()))[::-1].copy())
    obs = initialize(env, start[-1], z["pre"][-10:])
    tmax = j + 10
    errors, opened, location, poses = [], [], [], []
    control = None
    for k in range(tmax + 1):
        pos = state(obs)
        poses.append(pos)
        errors.append(float(np.linalg.norm(pos[:3] - states[k, :3])) * 1000)
        if j - 10 <= k <= j:
            previous.append(views(obs)[::-1].copy())
        if k == j:
            control = env.get_sim_state().copy()
            at_open = touches(env, obj)
            hold = bool(finger_contact(at_open))
            floor_at_start = "floor" in at_open
            gripper = env.robots[0].gripper.current_action.copy()
        if k >= j:
            near = touches(env, obj)
            held = bool(finger_contact(near))
            inside = (
                bool(env.env._eval_predicate(["in", obj, "basket_1_contain_region"]))
                if basket
                else None
            )
            location.append(
                {
                    "hand": held,
                    "inside": inside,
                    "floor": "floor" in near,
                    "basket": "basket_1_main" in near,
                }
            )
            opened.append(env.get_sim_state()[q])
        if k < tmax:
            obs, *_ = env.step(commands[k].astype(float).copy())
    assert len(previous) == 11
    assert np.isfinite(errors).all() and np.isfinite(control).all()
    checked = location[-3:]
    dropped = all(not p["hand"] for p in checked)
    good = (
        all(
            (p["inside"] and p["basket"])
            if side == 0
            else (not p["inside"] and p["floor"])
            for p in checked
        )
        if basket
        else None
    )
    summary = {
        "i": row["i"],
        "side": side,
        "tick": j,
        "hold": hold,
        "floor_at_start": floor_at_start,
        "gone": dropped,
        "expected_site": good,
        "peak_position_error_mm": max(errors),
        "opening_position_error_mm": errors[j],
        "location": location,
        "last_mm": round(1000 * float(np.linalg.norm(opened[-1] - opened[-3])), 3),
    }
    stem = f"{row['i']:03d}_{side}"
    np.savez_compressed(
        dest / (stem + ".npz"),
        rgb=previous,
        poses=poses,
        open_state=control,
        gripper=gripper,
        xyz=opened,
    )
    Image.fromarray(previous[-1]).save(dest / (stem + ".png"), compress_level=1)
    return summary


def main(inp, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = json.loads((inp / "pairs.json").read_text())
    samples = {}
    log = out / "audit.jsonl"
    if log.is_file():
        for l in log.read_text().splitlines():
            v = json.loads(l)
            samples[v["i"], v["side"]] = v
    env = None
    current = None
    try:
        with log.open("a") as f:
            for row in sorted(
                rows,
                key=lambda r: (
                    r["suite"] != "libero_object",
                    r["original"] != 16,
                    r["task"],
                ),
            ):
                for side in [0, 1]:
                    if (row["i"], side) in samples:
                        continue
                    if row["task"] != current:
                        if env is not None:
                            env.close()
                            env = None
                        current = row["task"]
                        env = make_env(current, 10, True)
                    with np.load(
                        inp / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False
                    ) as z:
                        v = branch(env, row, z, side, out)
                    f.write(json.dumps(v, allow_nan=False) + "\n")
                    f.flush()
                    samples[row["i"], side] = v
                    print(
                        len(samples),
                        row["i"],
                        side,
                        v["hold"],
                        v["gone"],
                        v["expected_site"],
                        v["peak_position_error_mm"],
                        flush=True,
                    )
    finally:
        if env is not None:
            env.close()
    assert len(samples) == 92


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inp", type=Path)
    p.add_argument("out", type=Path)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(**vars(p.parse_args()))
