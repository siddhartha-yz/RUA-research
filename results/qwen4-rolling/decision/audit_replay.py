"""Verify closed trajectories by replaying commands in a fresh, camera-free simulator.

Compare every physics state, recompute terminal conditions, and measure when
both objects remain in place through the end of the recording.
"""

import argparse
from pathlib import Path
import json
import numpy as np
from world import initialize, make_env, state
from tail_goals import touches, restore, finger_contact
from contact import free_joints
from commands import NAMES


def terminal(env, path, name, want):
    xyz = free_joints(env)[name + "_joint0"]
    end = path[-1, xyz].copy()
    ok = []
    near = []
    for k, z in enumerate(path[::-1]):
        p = z[xyz]
        if np.linalg.norm(p - end) > 0.010:
            break
        restore(env, z)
        c = touches(env, name)
        if finger_contact(c):
            break
        inside = bool(env.env._eval_predicate(["in", name, "basket_1_contain_region"]))
        if want:
            valid = inside and "basket_1_main" in c
        else:
            valid = (not inside) and "floor" in c
        near.append(int(valid))
        if len(near) >= 5:
            if sum(near[-5:]) < 4:
                break
            ok.append(len(path) - 1 - k + 4)
    return ok[-1] if ok else None


def check(env, r, f, a):
    obj = r["object"]
    result = json.loads(f.read_text())
    i = r["i"]
    target = NAMES[result["goal"]] + "_1"
    keep = result["label"] == "keep"
    q = free_joints(env)
    with np.load(a.root / f"input/pairs/{i:03d}.npz") as start:
        original = start["sim"][-1]
        pre = start["pre"][-10:]
    with np.load(a.root / f"origins/{i:03d}.npz") as origin:
        home = origin["state"][0]
    with np.load(f.with_suffix(".npz")) as z:
        path = z["path"]
        actions = z["cmd"]
        hand = z["poses"]
        times = z["times"]
        assert len(path) == len(actions) + 1 == len(hand)
    assert np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1.0
    assert len(actions) == (60 if keep else 140)
    if result["label"] in ("go", "keep"):
        assert np.array_equal(path[0], original)
        assert target == r["target"]
    env.seed(2026)
    env.reset()
    obs = initialize(env, path[0], pre)
    xs = [env.get_sim_state()]
    hs = [state(obs)]
    for act in actions:
        obs, *_ = env.step(act.copy())
        xs.append(env.get_sim_state())
        hs.append(state(obs))
    arr = np.stack(xs)
    ee = np.stack(hs)
    diff = float(np.abs(arr - path).max())
    arm = float(np.abs(ee - hand).max())
    assert diff < 1e-7 and arm < 1e-7, (f.stem, diff, arm)
    s = q[obj + "_joint0"]
    gap = float(np.linalg.norm((arr[-1, s] - home[s])[:2]) * 1000.0)
    first = terminal(env, arr, obj, keep)
    second = None if keep else terminal(env, arr, target, True)
    ok = bool(first is not None and (keep or (gap <= 50.0 and second is not None)))
    assert ok == result["success"] and abs(result["gap_mm"] - gap) < 1e-4
    stable = max(first, second or 0) if ok else None
    clock = float(times[stable - 1, 2]) if ok else None
    return dict(
        sim_error=diff,
        arm_error=arm,
        success=ok,
        attained_tick=stable,
        last_required_step_s=clock,
        stable_s=(max(clock, stable / 10) if ok and result["clock"] else None),
    )


def run(a):
    rows = {u["i"]: u for u in json.loads((a.root / "input/pairs.json").read_text())}
    current = env = None
    a.out.mkdir(exist_ok=True)
    paths = sorted(
        a.folder.glob("*.json"), key=lambda p: (rows[int(p.stem[:3])]["task"], p.name)
    )
    try:
        for j in np.array_split(np.arange(len(paths)), a.count)[a.worker]:
            f = paths[j]
            dest = a.out / f.name
            if dest.is_file():
                continue
            row = rows[int(f.stem[:3])]
            if row["task"] != current:
                if env is not None:
                    env.close()
                current = row["task"]
                env = make_env(current, 10, False)
            d = check(env, row, f, a)
            dest.write_text(json.dumps(d))
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    run(p.parse_args())
