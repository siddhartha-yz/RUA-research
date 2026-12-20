"""Replay a fixed demonstration under translations of the next requested object.

The simulator identifies robot geometry but the saved binary switches have no
object identity. No Qwen calls or action-policy timing claims.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from grip_grid import physical
from tail_goals import touches
from world import initialize, make_env

SHIFTS = (
    [(0, 0)]
    + [(d, 0) for d in (-30, -15, 15, 30)]
    + [(0, d) for d in (-30, -15, 15, 30)]
)


def instruments(env):
    model = env.sim.model
    names = [model.body_id2name(int(b)) or "" for b in model.geom_bodyid]
    robot = np.array([s.startswith(("robot", "gripper", "mount")) for s in names])
    fingers = np.zeros(len(names), np.uint8)
    for bit, name in enumerate(("left_finger", "right_finger")):
        for geo in env.robots[0].gripper.important_geoms[name]:
            gi = model.geom_name2id(geo)
            assert robot[gi]
            fingers[gi] = 1 << bit
    table = fingers[:, None] * (~robot[None, :])
    bits = (table | table.T).tolist()
    assert set(np.unique(fingers)) == {0, 1, 2}
    return bits


def digest(motion):
    x = np.ascontiguousarray(motion, dtype="<f8")
    return hashlib.sha256(x.tobytes()).hexdigest()


def run(env, pair, row, bits, displacement):
    commands = pair["a1"]
    switches = np.flatnonzero(np.diff((commands[:, 6] > 0).astype(int))) + 1
    assert len(switches) == 3
    opening, close, end = switches
    assert opening + 6 < close < end - 11 and commands[close, 6] > 0
    env.seed(2026)
    env.reset()
    target = row["target"]
    joint = free_joints(env)[target + "_joint0"]
    initial = pair["sim"][-1].copy()
    initial[joint][:2] += np.asarray(displacement) / 1000
    initialize(env, initial, pair["pre"][-10:])
    np.testing.assert_allclose(env.get_sim_state(), initial, rtol=0, atol=1e-9)
    result = {
        "xy": list(displacement),
        "excluded": bool(touches(env, target) - {"floor"}),
    }
    if result["excluded"]:
        return result
    assert float(env.sim.model.opt.timestep) == 0.002
    step = env.sim.step
    motion = [env.get_sim_state()]
    k = 0
    measured = []
    start = int(close * 50 - 260)
    stop = int(close * 50 + 510)

    def sample(*args, **kwargs):
        nonlocal k
        ret = step(*args, **kwargs)
        k += 1
        if start <= k <= stop:
            mask = 0
            for c in env.sim.data.contact:
                if c.efc_address >= 0:
                    mask |= bits[c.geom1][c.geom2]
            measured.append(mask)
        if k % 10 == 0:
            motion.append(env.get_sim_state())
        return ret

    env.sim.step = sample
    try:
        for u in commands:
            env.step(u.astype(float).copy())
    finally:
        env.sim.step = step
    assert k == len(commands) * 50 and len(measured) == 771
    path = np.array(motion)
    first = physical(env, row["object"], path[::5])
    second = physical(env, row["target"], path[::5])
    result.update(
        first_out=first["outcome"] == "out",
        second_in=second["outcome"] == "in",
        contact=measured,
    )
    if displacement == (0, 0):
        result["check"] = digest(path)
    return result


def main(a):
    rows = json.loads((a.base / "pairs.json").read_text())
    rows.sort(key=lambda r: (r["task"], r["i"]))
    assert len(rows) == len({r["i"] for r in rows}) == 32
    env = task = None
    a.dest.mkdir(parents=True, exist_ok=True)
    try:
        for j, row in enumerate(rows):
            i = row["i"]
            if j % a.workers != a.rank or (a.only is not None and i != a.only):
                continue
            out = a.dest / f"{i:03d}.json"
            if out.exists():
                continue
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
                bits = instruments(env)
            with np.load(a.base / "pairs" / f"{i:03d}.npz", allow_pickle=False) as pair:
                runs = []
                for d in SHIFTS:
                    runs.append(run(env, pair, row, bits, d))
                    print("sample", i, *d, flush=True)
            assert not runs[0]["excluded"]
            data = {"i": i, "split": row["division"], "runs": runs}
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, allow_nan=False))
            tmp.replace(out)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--only", type=int)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.rank < args.workers
    main(args)
