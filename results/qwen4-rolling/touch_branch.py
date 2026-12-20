"""Paired early contact interventions on fresh diagonal displacements. Simulator only."""

import argparse
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from contact import free_joints
from grip_grid import physical
from tail_goals import touches
from touch_replay import digest, instruments
from world import initialize, make_env


def placements():
    for mm in [15, 30]:
        for sx, sy in itertools.product([-1, 1], repeat=2):
            yield mm, sx, sy


def modify(u, style, vec):
    a = u.copy()
    if style == "drop":
        a[:3] = 0
    elif style == "normal":
        length = np.linalg.norm(vec)
        if length > 1e-8:
            n = vec / length
            a[:3] -= max(float(a[:3] @ n), 0) * n
            a[:3] = np.clip(a[:3], -1, 1)
    else:
        assert style == "keep"
    assert np.array_equal(a[3:], u[3:]) and np.isfinite(a).all()
    return a


def simulate(env, row, pair, bits, placement, style, servo=None, *, confirm_steps=10):
    assert confirm_steps in (1, 10)
    commands = pair["a1"]
    ts = np.flatnonzero(np.diff((commands[:, 6] > 0).astype(int))) + 1
    assert len(ts) == 3
    close = int(ts[1])
    env.seed(2026)
    env.reset()
    q = free_joints(env)[row["target"] + "_joint0"]
    initial = pair["sim"][-1].copy()
    d, sx, sy = placement
    initial[q][:2] += np.array([sx, sy]) * (d / (1000 * np.sqrt(2)))
    initialize(env, initial, pair["pre"][-10:])
    np.testing.assert_allclose(env.get_sim_state(), initial, atol=1e-9, rtol=0)
    if touches(env, row["target"]) - {"floor"}:
        return None
    assert float(env.sim.model.opt.timestep) == 0.002
    osc = env.robots[0].controller
    assert osc.use_delta and np.max(abs(commands[:, :3])) <= 1.000001
    np.testing.assert_allclose(osc.output_max[:3], [0.05] * 3)
    np.testing.assert_allclose(osc.output_min[:3], [-0.05] * 3)
    np.testing.assert_allclose(osc.input_max[:3], [1.0] * 3)
    np.testing.assert_allclose(osc.input_min[:3], [-1.0] * 3)
    m = env.sim.model._model
    data = env.sim.data._data
    robot = [
        (env.sim.model.body_id2name(int(b)) or "").startswith(
            ("robot", "gripper", "mount")
        )
        for b in m.geom_bodyid
    ]
    start = close * 50 - 250
    stop = close * 50 + 250
    count = 0
    step = env.sim.step
    path = [env.get_sim_state()]
    series = []
    force = np.empty(6)
    readings = np.zeros(len(commands) * 50 + 1)
    issue = None
    direction = None
    alarm = None
    fingerprint = None
    delta = None

    def sample(*args, **kwargs):
        nonlocal count, alarm, issue, direction
        ret = step(*args, **kwargs)
        count += 1
        if start <= count <= stop:
            normals = []
            for idx, c in enumerate(data.contact):
                i, j = c.geom1, c.geom2
                if c.efc_address < 0 or not bits[i][j]:
                    continue
                assert robot[i] != robot[j]
                n = c.frame[:3].copy() * (1 if robot[i] else -1)
                normals.append(n)
                mujoco.mj_contactForce(m, data, idx, force)
                assert force[0] >= -1e-7 and np.isfinite(force[0])
                readings[count] += max(0.0, float(force[0]))
            if alarm is None:
                if normals:
                    series.append(np.mean(normals, axis=0))
                else:
                    series.clear()
                if len(series) == confirm_steps:
                    alarm = (count - 50 * close) * 2
                    if alarm <= 0:
                        direction = np.mean(series, axis=0)
                        issue = (count + 49) // 50
                        if servo is not None:
                            servo.arm(env, osc, count, issue, direction)
        if count % 50 == 0:
            path.append(env.get_sim_state())
        return ret

    env.sim.step = sample
    try:
        for t, u in enumerate(commands):
            a = u.astype(float).copy()
            if t == issue:
                assert t <= close and count == t * 50
                fingerprint = digest(path)
                b = modify(a, style, direction)
                delta = float(np.linalg.norm(a[:3] - b[:3]))
                a = b
            env.step(a)
    finally:
        env.sim.step = step
    assert count == len(commands) * 50 and len(path) == 1 + len(commands)
    assert (issue is None) == (fingerprint is None) == (delta is None)
    if servo is not None:
        servo.finish(readings, commands, issue, style, direction)
    tr = np.array(path)
    first = physical(env, row["object"], tr)
    second = physical(env, row["target"], tr)
    result = {"first": first["outcome"] == "out", "second": second["outcome"] == "in"}
    if issue is not None:
        interval = readings[issue * 50 + 1 : issue * 50 + 51]
        assert len(interval) == 50
        result.update(
            integral=round(float(np.sum(interval)) * 0.002, 9), delta=round(delta, 9)
        )
    evidence = (
        alarm,
        issue,
        fingerprint,
        None if direction is None else direction.tobytes(),
    )
    return evidence, result, digest(path)


def record(env, row, pair, bits, placement):
    init = simulate(env, row, pair, bits, placement, "keep")
    out = {"mm": placement[0], "excluded": init is None}
    if init is None:
        return out
    evidence, result, tr = init
    a, issue, _, _ = evidence
    out.update(alarm=a, keep=result)
    if issue is not None:
        for style in ("drop", "normal"):
            same, answer, post = simulate(env, row, pair, bits, placement, style)
            assert evidence == same
            if answer["delta"] == 0:
                assert tr == post
            out[style] = answer
    return out


def main(a):
    rows = json.loads((a.base / "pairs.json").read_text())
    idx = [(j, r) for j, r in enumerate(r for r in rows if r["division"] != "train")]
    assert len(idx) == 13
    a.dest.mkdir(exist_ok=True, parents=True)
    env = task = None
    try:
        for j, row in sorted(idx, key=lambda it: (it[1]["task"], it[0])):
            path = a.dest / f"{j:02d}.json"
            if j % a.workers != a.rank or path.exists():
                continue
            if task != row["task"]:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
                bits = instruments(env)
            with np.load(
                a.base / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False
            ) as pair:
                trials = []
                for k, d in enumerate(placements()):
                    info = record(env, row, pair, bits, d)
                    trials.append({"source": j, "trial": k, **info})
                    print(j, k, flush=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(trials, allow_nan=False))
            tmp.replace(path)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    assert 0 <= args.rank < args.workers
    main(args)
