"""Score-only replay with controller and raw contact assertions. No access from the policy."""

import argparse
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from revision_world import handoff, score
from tail_goals import touches
from touch_replay import instruments
from world import initialize, make_env, state


def read(p):
    return json.loads(p.read_text())


def classify(env, target):
    m = env.sim.model
    classes = []
    for i in range(m.ngeom):
        name = m.body_id2name(m.geom_bodyid[i]) or ""
        if name == target + "_main":
            group = 1
        elif name in ("floor", "table"):
            group = 2
        else:
            group = 4
        classes.append(group)
    return classes


def replay(env, row, setup, file, bits, flags):
    _, origin, _, past = setup
    col = free_joints(env)[row["target"] + "_joint0"]
    k = int(file.parent.name)
    meta = read(file.with_suffix(".json"))
    with np.load(file, allow_pickle=False) as data:
        first = data["states"][0].copy()
        part = first[col] - origin[col]
        rest = first.copy()
        rest[col] = origin[col]
        np.testing.assert_array_equal(rest, origin)
        length = 0 if k == 8 else 0.015 if k < 4 else 0.030
        np.testing.assert_allclose(np.linalg.norm(part), length, rtol=0, atol=1e-14)
        assert part[2] == 0
        if k != 8:
            assert (part[0] > 0) == (k % 4 >= 2) and (part[1] > 0) == (k % 2 == 1)
            assert abs(abs(part[0]) - abs(part[1])) < 1e-14
        env.seed(2026)
        env.reset()
        obs = initialize(env, first, past)
        assert not touches(env, row["target"]) - {"floor"}
        path = [env.get_sim_state().copy()]
        proprio = [state(obs)]
        contacts = []
        kinds = []
        original = env.sim.step

        def monitor(*args, **kwargs):
            value = original(*args, **kwargs)
            active = 0
            kind = 0
            for c in env.sim.data.contact:
                u, v = c.geom1, c.geom2
                if c.efc_address < 0 or not bits[u][v]:
                    continue
                active |= bits[u][v]
                name = env.sim.model.body_id2name(env.sim.model.geom_bodyid[u]) or ""
                kind |= flags[
                    v if name.startswith(("robot", "gripper", "mount")) else u
                ]
            contacts.append(active)
            kinds.append(kind)
            return value

        env.sim.step = monitor
        try:
            for a in data["actions"]:
                obs, *_ = env.step(a.astype(float).copy())
                path.append(env.get_sim_state().copy())
                proprio.append(state(obs))
        finally:
            env.sim.step = original
        np.testing.assert_array_equal(path, data["states"])
        np.testing.assert_array_equal(proprio, data["poses"])
        np.testing.assert_array_equal(contacts, data["switches"].ravel())
    assert len(path) == 61 and len(contacts) == 3000
    assert score(env, np.array(path), row) == meta["score"]
    event = meta["event"]
    out = {"verified": True}
    if event is not None:
        end = event // 2
        observed = kinds[end - 10 : end]
        assert len(observed) == 10 and all(observed)
        out.update(
            any_target=any(m & 1 for m in observed),
            all_target=all(m & 1 for m in observed),
            support=any(m & 2 for m in observed),
            other=any(m & 4 for m in observed),
        )
    return out


def main(a):
    rows = {r["i"]: r for r in read(a.base / "input/pairs.json")}
    a.dest.mkdir(exist_ok=True, parents=True)
    cases = sorted((int(s.name), s) for s in a.runs.glob("[0-9][0-9][0-9]"))
    env = task = None
    try:
        for j, (i, stem) in enumerate(cases):
            if j % a.workers != a.rank:
                continue
            row = rows[i]
            setup = handoff(a.base, i, a.lead)
            for file in sorted(stem.glob("[0-9][0-9]/*.npz")):
                if not file.with_suffix(".json").exists():
                    continue
                path = (
                    a.dest
                    / f"{i:03d}"
                    / file.parent.name
                    / file.with_suffix(".json").name
                )
                if path.is_file():
                    continue
                if task != row["task"]:
                    if env is not None:
                        env.close()
                    task = row["task"]
                    env = make_env(task, 10, False)
                    bits = instruments(env)
                flags = classify(env, row["target"])
                item = replay(env, row, setup, file, bits, flags)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(item))
                tmp.replace(path)
            print(i, flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for name in ["base", "runs", "dest"]:
        p.add_argument(name, type=Path)
    p.add_argument("--lead", type=int, default=6)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.rank < a.workers
    main(a)
