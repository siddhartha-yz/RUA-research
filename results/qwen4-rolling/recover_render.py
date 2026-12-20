"""Native matched rollouts of the illustrative training and test cases."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from contact import free_joints
from coverage_colors import linear
from recover_teacher import Ref, shift
from revision_report import read
from revision_world import handoff, score
from tail_goals import restore
from world import initialize, make_env


def path(env, initial, past, actions, ref=None, inject=0, delta=None):
    env.seed(2026)
    env.reset()
    initialize(env, initial, past)
    states = {0: env.get_sim_state().copy()}
    physical = [states[0]]
    original = env.sim.step
    n = 0

    def sample(*args, **kwargs):
        nonlocal n
        ret = original(*args, **kwargs)
        n += 1
        if n % 50 == 0:
            physical.append(env.get_sim_state().copy())
        if n % 10 == 0:
            states[2 * n] = env.get_sim_state().copy()
        return ret

    env.sim.step = sample
    try:
        for j, u in enumerate(actions):
            if inject and j == inject:
                shift(env, ref, delta)
                states[100 * j] = env.get_sim_state().copy()
            env.step(u.astype(float).copy())
    finally:
        env.sim.step = original
    assert n == 3000 and len(physical) == 61
    return states, np.array(physical)


def recorded(folder):
    with np.load(folder.with_suffix(".npz"), allow_pickle=False) as z:
        return z["actions"], z["states"]


def setup(a, env, row):
    i = row["i"]
    meta = {
        "kind": a.kind,
        "source": a.source,
        "trial": a.trial,
        "target": row["target"],
    }
    if a.kind == "teacher":
        assert row["division"] == "train"
        rf = Ref(env, a.base, row)
        stem = a.data / f"midway/{i:03d}/{a.trial:03d}"
        m = read(stem.with_suffix(".json"))
        cmds, states = recorded(stem)
        assert m["status"] == "success" and not m["demo"]["pass"] and m["inject"] == 2
        old = np.concatenate([rf.first[: m["take"]], rf.act[m["take"] : 60]]).astype(
            float
        )
        if len(old) < 60:
            old = np.concatenate([old, np.repeat(old[-1:], 60 - len(old), axis=0)])
        meta.update(inject=m["inject"], take=m["take"], event=m["event"], delta=m["xy"])
        trials = [(old, None, m["demo"]), (cmds, states, m["tries"][-1])]
        return meta, rf.init, rf.past, trials, rf
    assert row["division"] != "train"
    _, _, _, past = handoff(a.base, i, 6)
    suffix = Path(f"{i:03d}/{a.trial:02d}/fresh")
    pa = a.check / suffix
    pb = a.model / suffix
    m = read(pa.with_suffix(".json"))
    r = read(pb.with_suffix(".json"))
    assert r["event"] == m["event"] and r["extra"] == m["extra"]
    meta.update(inject=0, take=m["extra"], event=m["event"])
    trials = [(*recorded(p), v["score"]) for p, v in ((pa, m), (pb, r))]
    return meta, trials[0][1][0], past, trials, None


def main(a):
    linear()
    all_rows = read(a.base / "input/pairs.json")
    rows = sorted(
        [r for r in all_rows if (r["division"] == "train") == (a.kind == "teacher")],
        key=lambda r: r["i"],
    )
    row = rows[a.source]
    env = make_env(row["task"], 10, False)
    try:
        meta, initial, past, trials, ref = setup(a, env, row)
        tracks = []
        ti = meta["take"]
        np.testing.assert_array_equal(trials[0][0][:ti], trials[1][0][:ti])
        results = []
        for cmd, target, want in trials:
            v, actual = path(
                env, initial, past, cmd, ref, meta["inject"], meta.get("delta")
            )
            if target is not None:
                np.testing.assert_array_equal(actual, target)
            s = score(env, actual, row)
            assert all(s[k] == want[k] for k in s)
            tracks.append(v)
            col = free_joints(env)[row["target"] + "_joint0"]
            z = (actual[ti:, col][:, 2] - actual[ti, col][2]) * 1000.0
            results.append(dict(**s, peak=round(float(z.max()), 2)))
        for ms in range(0, 100 * ti + 1, 20):
            np.testing.assert_array_equal(tracks[0][ms], tracks[1][ms])
        meta["results"] = results
        meta["times"] = list(range(0, 2000, 20)) + list(range(2000, 6001, 40))
        a.dest.mkdir(exist_ok=True, parents=True)
        side = 920
        m = env.sim.model._model
        m.vis.global_.offwidth = m.vis.global_.offheight = side
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        option.geomgroup[1] = 1
        with mujoco.Renderer(m, height=side, width=side) as scene:
            for j, tr in enumerate(tracks):
                folder = a.dest / str(j)
                folder.mkdir(exist_ok=True)
                for k, ms in enumerate(meta["times"]):
                    restore(env, tr[ms])
                    scene.update_scene(
                        env.sim.data._data, camera="agentview", scene_option=option
                    )
                    Image.fromarray(scene.render()).save(
                        folder / f"{k:04d}.jpg", quality=95, subsampling=0
                    )
        (a.dest / "meta.json").write_text(json.dumps(meta, allow_nan=False))
        print(results, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["teacher", "student"])
    for field in ["base", "data", "dest"]:
        p.add_argument(field, type=Path)
    p.add_argument("--source", type=int, required=True)
    p.add_argument("--trial", type=int, required=True)
    p.add_argument("--check", type=Path)
    p.add_argument("--model", type=Path)
    main(p.parse_args())
