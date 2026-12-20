"""Re-simulate the selected model branches. Preserve the actual camera input at the rewrite."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from coverage_colors import linear
from revision_report import read
from revision_world import Scene, score
from tail_goals import restore
from world import initialize, make_env


def camera(base, folder, row, step, out):
    scene = Scene(row, base, 6)
    try:
        with np.load(folder / "fresh.npz", allow_pickle=False) as z:
            initial = z["states"][0]
            obs = initialize(scene.env, initial, scene.past)
            raw, _, state = scene.observation(obs)
            scene.path = [state]
            for i in range(step + 1):
                np.testing.assert_array_equal(state, z["states"][i])
                assert hashlib.sha256(raw).hexdigest() == z["hashes"][i]
                if i == step:
                    Image.frombytes("RGB", (400, 200), raw).save(out / "views.png")
                else:
                    raw, _, state, _ = scene.advance(z["actions"][i])
    finally:
        scene.env.close()


def trace(env, folder, name, past, row):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        actions = f["actions"]
        raw = f["states"]
        poses = f["poses"]
    env.seed(2026)
    env.reset()
    initialize(env, raw[0], past)
    states = {0: env.get_sim_state().copy()}
    n = 0
    original = env.sim.step

    def monitor(*args, **kwargs):
        nonlocal n
        value = original(*args, **kwargs)
        n += 1
        if n % 50 == 0 or (n < 500 and n % 5 == 0) or (n > 500 and n % 20 == 0):
            states[n * 2] = env.get_sim_state().copy()
        return value

    env.sim.step = monitor
    try:
        for u in actions:
            env.step(u.astype(float).copy())
    finally:
        env.sim.step = original
    assert n == 3000
    np.testing.assert_array_equal([states[i * 100] for i in range(61)], raw)
    assert score(env, raw, row) == read(folder / (name + ".json"))["score"]
    return states, poses, actions


def episode(a, case, j):
    label = "late2" if a.timed else "fresh"
    arms = ("keep", label)
    root = sorted((a.runs / "check").glob("[0-9][0-9][0-9]"))[case["source"]]
    k = case["trial"]
    folder = root / f"{k:02d}"
    row = next(r for r in read(a.base / "input/pairs.json") if r["i"] == int(root.name))
    assert row["division"] != "train"
    out = a.dest / str(j)
    out.mkdir(exist_ok=True, parents=True)
    step = case["fresh"]["t"]
    assert step == (case["trigger"] + 99) // 100
    camera(a.base, folder, row, step, out)
    timing = None
    if a.timed:
        timing = read(a.runs / "wall" / f"{case['source']:02d}-{k}.json")
        assert (
            timing["match"] == label
            and timing["submit"] == step
            and timing["first"] == step + 2
        )
        step = timing["first"]
    with np.load(root / "initial.npz", allow_pickle=False) as z:
        tick = int(z["tick"])
    with np.load(
        a.base / "input/pairs" / (root.name + ".npz"), allow_pickle=False
    ) as z:
        past = z["a1"][tick - 10 : tick]
    env = make_env(row["task"], 10, False)
    try:
        times = list(range(0, 1000, 10)) + list(range(1000, 6001, 40))
        paths = {}
        poses = {}
        actions = {}
        for name in arms:
            paths[name], poses[name], actions[name] = trace(
                env, folder, name, past, row
            )
        for t in times:
            if t <= step * 100:
                np.testing.assert_array_equal(paths["keep"][t], paths[label][t])
        distance = (
            np.linalg.norm(poses["keep"][:, :3] - poses[label][:, :3], axis=1) * 1000
        )
        assert abs(distance[10] - case[label]["mm"]) < 0.00001
        assert np.array_equal(actions["keep"][:step], actions[label][:step])
        assert (
            np.count_nonzero(
                np.any(actions["keep"][step:10] != actions[label][step:10], 1)
            )
            == case[label]["changed"]
        )
        meta = {
            "row": case,
            "clock": timing,
            "times": times,
            "target": row["target"],
            "distance": distance.tolist(),
            "grip": {arm: (actions[arm][:10, 6] > 0).tolist() for arm in arms},
        }
        (out / "meta.json").write_text(json.dumps(meta, allow_nan=False))
        side = 740
        model = env.sim.model._model
        model.vis.global_.offwidth = max(side, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(side, model.vis.global_.offheight)
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        option.geomgroup[1] = 1
        with mujoco.Renderer(model, height=side, width=side) as renderer:
            for name in arms:
                target = out / name
                target.mkdir(exist_ok=True)
                for i, t in enumerate(times):
                    restore(env, paths[name][t])
                    renderer.update_scene(
                        env.sim.data._data, camera="agentview", scene_option=option
                    )
                    Image.fromarray(renderer.render()).save(
                        target / f"{i:04d}.jpg", quality=94, subsampling=0
                    )
                print(j, name, len(times), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for k in ["base", "runs", "cases", "dest"]:
        p.add_argument(k, type=Path)
    p.add_argument("--timed", action="store_true")
    a = p.parse_args()
    linear()
    selected = read(a.cases)
    for i, case in enumerate(selected):
        episode(a, case, i)
