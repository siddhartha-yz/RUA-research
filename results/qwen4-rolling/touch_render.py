"""Replay three selected diagonal cases and keep the exact first and last scoring conditions."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from contact import free_joints
from coverage_colors import linear
from tail_goals import restore
from touch_branch import placements, simulate
from touch_replay import digest, instruments
from world import make_env

CASES = [(0, 7), (2, 6), (5, 6)]


def record(env, row, pair, bits, d, style, expected):
    orig = env.sim.step
    trace = []

    def capture(*args, **kwargs):
        ret = orig(*args, **kwargs)
        trace.append(env.get_sim_state().copy())
        return ret

    env.sim.step = capture
    try:
        seen, out, key = simulate(env, row, pair, bits, d, style)
    finally:
        env.sim.step = orig
    assert seen[0] == expected["alarm"] and out == expected[style]
    n = len(pair["a1"])
    initial = pair["sim"][-1].copy()
    q = free_joints(env)[row["target"] + "_joint0"]
    initial[q][:2] += np.array(d[1:]) * d[0] / (1000 * np.sqrt(2))
    path = np.vstack((initial, np.asarray(trace[-50 * n :])[9::10]))
    assert len(path) == 5 * n + 1 and digest(path[::5]) == key
    return path, seen[1]


def main(a):
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        project_points_from_world_to_camera,
    )

    linear()
    rows = [
        r
        for r in json.loads((a.base / "pairs.json").read_text())
        if r["division"] != "train"
    ]
    for j, trial in CASES:
        ex = json.loads((a.study / f"{j:02d}.json").read_text())[trial]
        row = rows[j]
        folder = a.dest / f"{j:02d}"
        folder.mkdir(exist_ok=True, parents=True)
        meta = {"source": j, "trial": trial, "alarm": ex["alarm"], "outcomes": {}}
        env = make_env(row["task"], 10, False)
        try:
            bits = instruments(env)
            with np.load(
                a.base / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False
            ) as pair:
                close = int(
                    (np.flatnonzero(np.diff((pair["a1"][:, 6] > 0).astype(int))) + 1)[1]
                )
                start = close * 5 - 50
                meta["close"] = close
                joint = free_joints(env)[row["target"] + "_joint0"]
                d = list(placements())[trial]
                selected = {}
                for style in ("keep", "drop", "normal"):
                    path, issue = record(env, row, pair, bits, d, style, ex)
                    meta["issue_ms"] = (issue - close) * 100
                    meta["outcomes"][style] = ex[style]
                    selected[style] = path[start:]
                until = 5 * (issue - close) + 50
                for arr in selected.values():
                    np.testing.assert_array_equal(
                        arr[: until + 1], selected["keep"][: until + 1]
                    )
            size = a.size
            model = env.sim.model._model
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
            model.vis.global_.offheight = max(model.vis.global_.offheight, size)
            opt = mujoco.MjvOption()
            # Match robosuite's default rendering of visual meshes only.
            opt.geomgroup[0] = 0
            opt.geomgroup[1] = 1
            with mujoco.Renderer(model, height=size, width=size) as renderer:
                for style, path in selected.items():
                    od = folder / style
                    od.mkdir(exist_ok=True)
                    uv = []
                    meta["frames"] = len(path)
                    for z, state in enumerate(path):
                        restore(env, state)
                        transform = get_camera_transform_matrix(
                            env.sim, "agentview", size, size
                        )
                        xy = project_points_from_world_to_camera(
                            state[joint][None, :], transform, size, size
                        )[0, ::-1]
                        uv.append(xy.tolist())
                        if a.check and z not in {0, 25, 50, 75, 100, len(path) - 1}:
                            continue
                        file = od / f"{z:04d}.jpg"
                        if not file.exists():
                            renderer.update_scene(
                                env.sim.data._data, camera="agentview", scene_option=opt
                            )
                            image = renderer.render()
                            Image.fromarray(image).save(file, quality=95, subsampling=0)
                    meta[style] = uv
                    print(j, style, len(path), flush=True)
            (folder / "meta.json").write_text(json.dumps(meta, allow_nan=False))
        finally:
            env.close()
        if a.check:
            break


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for k in ("base", "study", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--size", type=int, default=672)
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
