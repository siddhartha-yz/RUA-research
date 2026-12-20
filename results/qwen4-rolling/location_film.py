"""Recreate three selected illustrative trials. The policy never receives these overlays."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix,
    project_points_from_world_to_camera,
)

from contact import free_joints
from coverage_colors import linear
from world import initialize, make_env, state

SIZE = 640
CLIPS = (("025_0", 0, 1), ("025_0", 1, 0), ("023_0", 1, 0))
METHODS = ("blank_both", "xy_both", "xy_hide_context", "estimate_only")


def record(c, out, env, r, layout, request, mode, idx):
    seed, draw = 1, 1
    with np.load(c / (mode + ".npz"), allow_pickle=False) as f:
        assert f["tags"][idx] == r["tag"]
        commands = f["cmd"][idx, seed, draw, layout, request]
    with np.load(c / f"before_turn/{r['i']:03d}.npz", allow_pickle=False) as f:
        pre = f["pre"]
    begin = np.load(c / "swap" / r["tag"] / "world.npy", allow_pickle=False)[layout]
    env.seed(2026)
    env.reset()
    obs = initialize(env, begin, pre)
    start = state(obs)[:3]
    assert np.allclose(env.get_sim_state(), begin, rtol=0, atol=1e-9)
    past = [env.get_sim_state()]
    step = env.sim.step
    count = 0

    def log(*args, **kwargs):
        nonlocal count
        result = step(*args, **kwargs)
        count += 1
        if count % 10 == 0:
            past.append(env.get_sim_state())
        return result

    env.sim.step = log
    observed = [start]
    try:
        for action in commands:
            obs, *_ = env.step(action.astype(float).copy())
            observed.append(state(obs)[:3])
    finally:
        env.sim.step = step
    assert count == 500 and len(past) == 51
    with np.load(c / "run" / mode / (r["tag"] + ".npz"), allow_pickle=False) as z:
        expected = z["ends"][seed, draw, layout, request]
        assert np.array_equal(z["begin"], start)
        np.testing.assert_allclose(
            1000 * (observed[-1] - start), expected, rtol=0, atol=1e-6
        )
    obj = [free_joints(env)[n + "_joint0"] for n in r["names"]]
    hom = np.array([past[0][j] for j in obj])
    out.mkdir(exist_ok=False, parents=True)
    frames = []
    for k, saved in enumerate(past):
        env.set_state(saved.copy())
        env.sim.forward()
        ee = env.sim.data.site_xpos[env.robots[0].eef_site_id].copy()
        camera = get_camera_transform_matrix(env.sim, "agentview", SIZE, SIZE)
        pos = np.array([saved[loc] for loc in obj])
        assert np.max(np.linalg.norm(pos[:, :2] - hom[:, :2], axis=-1)) < 1e-3
        pts = project_points_from_world_to_camera(
            np.vstack([pos, ee]), camera, SIZE, SIZE
        )[:, ::-1]
        frame = env.sim.render(width=SIZE, height=SIZE, camera_name="agentview")
        Image.fromarray(frame[::-1].copy()).save(
            out / f"{k:02d}.jpg", quality=96, subsampling=0
        )
        frames.append({"xy": pts.tolist(), "ee": ee.tolist()})
    # Observation returned by robosuite may lag the freshly forwarded site by one
    # physics substep. Retain the controller's ten measured command endpoints.
    differences = np.linalg.norm(
        np.array([q["ee"] for q in frames[::5]]) - observed, axis=-1
    )
    print(
        out.name, "max render/observation delta mm", 1000 * max(differences), flush=True
    )
    assert max(differences) < 0.002
    return {
        "goal": request,
        "names": r["names"],
        "objects": hom.tolist(),
        "observed": np.array(observed).tolist(),
        "frames": frames,
    }


def film(c, dest):
    linear()
    rows = json.loads((c / "cue_order.json").read_text())
    clips = []
    task = env = None
    try:
        for j, (tag, layout, req) in enumerate(CLIPS):
            i = [q["tag"] for q in rows].index(tag)
            r = rows[i]
            if task != r["task"]:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, True)
            clip = [
                record(c, dest / f"{j}_{b}", env, r, layout, req, mode, i)
                for b, mode in enumerate(METHODS)
            ]
            assert all(q["objects"] == clip[0]["objects"] for q in clip)
            assert all(q["observed"][0] == clip[0]["observed"][0] for q in clip)
            clips.append(clip)
    finally:
        if env is not None:
            env.close()
    (dest / "clips.json").write_text(json.dumps(clips, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Assertions are required")
    film(args.root, args.out)
