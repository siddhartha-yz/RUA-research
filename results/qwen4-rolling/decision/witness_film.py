"""Render measured trials again, checking all ten poses against the witness run."""

from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
from world import initialize, make_env, state
from coverage_colors import linear
from contact import free_joints
from commands import NAMES, object_id
from reach_check import select
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix,
    project_points_from_world_to_camera,
)

# tag, layout, request, replace the chosen code with the other request's code
STILLS = [
    ("005_0", 0, 0, 0),
    ("005_0", 0, 0, 1),
    ("005_0", 1, 0, 0),
    ("005_0", 1, 1, 0),
    ("023_0", 0, 1, 0),
    ("025_0", 1, 0, 0),
]
SIZE = 752


def frame(env, z, labels):
    env.set_state(z.copy())
    env.sim.forward()
    xyz = env.sim.data.site_xpos[env.robots[0].eef_site_id].copy()
    cam = get_camera_transform_matrix(env.sim, "agentview", SIZE, SIZE)
    pts = project_points_from_world_to_camera(
        np.vstack([xyz] + [z[k] for k in labels]), cam, SIZE, SIZE
    )
    rgb = env.sim.render(camera_name="agentview", height=SIZE, width=SIZE)[::-1]
    return Image.fromarray(rgb), pts[:, ::-1].tolist()


def clip(c, b, d, rows, index, item):
    tag, j, k, m = item
    i = next(i for i, r in enumerate(rows) if r["tag"] == tag)
    r = rows[i]
    with np.load(b / "repeat" / (tag + ".npz")) as ref:
        chosen = int(ref["codes"][m, j, k])
        expected = ref["poses"][m, j, k]
    with np.load(b / "motion.npz") as q:
        valid = q["valid"][i, j]
        cmd = select(chosen, valid, q["cmd"][i, 0, 0, j])
    want = object_id(r["names"][k])
    env = make_env(r["task"], 10, True)
    try:
        starts = np.load(c / f"swap/{tag}/world.npy")
        with np.load(c / f"before_turn/{r['i']:03d}.npz") as z:
            pre = z["pre"]
        env.seed(2026)
        env.reset()
        obs = initialize(env, starts[j], pre)
        hand = [state(obs)]
        past = [env.get_sim_state()]
        step = env.sim.step
        t = 0

        def hook(*args, **kwargs):
            nonlocal t
            result = step(*args, **kwargs)
            t += 1
            if t % 10 == 0:
                past.append(env.get_sim_state())
            return result

        env.sim.step = hook
        try:
            for u in cmd:
                obs, *_ = env.step(u.astype(float).copy())
                hand.append(state(obs))
        finally:
            env.sim.step = step
        np.testing.assert_allclose(np.array(hand), expected, atol=1e-9, rtol=0)
        assert len(past) == 51
        q = free_joints(env)
        labels = [q[NAMES[n] + "_1_joint0"] for n in (want, chosen)]
        xy = starts[j, labels[1]][:2]
        dist = np.linalg.norm(np.asarray(hand)[:, :2] - xy, axis=1) * 1000
        points = []
        folder = d / str(index)
        folder.mkdir(exist_ok=True)
        for t, s in enumerate(past):
            im, uv = frame(env, s, labels)
            points.append(uv)
            im.save(folder / f"{t:02d}.jpg", quality=96, subsampling=0)
        copy = Image.open(c / f"swap/{tag}/{j}.png")
        copy.crop((0, 0, 200, 200)).save(folder / "input.png")
        return dict(
            tag=tag,
            correct=want,
            selected=chosen,
            visible=bool(valid[chosen]),
            side=j,
            gap_mm=float(dist[0] - dist[-1]),
            points=points,
        )
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    linear()
    rows = json.loads((a.root / "cue_order.json").read_text())
    results = []
    for i, item in enumerate(STILLS):
        result = clip(a.root, a.folder, a.out, rows, i, item)
        results.append(result)
        print(i, item, result["gap_mm"], flush=True)
    (a.out / "clips.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
