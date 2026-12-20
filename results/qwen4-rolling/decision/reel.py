"""Re-render real trajectories. Sample the 500 Hz simulation every 40 ms."""

import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image
from contact import free_joints
from coverage_colors import linear
from grip_grid import physical
from world import make_env
from tail_replay import replay
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix,
    project_points_from_world_to_camera,
)
from commands import NAMES, object_id


def render(c, folder, env, r, root, out, label, seed, old):
    i = r["i"]
    p = out / ("old" if old else label)
    p.mkdir(exist_ok=True, parents=True)
    if (p / "info.json").exists():
        return
    if old:
        with np.load(root / f"{i:03d}.npz") as q:
            motion = q["motion"]
        goal = object_id(r["target"])
        msg = {"requests": [], "actions": [], "clock": False}
    else:
        f = folder / f"{i:03d}_{label}_{seed}"
        msg = json.loads(f.with_suffix(".json").read_text())
        goal = msg["goal"]
        with np.load(f.with_suffix(".npz")) as q:
            path = q["path"]
            cmd = q["cmd"]
            poses = q["poses"]
        with np.load(c / f"input/pairs/{i:03d}.npz") as q:
            pre = q["pre"]
        replay(env, path[0], pre, cmd, p / "replay.npz")
        with np.load(p / "replay.npz") as q:
            motion = q["motion"]
            np.testing.assert_allclose(q["poses"], poses, rtol=0, atol=1e-8)
        np.testing.assert_allclose(path, motion[::5], rtol=0, atol=1e-8)
    first = r["object"]
    second = NAMES[goal] + "_1"
    score = [physical(env, n, motion[::5])["outcome"] for n in (first, second)]
    info = dict(
        id=i,
        goal=goal,
        first=object_id(first),
        score=score,
        clock=msg["clock"],
        decisions=[
            dict(
                at=u["at"],
                used=u.get("used"),
                code=u.get("code"),
                ms=u.get("elapsed_ms"),
            )
            for u in msg["requests"]
        ],
        jaw=[j.get("jaw_tick") for j in msg["actions"]],
        points=[],
    )
    if "gap_mm" in msg:
        info["gap_mm"] = msg["gap_mm"]
    geom = free_joints(env)
    items = [geom[u + "_joint0"] for u in (first, second)]
    size = 860
    for j, z in enumerate(motion[::2]):
        env.set_state(z.copy())
        env.sim.forward()
        wrist = env.sim.data.site_xpos[env.robots[0].eef_site_id].copy()
        mat = get_camera_transform_matrix(env.sim, "agentview", size, size)
        coords = project_points_from_world_to_camera(
            np.vstack([z[s] for s in items] + [wrist]), mat, size, size
        )
        rgb = env.sim.render(width=size, height=size, camera_name="agentview")[
            ::-1
        ].copy()
        Image.fromarray(rgb).save(p / f"{j:03d}.jpg", quality=94, subsampling=0)
        info["points"].append(coords[:, ::-1].tolist())
    (p / "info.json").write_text(json.dumps(info))
    print(i, label, old, score, len(motion), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--old", type=Path)
    p.add_argument("--labels", nargs="+", default=["go"])
    p.add_argument("--ids", nargs="+", type=int, required=True)
    p.add_argument("--seed", type=int, default=20261219)
    a = p.parse_args()
    linear()
    rows = json.loads((a.root / "input/pairs.json").read_text())
    for i in a.ids:
        r = next(q for q in rows if q["i"] == i)
        env = make_env(r["task"], 10, True)
        try:
            for name in a.labels:
                render(
                    a.root,
                    a.folder,
                    env,
                    r,
                    a.old,
                    a.out / f"{i:03d}",
                    name,
                    a.seed,
                    False,
                )
            if a.old is not None:
                render(
                    a.root,
                    a.folder,
                    env,
                    r,
                    a.old,
                    a.out / f"{i:03d}",
                    "old",
                    a.seed,
                    True,
                )
        finally:
            env.close()


if __name__ == "__main__":
    main()
