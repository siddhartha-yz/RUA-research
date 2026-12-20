"""Witness runs with one fixed seed and draw, including a real exchanged-code replay."""

import argparse
from pathlib import Path
import json
import numpy as np
from world import make_env, initialize, state


def select(code, valid, actions):
    if 0 <= code < 10 and valid[code]:
        return actions[code]
    return np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], (10, 1))


def replay(a):
    dest = a.folder / "repeat"
    dest.mkdir(exist_ok=True)
    rows = json.loads((a.root / "cue_order.json").read_text())
    items = [json.loads(x) for x in a.test.read_text().splitlines()]
    selected = {
        (q["tag"], q["side"], q["branch"]): q["code"]
        for q in items
        if q["family"] == "spoken"
    }
    assert len(selected) == 48 * 4
    with np.load(a.folder / "motion.npz") as z:
        cmd = z["cmd"][:, 0, 0]
        valid = z["valid"]
        assert z["tags"].tolist() == [r["tag"] for r in rows]
    work = [(i, r) for i, r in enumerate(rows) if not r["train"]]
    tasks = sorted(work, key=lambda x: x[1]["task"])
    env = current = None
    try:
        for i, r in [
            tasks[j] for j in np.array_split(np.arange(len(tasks)), a.count)[a.worker]
        ]:
            tag = r["tag"]
            if current != r["task"]:
                if env is not None:
                    env.close()
                current = r["task"]
                env = make_env(current, 10, False)
            with np.load(a.root / f"before_turn/{r['i']:03d}.npz") as z:
                pre = z["pre"]
            starts = np.load(a.root / f"swap/{tag}/world.npy")
            poses = np.empty((2, 2, 2, 11, 9))
            ends = np.empty((2, 2, 2, 3))
            codes = np.empty((2, 2, 2), int)
            for mode, j, k in np.ndindex((2, 2, 2)):
                env.seed(2026)
                env.reset()
                obs = initialize(env, starts[j], pre)
                code = selected[tag, j, k ^ mode]
                codes[mode, j, k] = code
                movement = select(code, valid[i, j], cmd[i, j])
                path = [state(obs)]
                for u in movement:
                    obs, *_ = env.step(u.astype(float).copy())
                    path.append(state(obs))
                poses[mode, j, k] = np.array(path)
                ends[mode, j, k] = (path[-1] - path[0])[:3] * 1000
            np.testing.assert_array_equal(poses[0], poses[1, :, ::-1])
            with np.load(a.folder / "roll" / (tag + ".npz")) as ref:
                for m, j, k in np.ndindex((2, 2, 2)):
                    np.testing.assert_allclose(
                        ends[m, j, k],
                        ref["ends"][0, 0, j, min(codes[m, j, k], 10)],
                        atol=1e-6,
                        rtol=0,
                    )
            with (dest / (tag + ".npz")).open("xb") as f:
                np.savez_compressed(f, codes=codes, poses=poses, ends=ends)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "test"):
        p.add_argument(k, type=Path)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    replay(p.parse_args())
