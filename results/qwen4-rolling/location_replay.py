"""Play each ten-command prediction in LIBERO, with no feature refresh."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from world import initialize, make_env, state

MODES = ("blank_one", "blank_both", "axis_one", "axis_both", "xy_one", "xy_both")
FOLLOWUP = ("xy_hide_hand", "xy_hide_context", "xy_hide_both")
ESTIMATED = ("estimate_both", "estimate_only", "weak_both", "weak_only")


def run(c, job, count, modes, limit):
    rows = json.loads((c / "cue_order.json").read_text())
    keys = [r["tag"] for r in rows]
    assert len(rows) == len(set(keys)) == 64
    tasks = sorted(enumerate(rows), key=lambda p: (p[1]["task"], p[1]["tag"]))
    part = np.array_split(np.arange(len(tasks)), count)[job]
    current = env = None
    done = 0
    try:
        for mode in modes:
            dest = c / "run" / mode
            dest.mkdir(exist_ok=True, parents=True)
            with np.load(c / (mode + ".npz"), allow_pickle=False) as f:
                assert f["tags"].tolist() == keys
                cmds = f["cmd"]
            assert cmds.shape == (64, 3, 4, 2, 2, 10, 7)
            assert np.isfinite(cmds).all() and abs(cmds).max() <= 1
            for j in part:
                t0 = time.monotonic()
                i, r = tasks[j]
                dst = dest / (r["tag"] + ".npz")
                if dst.exists():
                    continue
                if current != r["task"]:
                    if env is not None:
                        env.close()
                    current = r["task"]
                    env = make_env(current, 10, False)
                starts = np.load(
                    c / "swap" / r["tag"] / "world.npy", allow_pickle=False
                )
                with np.load(
                    c / f"before_turn/{r['i']:03d}.npz", allow_pickle=False
                ) as z:
                    pre = z["pre"]
                assert pre.shape == (10, 7) and (pre[:, 6] == -1).all()
                ends = np.empty((3, 4, 2, 2, 3))
                begin = None
                for seed, draw, layout, obj in np.ndindex(ends.shape[:-1]):
                    env.seed(2026)
                    env.reset()
                    obs = initialize(env, starts[layout], pre)
                    assert np.allclose(
                        env.get_sim_state(), starts[layout], rtol=0, atol=1e-9
                    )
                    x0 = state(obs)[:3].copy()
                    if begin is None:
                        begin = x0
                    assert np.array_equal(x0, begin)
                    for control in cmds[i, seed, draw, layout, obj]:
                        obs, *_ = env.step(control.astype(float).copy())
                    ends[seed, draw, layout, obj] = (state(obs)[:3] - begin) * 1000
                assert np.isfinite(ends).all()
                with dst.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(
                        f, mode=mode, tag=r["tag"], begin=begin, ends=ends
                    )
                dst.with_suffix(".part").rename(dst)
                print(
                    "finished",
                    mode,
                    r["tag"],
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )
                done += 1
                if done == limit:
                    return
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument(
        "--modes", choices=MODES + FOLLOWUP + ESTIMATED, nargs="+", default=MODES
    )
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if not __debug__ or not 0 <= a.worker < a.count <= 64:
        raise ValueError("Check options and enable assertions")
    run(a.root, a.worker, a.count, a.modes, a.limit)
