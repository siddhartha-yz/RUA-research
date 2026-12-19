"""Replay expert commands from the same restored starting state as online trials.

This is an open-loop control for accumulated simulator error. It does not run a
policy, nor does it provide any of its results to a policy.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from world import initialize, make_env, state


def replay(env, initial, past, commands, dest):
    env.seed(2026)
    env.reset()
    obs = initialize(env, initial, past)
    poses = [state(obs)]
    motion = [env.get_sim_state()]
    inner = 0
    original = env.sim.step

    def capture(*args, **kwargs):
        nonlocal inner
        ret = original(*args, **kwargs)
        inner += 1
        if inner % 10 == 0:
            motion.append(env.get_sim_state())
        return ret

    env.sim.step = capture
    try:
        for a in commands:
            obs, *_ = env.step(a.astype(float).copy())
            poses.append(state(obs))
    finally:
        env.sim.step = original
    assert len(poses) == 1 + len(commands) and len(motion) == 1 + 5 * len(commands)
    assert inner == 50 * len(commands) and np.isclose(
        float(env.env.model_timestep), 0.002
    )
    assert np.allclose(motion[0], initial, rtol=0, atol=1e-9)
    np.savez_compressed(
        dest, poses=np.stack(poses), motion=np.stack(motion), physics_dt=0.002, dt=0.02
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "pack": "pack",
        "plan": "plan.json",
        "out": "replay_tail",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    env = task = None
    try:
        for i, row in enumerate(json.loads(a.plan.read_text())):
            if task != row["task"]:
                if env is not None:
                    env.close()
                    env = None
                task = row["task"]
                env = make_env(task, 10, False)
            base = row["folder"]
            key = row["key"]
            with np.load(a.data / base / "physics" / (key + "_physics.npz")) as z:
                initial = z["sim"][-1].copy()
                pre = z["pre_actions"][-10:].copy()
            for b in (0, 1):
                with np.load(a.pack / base / "rollouts" / f"{key}_{b}.npz") as z:
                    commands = z["past"][1:]
                replay(env, initial, pre, commands, a.out / f"{i:03d}_replay_{b}.npz")
            print("replayed", i, len(commands), flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
