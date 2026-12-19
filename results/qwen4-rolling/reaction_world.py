"""LIBERO worker with a deliberately paused clock to isolate command availability.
Only current views and measured state go to the policy. No future states are read.
"""

import sys
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from world import initialize, make_env, state, views


def image(obs):
    return views(obs)[::-1].copy().tobytes()


def execute(env, conn, obs, n, dest):
    motion = [env.get_sim_state()]
    poses = [state(obs)]
    sim = env.sim
    original = sim.step
    inner = 0

    def capture(*args, **kwargs):
        nonlocal inner
        out = original(*args, **kwargs)
        inner += 1
        if not inner % 10:
            motion.append(env.get_sim_state())
        return out

    sim.step = capture
    try:
        for j in range(n):
            conn.send(("obs", j, image(obs), poses[-1].tolist()))
            op, tick, action = conn.recv()
            assert op == "command" and tick == j
            a = np.asarray(action, np.float64)
            assert a.shape == (7,) and np.isfinite(a).all() and abs(a).max() <= 1.00001
            obs, *_ = env.step(a.copy())
            poses.append(state(obs))
    finally:
        sim.step = original
    dt = float(env.env.model_timestep)
    assert np.isclose(dt, 0.002) and inner == 50 * n
    assert len(motion) == 5 * n + 1
    np.savez_compressed(
        dest, motion=np.stack(motion), poses=np.stack(poses), physics_dt=dt, dt=10 * dt
    )
    conn.send(("done", inner))


def main():
    conn = Connection(int(sys.argv[1]))
    env = None
    task = None
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "close":
                break
            op, which, path, *args = msg
            if task != which:
                if env is not None:
                    env.close()
                env = None
                task = which
                env = make_env(task, 10, render=True)
            env.seed(2026)
            env.reset()
            with np.load(Path(path), allow_pickle=False) as z:
                past = z["pre_actions"][-10:].copy()
                sims = z["sim"].copy()
            assert len(sims) == 11
            if op == "history":
                # Restore the ten common past states. Never step with a label.
                frames = [image(env.set_init_state(s.copy())) for s in sims[:-1]]
                conn.send(("history", frames))
            else:
                assert op == "run"
                obs = initialize(env, sims[-1], past)
                execute(env, conn, obs, *args)
    finally:
        if env is not None:
            env.close()
        conn.close()


if __name__ == "__main__":
    main()
