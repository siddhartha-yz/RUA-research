"""Clock-owning LIBERO process. No model calls, labels or text decisions in its loop."""

import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from world import initialize, make_env, state, views

PERIOD = 100.0


def now():
    return time.perf_counter_ns() * 1e-6


def until(target):
    remaining = (target - now()) * 0.001
    if remaining > 0:
        time.sleep(remaining)


def execute(conn, env, obs, first, n, save, dt):
    frames = []
    motion = [env.get_sim_state()]
    records = []
    sim = env.sim
    original = sim.step
    inner = 0

    def capture(*args, **kwargs):
        nonlocal inner
        ret = original(*args, **kwargs)
        inner += 1
        if inner % 10 == 0:
            motion.append(env.get_sim_state())
        return ret

    sim.step = capture
    try:
        clock = now()
        camera_time = clock
        for i in range(n):
            deadline = clock + i * PERIOD
            until(deadline)
            picked = None
            used_revision = False
            if i == 0:
                picked = first
            else:
                # Never await the model. Discard late commands. Count every miss.
                while conn.poll(0):
                    msg = conn.recv()
                    if msg[0] != "action":
                        raise ValueError(msg[0])
                    if msg[1] == i:
                        revision = len(msg) > 3 and msg[3]
                        if revision and (picked is None or msg[4] > deadline):
                            # Reject a revision offered after the nominal deadline.
                            continue
                        picked = msg[2]
                        used_revision = bool(revision)
                    elif msg[1] > i:
                        raise ValueError("Future command")
            missed = picked is None
            action = np.zeros(7) if missed else np.array(picked, dtype=np.float64)
            assert (
                action.shape == (7,)
                and np.isfinite(action).all()
                and np.max(np.abs(action)) <= 1.00001
            )
            xyz = state(obs)
            capture_start = now()
            rgb = views(obs)[::-1].copy()
            packet = (
                "frame",
                i,
                clock,
                camera_time,
                capture_start,
                xyz.tolist(),
                action.tolist(),
                rgb.tobytes(),
                used_revision,
            )
            conn.send(packet)
            applied = now()
            obs, *_ = env.step(action.copy())
            completed = now()
            records.append(
                {
                    "tick": i,
                    "available": round(camera_time - clock, 3),
                    "published": round(capture_start - clock, 3),
                    "applied": round(applied - clock, 3),
                    "step_end": round(completed - clock, 3),
                    "missed": missed,
                    "revised": used_revision,
                    "position": state(obs)[:3].tolist(),
                    "action": action.tolist(),
                }
            )
            camera_time = completed
            frames.append(xyz)
        until(clock + n * PERIOD)
        elapsed = now() - clock
    finally:
        sim.step = original
    if save:
        np.savez_compressed(
            save,
            motion=np.stack(motion),
            poses=np.stack([*frames, state(obs)]),
            physics_dt=dt,
            dt=dt * 10,
        )
    return {
        "steps": records,
        "elapsed_ms": round(elapsed, 3),
        "physics_steps": inner,
        "sim_ms": inner * dt * 1000,
    }


def main():
    conn = Connection(int(sys.argv[1]))
    env = None
    task = None
    try:
        while True:
            msg = conn.recv()
            if msg[0] == "action":
                continue  # A command which missed the final boundary.
            if msg[0] == "close":
                return
            tag, item, path, grip = msg
            assert grip in ("history", "reset")
            assert tag == "prepare"
            if task != item["task"]:
                if env is not None:
                    env.close()
                    env = None
                task = item["task"]
                env = make_env(task, 10, render=True)
            env.seed(2026)
            env.reset()
            with np.load(Path(path), allow_pickle=False) as z:
                init = z["sim"][-1].copy()
                past = z["pre_actions"][-10:].copy() if grip == "history" else None
            obs = initialize(env, init, past)
            conn.send(("ready", state(obs).tolist()))
            tag, first, n, save = conn.recv()
            assert tag == "go"
            result = execute(
                conn, env, obs, first, n, save, float(env.env.model_timestep)
            )
            conn.send(("done", result))
    finally:
        if env is not None:
            env.close()
        conn.close()


if __name__ == "__main__":
    main()
