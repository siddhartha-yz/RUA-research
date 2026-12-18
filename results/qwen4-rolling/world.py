"""LIBERO step and camera conventions. Simulator state is used only by the evaluator."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def make_env(task, freq=20, render=True):
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    suite, index = task.split("/t")
    bench = benchmark.get_benchmark_dict()[suite]()
    path = bench.get_task_bddl_file_path(int(index))
    env = ControlEnv(
        bddl_file_name=path,
        camera_heights=200,
        camera_widths=200,
        has_renderer=False,
        has_offscreen_renderer=render,
        use_camera_obs=render,
        render_gpu_device_id=-1,
        control_freq=freq,
        hard_reset=False,
        ignore_done=True,
        horizon=10000,
    )
    env.seed(2026)
    env.reset()
    return env


def state(obs):
    return np.concatenate(
        [obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]
    )


def views(obs):
    return np.concatenate(
        [obs["agentview_image"], obs["robot0_eye_in_hand_image"]], axis=1
    )


def restore_gripper(env, past):
    """Reconstruct PandaGripper.current_action without stepping physics or reading future actions."""
    g = env.robots[0].gripper
    substeps = round(0.1 / float(env.env.model_timestep))
    if type(g).__name__ != "PandaGripper" or substeps != 50 or g.speed != 0.01:
        raise ValueError("Audited only for the 500 Hz robosuite 1.4.1 Panda gripper")
    a = np.asarray(past)[-10:, 6]
    assert len(a) == 10 and np.isfinite(a).all()
    # This component-wise clipped sum is monotone in its initial state. Propagate
    # the whole interval. Use recent history only when both limits agree.
    ends = np.array([[-1.0, -1.0], [1.0, 1.0]])
    for cmd in a:
        ends = np.clip(
            ends + substeps * g.speed * np.sign(cmd) * np.array([-1.0, 1.0]), -1.0, 1.0
        )
    if not np.allclose(ends[0], ends[1], rtol=0, atol=1e-10):
        raise ValueError(
            "Ambiguous gripper state. Provide a longer history or saved controller state."
        )
    g.current_action = ends[0].copy()
    return ends[0].copy()


def initialize(env, init, past=None):
    obs = env.set_init_state(init.copy())
    robot = env.robots[0]
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    if past is not None:
        restore_gripper(env, past)
    return obs


def run(env, init, cmds, freq, render):
    obs = initialize(env, init)
    states = [state(obs)]
    sims = [env.get_sim_state()]
    images = []
    times = []
    if render:
        images.append(views(obs))
    for action in cmds:
        t0 = time.perf_counter()
        for _ in range(freq // 10):
            obs, *_ = env.step(action.astype(float).copy())
        times.append(time.perf_counter() - t0)
        states.append(state(obs))
        sims.append(env.get_sim_state())
        if render:
            images.append(views(obs))
    return np.array(states), np.array(sims), images, times


def compare(data, env, sub, key, freq, render):
    with np.load(data / sub / "physics" / (key + "_physics.npz")) as z:
        sims = z["sim"]
        actual = z["actual"]
        paths = z["paths"]
        raw = z["simulator_paths"]
    reports = []
    for branch in range(2):
        poses, track, imgs, cost = run(env, sims[-1], actual[branch], freq, render)
        pos = np.linalg.norm(poses[:, :3] - paths[branch, :, :3], axis=-1)
        diff = np.max(np.abs(track[:, :8] - raw[branch, :, :8]), axis=1)
        r = {
            "initial_mm": round(float(pos[0]) * 1e3, 6),
            "first_mm": round(float(pos[1]) * 1e3, 6),
            "last_mm": round(float(pos[-1]) * 1e3, 6),
            "peak_mm": round(float(pos.max()) * 1e3, 6),
            "max_joint_diff": round(float(diff.max()), 8),
            "step_mean_ms": round(float(np.mean(cost)) * 1000, 3),
            "branch": branch,
        }
        if render:
            from PIL import Image

            pic = np.array(
                Image.open(data / sub / "observations" / (key + "_current.png"))
            ).astype(float)
            cams = imgs[0].reshape(200, 2, 200, 3)
            r["rgb_mae"] = {
                k: round(float(np.abs(pic - img.reshape(200, 400, 3)).mean()), 3)
                for k, img in [
                    ("identity", cams),
                    ("flip_v", cams[::-1]),
                    ("flip_h", cams[:, :, ::-1]),
                    ("rot180", cams[::-1, :, ::-1]),
                ]
            }
        reports.append(r)
    return reports


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--freq", type=int, default=20)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--task", default="libero_spatial/t01")
    ap.add_argument("--limit", type=int, default=1)
    a = ap.parse_args()
    world = make_env(a.task, a.freq, a.render)
    try:
        count = 0
        for file in sorted(a.data.glob("train-*/targets/*.npz")):
            with np.load(file) as v:
                if str(v["task"]) != a.task:
                    continue
            print(
                json.dumps(
                    compare(
                        a.data,
                        world,
                        file.parent.parent.name,
                        file.stem,
                        a.freq,
                        a.render,
                    )
                ),
                flush=True,
            )
            count += 1
            if count >= a.limit:
                break
    finally:
        world.close()
