"""Counterfactual replay of identical commands. No policy or encoder is called.

Run with the LIBERO Python. One state per 20 ms is optionally archived for film.
Object error is the largest position error among all free-joint origins.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from world import initialize, make_env, state


def free_joints(env):
    m = env.sim.model
    out = {}
    for name in m.joint_names:
        q = m.get_joint_qpos_addr(name)
        if isinstance(q, tuple) and q[1] - q[0] == 7:
            # First scalar in a flattened simulator state is time.
            out[name] = slice(1 + q[0], 4 + q[0])
    assert out
    return out


def mm(x):
    return np.round(np.asarray(x) * 1000, 4).tolist()


def replay(env, initial, hist, commands, reference, path, trace, is_bowl):
    env.seed(2026)
    env.reset()
    obs = initialize(env, initial, hist)
    grip = env.robots[0].gripper
    acc = np.broadcast_to(grip.current_action, (2,)).copy()
    actual = env.sim.step
    motion = [env.get_sim_state()]
    count = 0

    def step(*args, **kwargs):
        nonlocal count
        val = actual(*args, **kwargs)
        count += 1
        if count % 10 == 0:
            motion.append(env.get_sim_state())
        return val

    poses = [state(obs)]
    env.sim.step = step
    try:
        for action in commands:
            obs, *_ = env.step(np.array(action, dtype=float))
            poses.append(state(obs))
    finally:
        env.sim.step = actual
    poses, motion = np.array(poses), np.array(motion)
    assert len(poses) == 11 and len(motion) == 51 and count == 500
    assert np.allclose(motion[0], initial, atol=1e-9, rtol=0)
    if trace:
        np.savez_compressed(
            trace, motion=motion, poses=poses, physics_dt=0.002, dt=0.02
        )
    track = motion[::5]
    joints = free_joints(env)
    err = np.max(
        [
            np.linalg.norm(track[:, q] - reference[:, q], axis=-1)
            for q in joints.values()
        ],
        axis=0,
    )
    ee = np.linalg.norm(poses[:, :3] - path[:, :3], axis=-1)
    gap = poses[:, 7] - poses[:, 8]
    dg = np.abs(gap - (path[:, 7] - path[:, 8]))
    row = {
        "start_acc": acc.tolist(),
        "free_objects": len(joints),
        "max_object_error_per_tick_mm": mm(err),
        "object_first_mm": mm(err[1]),
        "object_last_mm": mm(err[-1]),
        "object_peak_mm": mm(err.max()),
        "eef_last_mm": mm(ee[-1]),
        "eef_peak_mm": mm(ee.max()),
        "gap_first_error_mm": mm(dg[1]),
        "gap_peak_error_mm": mm(dg.max()),
    }
    if is_bowl:
        q = joints["akita_black_bowl_1_joint0"]
        assert q == slice(10, 13)
        row.update(
            bowl_z_mm=mm(motion[:, 12]),
            gap_mm=mm(motion[:, 8] - motion[:, 9]),
            bowl_xyz_mm=mm(track[:, q]),
            ref_xyz_mm=mm(reference[:, q]),
            grip_cmd=np.round(commands[:, 6], 5).tolist(),
        )
    return row, motion


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--traces", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.traces:
        a.traces.mkdir(parents=True, exist_ok=False)
    selected = {
        r["branch"]: r
        for r in map(json.loads, (a.original / "live.jsonl").read_text().splitlines())
        if r["index"] == 2 and r["mode"] == "repair/retain"
    }
    assert len(selected) == 2
    plan = json.loads(a.plan.read_text())
    assert (
        len(plan) == 24
        and plan[2]["task"] == "libero_10/t03"
        and plan[2]["key"] == "ea2d45cf7702a60d98a632e3"
    )
    env = task = None
    rows = []
    try:
        for i, item in enumerate(plan):
            if task != item["task"]:
                if env is not None:
                    env.close()
                    env = None
                task = item["task"]
                env = make_env(task, 10, False)
            with np.load(
                a.data / item["folder"] / "physics" / (item["key"] + "_physics.npz")
            ) as z:
                start = z["sim"][-1]
                hist = z["pre_actions"][-10:]
                for b in (0, 1):
                    for who in ["expert", "recorded"] if i == 2 else ["expert"]:
                        acts = (
                            z["actual"][b]
                            if who == "expert"
                            else np.array([s["action"] for s in selected[b]["steps"]])
                        )
                        for how in ("reset", "history"):
                            dest = (
                                (a.traces / f"{i:03d}_{who}_{how}_{b}.npz")
                                if i == 2 and a.traces
                                else None
                            )
                            r, motion = replay(
                                env,
                                start,
                                hist if how == "history" else None,
                                acts,
                                z["simulator_paths"][b],
                                z["paths"][b],
                                dest,
                                i == 2,
                            )
                            if who == "recorded" and how == "reset":
                                with np.load(
                                    a.original / (selected[b]["label"] + ".npz")
                                ) as old:
                                    r["max_abs_state_delta_vs_film"] = float(
                                        np.abs(old["motion"] - motion).max()
                                    )
                            rows.append(
                                dict(index=i, branch=b, commands=who, gripper=how, **r)
                            )
            print("replayed", i, flush=True)
    finally:
        if env is not None:
            env.close()
    summary = {}
    for how in ["reset", "history"]:
        sub = [r for r in rows if r["commands"] == "expert" and r["gripper"] == how]
        assert len(sub) == 48
        summary[how] = {}
        for k in [
            "object_first_mm",
            "object_last_mm",
            "object_peak_mm",
            "eef_last_mm",
            "eef_peak_mm",
            "gap_first_error_mm",
            "gap_peak_error_mm",
        ]:
            values = np.array([r[k] for r in sub])
            summary[how][k] = {
                "p50_p95_max": np.round(
                    np.percentile(values, [50, 95, 100]), 4
                ).tolist(),
                "over_10mm": int((values > 10).sum()),
                "over_30mm": int((values > 30).sum()),
            }
    a.out.write_text(
        json.dumps({"summary": summary, "branches": rows}, indent=2, allow_nan=False)
        + "\n"
    )
    print(summary)


if __name__ == "__main__":
    main()
