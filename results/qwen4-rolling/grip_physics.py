"""Check physical states only after the episode. None of these fields reach the controller."""

import argparse
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from tail_goals import evaluate, finger_contact, restore, touches
from world import make_env


def check(env, d, render):
    completed = json.loads((d / "complete.json").read_text())
    with np.load(d / "sim.npz", allow_pickle=False) as z:
        motion = z["motion"]
        assert len(motion) == 651 and abs(float(z["dt"]) - 0.02) < 1e-8
    with np.load(d / "policy.npz", allow_pickle=False) as z:
        commands = z["actions"]
        times = z["ticks"]
        end = int(z["finish"])
        pred = z["predictions"]
        elapsed = end - times[0, 0]
        read = (times[:, 1] - times[:, 0]) * 1e-6
        latency = (times[:, 2] - times[:, 0]) * 1e-6
        wall = (times - times[0, 0]) * 1e-6
    assert len(times) == 130 and np.all(np.diff(np.r_[times.flatten(), end]) >= 0)
    assert abs(elapsed * 1e-9 - completed["seconds"]) < 1e-5
    status = evaluate(env, 16, motion[::5])
    milk = "milk_1"
    cheese = "cream_cheese_1"
    joints = free_joints(env)
    q1 = joints[milk + "_joint0"]
    q2 = joints[cheese + "_joint0"]
    frames = []
    out = d / "film"
    if render:
        from PIL import Image

        out.mkdir(exist_ok=True)
    for j, s in enumerate(motion):
        restore(env, s)
        near = touches(env, milk)
        second = touches(env, cheese)
        frames.append(
            [
                bool(finger_contact(near)),
                bool(finger_contact(second)),
                bool("floor" in near),
                bool("basket_1_main" in near),
                bool(env.env._eval_predicate(["in", milk, "basket_1_contain_region"])),
                bool("basket_1_main" in second),
            ]
        )
        if render and j % 5 == 0:
            img = env.sim.render(width=544, height=544, camera_name="agentview")
            Image.fromarray(img[::-1].copy()).save(
                out / f"{j // 5:03d}.jpg", quality=94, subsampling=0
            )
    if render:
        (out / "index.json").write_text(
            json.dumps(
                {
                    "wall_ms": wall.round(4).tolist(),
                    "end_ms": float(elapsed * 1e-6),
                    "status": frames[::5],
                    "grip": np.sign(commands[:, 6]).astype(int).tolist(),
                    "pred": np.sign(pred[:, 6]).astype(int).tolist(),
                },
                allow_nan=False,
            )
        )

    def edges(field):
        hit = [20 * i for i, r in enumerate(frames) if r[field]]
        return [hit[0], hit[-1]] if hit else [None, None]

    def dist(z):
        return np.round(np.quantile(z, [0.50, 0.95, 0.99]), 4).tolist()

    endpos = motion[-1, q1]
    fn = frames[-21::5]
    assert len(fn) == 5
    result = {
        **completed,
        "first_requested": next((i for i, row in enumerate(pred) if row[6] < 0), None),
        "milk_touch_ms": edges(0),
        "cheese_touch_ms": edges(1),
        "floor_ms": edges(2),
        "basket_ms": edges(3),
        "milk_inside_samples": sum(f[4] for f in fn),
        "milk_floor_samples": sum(f[2] for f in fn),
        "milk_free": all(not f[0] for f in fn),
        "milk_horizontal_mm": round(
            1000 * float(np.linalg.norm(endpos[:2] - motion[0, q1][:2])), 2
        ),
        "milk_final_drift_mm": round(
            1000 * float(np.linalg.norm(motion[-21::5, q1] - endpos, axis=1).max()), 2
        ),
        "cheese_max_lift_mm": round(
            1000 * float(motion[:, q2][:, 2].max() - motion[0, q2][2]), 2
        ),
        "grip_override_count": int(
            (np.sign(commands[:, 6]) != np.sign(pred[:, 6])).sum()
        ),
        "obs_to_ready_ms": dist(read),
        "obs_to_send_ms": dist(latency),
        "assessment": status,
    }
    print(
        d.name,
        result["first_open"],
        edges(0),
        edges(1),
        result["milk_inside_samples"],
        result["milk_floor_samples"],
        status["new"],
        flush=True,
    )
    return result, motion[0]


def run(a):
    env = make_env("libero_object/t07", 10, render=a.render)
    initial = None
    rows = []
    try:
        for d in sorted(a.dest.iterdir()):
            if not (d / "complete.json").exists() or a.names and d.name not in a.names:
                continue
            row, start = check(env, d, a.render)
            if initial is None:
                initial = start
            assert np.array_equal(initial, start)
            rows.append(row)
        assert rows
    finally:
        env.close()
    with a.out.open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--render", action="store_true")
    p.add_argument("--names", nargs="*")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
