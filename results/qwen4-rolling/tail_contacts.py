"""Post-hoc review of apparent successes, using contact sampled every 20 ms.

This measures separation from the gripper. A distance is not a drop detector.
Offline film rendering is optional and never feeds back into the online model.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from tail_goals import RULES, finger_contact, restore, touches
from tail_measure import PLAN_SHA
from world import make_env


def inspection_camera(env):
    # For reviewing the fall behind the cabinet only. Never attached to a policy.
    m = env.sim.model
    i = m.camera_name2id("agentview")
    eye = np.array([0.18, 0.84, 1.53])
    aim = np.array([-0.06, 0.0, 1.08])
    z = eye - aim
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z], axis=1)
    w = np.sqrt(1 + np.trace(rot)) / 2
    xyz = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]
    ) / (4 * w)
    assert np.isclose(w * w + xyz @ xyz, 1)
    m.cam_pos[i] = eye
    m.cam_quat[i] = np.r_[w, xyz]
    m.cam_fovy[i] = 43


def butter_camera(env):
    # Offline inspection of the original and redirected butter branches. Never attached to a policy.
    m = env.sim.model
    i = m.camera_name2id("agentview")
    eye = np.array([0.76, -0.245, 0.59])
    aim = np.array([-0.01, 0.135, 0.14])
    z = eye - aim
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z], axis=1)
    w = np.sqrt(1 + np.trace(rot)) / 2
    xyz = np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]
    ) / (4 * w)
    assert np.isclose(w * w + xyz @ xyz, 1)
    m.cam_pos[i] = eye
    m.cam_quat[i] = np.r_[w, xyz]
    m.cam_fovy[i] = 44


def inspect(env, i, motion, render=None):
    obj, support, *_ = RULES[i]
    q = free_joints(env)[obj + "_joint0"]
    events = []
    grip = []
    touch = []
    for j, s in enumerate(motion):
        restore(env, s)
        near = touches(env, obj)
        if finger_contact(near):
            grip.append(j)
        if support in near:
            touch.append(j)
        if render is not None and j % 2 == 0:
            from PIL import Image

            frame = env.sim.render(width=612, height=612, camera_name="agentview")
            Image.fromarray(frame[::-1]).save(
                render / f"{j // 2:04d}.jpg", quality=94, subsampling=0
            )
            events.append(
                {
                    "t": j * 20,
                    "grip": finger_contact(near),
                    "support": support in near,
                    "z_relative_final_mm": round(
                        float(s[q][2] - motion[-1, q][2]) * 1000, 2
                    ),
                }
            )
    k = grip[-1] if grip else None
    after = next((t for t in touch if k is not None and t >= k), None)
    result = {
        "hand_at_start": 0 in grip,
        "hand_at_end": len(motion) - 1 in grip,
        "last_hand_ms": k * 20 if grip else None,
        "first_support_ms": touch[0] * 20 if touch else None,
        "support_at_last_hand": k in touch if grip else None,
        "next_support_ms": after * 20 if after is not None else None,
        "above_rest_at_last_hand_mm": round(
            float(motion[k, q][2] - motion[-1, q][2]) * 1000, 2
        )
        if grip
        else None,
        "xy_to_rest_at_last_hand_mm": round(
            float(np.linalg.norm(motion[k, q][:2] - motion[-1, q][:2])) * 1000, 2
        )
        if grip
        else None,
    }
    if render is not None:
        result["frames"] = events
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "plan": "plan.json",
        "live": "live_tail",
        "replay": "replay_tail",
        "measures": "live_measures.json",
        "out": "tail_contacts.json",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--film", type=Path)
    p.add_argument(
        "--butter", action="store_true", help="Render the third case separately"
    )
    a = p.parse_args()
    assert hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
    plan = json.loads(a.plan.read_text())
    filming = a.film is not None
    if filming:
        a.film.mkdir(parents=True, exist_ok=False)
        jobs = [(i, arm, b) for i, arm in [(4, "full"), (8, "early")] for b in (0, 1)]
        if a.butter:
            jobs = [(15, "full", b) for b in (0, 1)]
        logs = {
            r["label"]: r
            for s in (a.live / "live.jsonl").read_text().splitlines()
            if s.endswith("}") and (r := json.loads(s))["index"] in (4, 8, 15)
        }
    else:
        jobs = [
            (r["index"], r["arm"], r["branch"])
            for r in json.loads(a.measures.read_text())
            if r["new"]
        ]
        jobs = sorted(jobs + [(i, "replay", 1) for i in {j[0] for j in jobs}])
    result = []
    env = task = None
    try:
        for i, arm, b in jobs:
            if plan[i]["task"] != task:
                if env is not None:
                    env.close()
                    env = None
                task = plan[i]["task"]
                env = make_env(task, 10, filming)
                if filming and i == 8:
                    inspection_camera(env)
                if filming and i == 15:
                    butter_camera(env)
            label = f"{i:03d}_{arm}_{b}"
            folder = a.live if arm != "replay" else a.replay
            with np.load(folder / (label + ".npz")) as z:
                motion = z["motion"]
                assert np.isclose(z["dt"], 0.02)
            pic = None
            row = {"index": i, "branch": b, "arm": arm}
            if filming:
                log = logs[label]
                row["wall_ms"] = log["elapsed_ms"]
                row["max_schedule_delta_ms"] = max(
                    abs(v["applied"] - 100 * v["tick"]) for v in log["steps"]
                )
                pic = a.film / label
                pic.mkdir()
            row.update(inspect(env, i, motion, pic))
            result.append(row)
            print("reviewed", label, row["above_rest_at_last_hand_mm"], flush=True)
    finally:
        if env is not None:
            env.close()
    dest = a.film / "contacts.json" if filming else a.out
    with dest.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
