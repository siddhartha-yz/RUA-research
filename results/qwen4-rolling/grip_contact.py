"""Replay the one short-then episode with contact, and its no-second-goal control."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from contact import free_joints
from grip_grid import read
from tail_goals import finger_contact, restore, touches
from world import make_env


def render(env, base, arm, entry, dest):
    with np.load(base / "sim.npz", allow_pickle=False) as z:
        path = z["motion"]
        assert np.isclose(z["dt"], 0.02) and len(path) == 301
    with np.load(base / "policy.npz", allow_pickle=False) as z:
        assert np.array_equal(z["actions"], z["predictions"])
        start = z["ticks"][0, 0]
        times = np.r_[z["ticks"][:, 0], z["finish"]]
        assert np.all(np.diff(times) > 0) and len(times) == 61
        first_open = int(np.flatnonzero(z["actions"][:, 6] < 0)[0])
    target = "tomato_sauce_1"
    root = dest / arm
    root.mkdir()
    q = free_joints(env)[target + "_joint0"]
    states = []
    for j, p in enumerate(path):
        restore(env, p)
        hand = bool(finger_contact(touches(env, "butter_1")))
        n = touches(env, target)
        near = bool(finger_contact(n))
        states.append(
            [hand, near, "floor" in n, round(1000 * float(p[q][2] - path[0, q][2]), 3)]
        )
        if j % 5 == 0:
            for k, name in enumerate(("agentview", "robot0_eye_in_hand")):
                img = env.sim.render(width=512, height=512, camera_name=name)
                Image.fromarray(img[::-1].copy()).save(
                    root / f"{j // 5:03d}_{k}.jpg", quality=95, subsampling=0
                )
    hit = next(i for i, v in enumerate(states) if v[1])
    assert hit * 20 == entry["first_ms"] and states[hit][0]
    assert sum(v[1] for v in states) == entry["count"]
    assert all(v[2] for v in states) and not entry["in_basket"]
    assert abs(max(v[3] for v in states) - entry["peak_mm"]) < 0.002
    return {
        "arm": arm,
        "times": ((times - start) * 1e-6).round(4).tolist(),
        "first_open": first_open,
        "states": states,
        "first_hit": hit * 20,
    }


def main(a):
    data = read(a.step / "target_full.json")
    hits = [int(k) for k, v in data.items() if v["entries"]["shortthen"]["count"]]
    assert hits == [27]
    d = data["27"]
    row = read(a.inp / "pairs.json")[27]
    assert row["object"] == "butter_1" and d["target"] == "tomato_sauce_1"
    a.dest.mkdir(exist_ok=False)
    env = make_env(row["task"], 10, True)
    try:
        clips = [
            render(env, a.step / group / "027" / arm, arm, d["entries"][arm], a.dest)
            for group, arm in (("uniform", "compact"), ("variant", "shortthen"))
        ]
    finally:
        env.close()
    with (a.dest / "index.json").open("x") as f:
        json.dump(clips, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for tag in ["inp", "step", "dest"]:
        p.add_argument("--" + tag, required=True, type=Path)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
