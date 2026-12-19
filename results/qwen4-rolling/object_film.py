"""Render a retrospective comparison of case 16, with frame-aligned contacts."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from contact import free_joints
from tail_goals import RULES, evaluate, finger_contact, restore, touches
from world import make_env


def render(a):
    task = json.loads(a.plan.read_text())[16]["task"]
    cream = RULES[16][0]
    milk = "milk_1"
    assert cream == "cream_cheese_1"
    records = {
        r["name"]: r for r in json.loads(a.events.read_text()) if r["index"] == 16
    }
    a.out.mkdir(exist_ok=False, parents=True)
    env = make_env(task, 10, True)
    try:
        q = free_joints(env)[cream + "_joint0"]
        initial = None
        for name in ("replay", "now", "redo_now"):
            src = (
                a.replay / "016_replay_1.npz"
                if name == "replay"
                else a.folder / f"016_{name}.npz"
            )
            folder = a.out / name
            folder.mkdir()
            with np.load(src, allow_pickle=False) as z:
                motion = z["motion"]
                assert len(motion) == 651 and np.isclose(z["dt"], 0.02)
            if initial is None:
                initial = motion[0]
            assert np.allclose(motion[0], initial, atol=1e-9, rtol=0)
            m = evaluate(env, 16, motion[::5])
            record = records[name]
            assert record["old"] == m["native"] and record["new"] == m["new"]
            frames = []
            for j, s in enumerate(motion):
                restore(env, s)
                frames.append(
                    {
                        "ms": 20 * j,
                        "milk": finger_contact(touches(env, milk)),
                        "cream": finger_contact(touches(env, cream)),
                        "height": round(float(s[q][2] - initial[q][2]) * 1000, 2),
                    }
                )
                if j % 2:
                    continue
                image = env.sim.render(width=540, height=540, camera_name="agentview")
                Image.fromarray(image[::-1]).save(
                    folder / f"{j // 2:04d}.jpg", quality=94, subsampling=0
                )
            for target, prefix in (("milk", "old_"), ("cream", "")):
                t = [u["ms"] for u in frames if u[target]]
                assert min(t, default=None) == record[prefix + "first_hand_ms"]
                assert max(t, default=None) == record[prefix + "last_hand_ms"]
            (folder / "info.json").write_text(json.dumps(frames[::2], allow_nan=False))
            print("DONE", name, len(frames[::2]), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("reaction"))
    p.add_argument("--replay", type=Path, default=Path("replay_tail"))
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--events", type=Path, default=Path("object_events.json"))
    p.add_argument("--out", type=Path, required=True)
    render(p.parse_args())
