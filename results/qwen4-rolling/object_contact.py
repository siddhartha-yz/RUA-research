"""Post-hoc check for moving a different object. No contact is made available to the controller."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from reaction_measure import ALL
from tail_goals import BOOK, BOWL, RULES, evaluate, finger_contact, restore, touches
from tail_measure import PLAN_SHA
from world import make_env

CASES = (3, 7, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23)


ORIGINAL = {
    3: BOOK,
    7: BOWL,
    12: "salad_dressing_1",
    13: "salad_dressing_1",
    14: "bbq_sauce_1",
    16: "milk_1",
    17: "milk_1",
    18: BOWL,
    19: BOWL,
    21: BOWL,
    22: BOWL,
    23: BOWL,
}


def read(a):
    assert hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
    plan = json.loads(a.plan.read_text())
    out = []
    for i in CASES:
        env = make_env(plan[i]["task"], 10, False)
        try:
            obj = RULES[i][0]
            q = free_joints(env)[obj + "_joint0"]
            prev = ORIGINAL[i]
            assert prev != obj and prev + "_joint0" in free_joints(env)
            paths = {name: a.folder / f"{i:03d}_{name}.npz" for name in sorted(ALL)}
            paths.update(
                live_keep=a.live / f"{i:03d}_full_0.npz",
                live_change=a.live / f"{i:03d}_full_1.npz",
                replay=a.replay / f"{i:03d}_replay_1.npz",
            )
            start = None
            for name, file in paths.items():
                with np.load(file, allow_pickle=False) as z:
                    states = z["motion"]
                    poses = z["poses"]
                    assert len(poses) * 5 == len(states) + 4
                    assert np.isclose(z["dt"], 0.02) and (len(states) - 1) % 5 == 0
                if start is None:
                    start = states[0]
                assert np.allclose(start, states[0], atol=1e-9, rtol=0)
                label = evaluate(env, i, states[::5])
                hit, old_hand, bump = [], [], []
                for j, s in enumerate(states):
                    restore(env, s)
                    near = touches(env, obj)
                    if finger_contact(touches(env, prev)):
                        old_hand.append(j)
                    if prev + "_main" in near:
                        bump.append(j)
                    if finger_contact(near):
                        hit.append(j)
                xyz = states[:, q]
                gap = (poses[:, :3] - xyz[0]) * 1000
                dist = np.linalg.norm(gap, axis=1)
                assert np.isfinite(dist).all()
                closest = int(dist.argmin())
                out.append(
                    {
                        "index": i,
                        "name": name,
                        "n": len(states),
                        "hand_count": len(hit),
                        "hand_start_mm": round(float(dist[0]), 3),
                        "hand_min_mm": round(float(dist[closest]), 3),
                        "hand_min_tick": closest,
                        "hand_end_mm": round(float(dist[-1]), 3),
                        "first_hand_ms": hit[0] * 20 if hit else None,
                        "last_hand_ms": hit[-1] * 20 if hit else None,
                        "old_first_hand_ms": 20 * old_hand[0] if old_hand else None,
                        "old_last_hand_ms": 20 * old_hand[-1] if old_hand else None,
                        "first_object_contact_ms": 20 * bump[0] if bump else None,
                        "peak_lift_mm": round(
                            float(np.max(xyz[:, 2] - xyz[0, 2]) * 1000), 3
                        ),
                        "max_motion_mm": round(
                            float(np.linalg.norm(xyz - xyz[0], axis=1).max() * 1000), 3
                        ),
                        "old": label["native"],
                        "new": label["new"],
                    }
                )
            print("OBJECT", i, len(paths), flush=True)
        finally:
            env.close()
    a.out.write_text(json.dumps(out, sort_keys=True, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "folder": "reaction",
        "live": "live_tail",
        "replay": "replay_tail",
        "plan": "plan.json",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--out", type=Path, required=True)
    read(p.parse_args())
