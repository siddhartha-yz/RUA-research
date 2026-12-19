"""Re-render the held-out bowl trajectory at 25 fps without modifying any pose.

Use the same LIBERO assets, a separate offline renderer and an output directory
outside the repository. Frames, logs and actions are private.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from contact import free_joints
from tail_goals import BOWL, DRAWER, finger_contact, restore, touches
from world import make_env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--index", type=int, choices=[0, 1, 2], default=2)
    p.add_argument("--pack", type=Path, default=Path("pack"))
    p.add_argument("--live", type=Path, default=Path("live_tail"))
    p.add_argument("--replay", type=Path, default=Path("replay_tail"))
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    i = a.index
    it = json.loads(a.plan.read_text())[i]
    assert it["task"] == "libero_10/t03"
    data = {
        r["arm"]: r
        for s in (a.live / "live.jsonl").read_text().splitlines()
        if s.endswith("}") and (r := json.loads(s))["index"] == i and r["branch"] == 1
    }
    a.dest.mkdir(parents=True, exist_ok=False)
    env = make_env(it["task"], 10, True)
    out = {"index": i, "fps": 25, "runs": {}}
    try:
        q = free_joints(env)[BOWL + "_joint0"]
        with np.load(a.pack / it["folder"] / "rollouts" / (it["key"] + "_1.npz")) as z:
            reference = z["past"][1:, 6]
        length = len(reference)
        out["ticks"] = length
        grid = np.arange(0, 100 * length + 1, 40)
        assert grid[-1] == 100 * length
        for arm in ("replay", "early", "full"):
            directory = a.replay if arm == "replay" else a.live
            name = f"{i:03d}_{arm}_1"
            with np.load(directory / (name + ".npz")) as z:
                motion = z["motion"]
                assert len(motion) == 5 * length + 1 and np.isclose(z["dt"], 0.02)
            if arm == "replay":
                times = np.arange(length) * 100
                cmd = reference
                wall = length * 100
            else:
                row = data[arm]
                times = np.array([s["applied"] for s in row["steps"]])
                cmd = np.array([s["action"][6] for s in row["steps"]])
                wall = row["elapsed_ms"]
                assert abs(wall - length * 100) < 20 and np.all(np.diff(times) > 0)
            assert len(cmd) == length
            # Map each tick to its measured wall-clock interval. Display the
            # closest recorded 20-ms subsample. Neither pauses nor poses are added.
            knots = np.r_[times, wall]
            indices = np.rint(np.interp(grid, knots, np.arange(length + 1) * 5)).astype(
                int
            )
            assert indices[0] == 0 and indices[-1] == len(motion) - 1
            folder = a.dest / arm
            folder.mkdir()
            events = []
            for j, (ms, h) in enumerate(zip(grid, indices, strict=True)):
                s = motion[h]
                restore(env, s)
                near = touches(env, BOWL)
                slot = np.searchsorted(times, ms, side="right") - 1
                events.append(
                    {
                        "ms": int(ms),
                        "z": round(float(s[q][2]) * 1000, 2),
                        "command": int(np.sign(cmd[slot])) if slot >= 0 else None,
                        "grip": finger_contact(near),
                        "table": "table" in near,
                        "cabinet": any("cabinet" in b for b in near),
                        "open": bool(env.env._eval_predicate(["open", DRAWER])),
                    }
                )
                image = env.sim.render(width=584, height=584, camera_name="agentview")
                Image.fromarray(image[::-1]).save(
                    folder / f"{j:04d}.jpg", quality=95, subsampling=0
                )
            out["runs"][arm] = {"wall_ms": float(wall), "frames": events}
            print("rendered", arm, len(events), flush=True)
    finally:
        env.close()
    (a.dest / "film.json").write_text(json.dumps(out, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
