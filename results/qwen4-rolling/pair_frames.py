"""Replay recorded 5 Hz paired-input controls to reconstruct the three adjacent
camera pairs actually offered in each one-second window. No new policy calls.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from world import initialize, make_env, views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("plan.json"))
    parser.add_argument("--data", type=Path, default=Path("prepared"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    records = [
        r
        for r in map(json.loads, (args.run / "live.jsonl").read_text().splitlines())
        if r["paired"] and r["stride"] == 2
    ]
    records.sort(key=lambda r: (r["index"], r["branch"]))
    assert [(r["index"], r["branch"]) for r in records] == [
        (idx, b) for idx in range(len(plan)) for b in (0, 1)
    ]
    args.images.mkdir(parents=True, exist_ok=False)
    env = None
    task = None
    try:
        for r in records:
            i, b = r["index"], r["branch"]
            label = f"{i:03d}_p2_{b}"
            assert label == r["label"] and len(r["steps"]) == 10
            assert [f["frame"] for f in r["frames"]] == [0, 2, 4, 6]
            item = plan[i]
            if item["task"] != task:
                if env is not None:
                    env.close()
                    env = None
                task = item["task"]
                env = make_env(task, 10, render=True)
            env.seed(2026)
            env.reset()
            with np.load(
                args.data / item["folder"] / "physics" / (item["key"] + "_physics.npz")
            ) as z:
                obs = initialize(
                    env, z["sim"][-1].copy(), z["pre_actions"][-10:].copy()
                )
            with np.load(args.run / (label + ".npz"), allow_pickle=False) as z:
                assert len(z["motion"]) == 51 and np.isclose(z["dt"], 0.02)
                reference = z["motion"][::5].copy()
            first = views(obs)[::-1].copy()
            states = [env.get_sim_state().copy()]
            frames = []
            for j, step in enumerate(r["steps"]):
                assert step["tick"] == j and not step["missed"]
                if j in (1, 2, 3, 4, 5, 6):
                    frames.append(views(obs)[::-1].copy())
                obs, *_ = env.step(np.array(step["action"], dtype=np.float64))
                states.append(env.get_sim_state().copy())
            delta = float(np.max(np.abs(reference - np.array(states))))
            assert delta <= 1e-8, (label, delta)
            rgb = np.asarray(frames, dtype=np.uint8)
            assert rgb.shape == (6, 200, 400, 3)
            np.savez_compressed(
                args.images / (label + ".npz"),
                rgb=rgb,
                first=first,
                max_state_error=delta,
            )
            print(label, delta, flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
