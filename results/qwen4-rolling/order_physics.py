"""Two-tick physics forks at each actual p2 update. No new policy calls.

Each fork starts at the original takeover, plays the identical prefix, then a
pair of commands computed with one counterfactual visual input. The first command
cannot affect the pose input used for the second one under this scheduler.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from order_readout import CONDITIONS, records
from world import initialize, make_env, state


def replay(env, initial, history, prefix, alternative, reference, forward):
    env.seed(2026)
    env.reset()
    initialize(env, initial, history)
    sim = [env.get_sim_state().copy()]
    for u in prefix:
        env.step(u.copy())
        sim.append(env.get_sim_state().copy())
    pose = []
    for u in alternative:
        obs, *_ = env.step(u.astype(float).copy())
        pose.append(state(obs)[:3].copy())
        if forward:
            sim.append(env.get_sim_state().copy())
    diff = float(np.max(np.abs(np.array(sim) - reference[: len(sim)])))
    assert diff <= 1e-8, diff
    return np.array(pose), diff


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--commands", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists()
    env = task = None
    rows = []
    try:
        with np.load(a.commands, allow_pickle=False) as source:
            for item, r in records(a):
                if item["task"] != task:
                    if env is not None:
                        env.close()
                        env = None
                    task = item["task"]
                    env = make_env(task, 10, False)
                src = a.data / item["folder"]
                with np.load(src / "physics" / (item["key"] + "_physics.npz")) as z:
                    initial = z["sim"][-1].copy()
                    history = z["pre_actions"][-10:].copy()
                with np.load(src / "targets" / (item["key"] + ".npz")) as z:
                    expert = z["paths"][r["branch"], :, :3].astype(np.float64)
                with np.load(a.run / (r["label"] + ".npz")) as z:
                    reference = z["motion"][::5]
                    poses = z["poses"]
                actions = np.array([s["action"] for s in r["steps"]])
                for j in (4, 6, 8):
                    key = r["label"] + "_" + str(j)
                    if key not in source:
                        assert r["compute"][j]["version"] != j - 2
                        continue
                    assert r["compute"][j]["version"] == j - 2
                    alt = source[key]
                    assert alt.shape == (6, 2, 7)
                    assert np.array_equal(
                        alt[2], actions[j : j + 2]
                    ) and np.array_equal(alt[2], alt[4])
                    moved = {}
                    errors = []
                    for u, name in zip(alt, CONDITIONS, strict=True):
                        if name == "repeat":
                            continue
                        moved[name], err = replay(
                            env,
                            initial,
                            history,
                            actions[:j],
                            u,
                            reference,
                            name == "forward",
                        )
                        errors.append(err)
                    assert np.allclose(
                        moved["forward"], poses[j + 1 : j + 3, :3], atol=1e-8, rtol=0
                    )

                    def mm(diff):
                        return np.round(
                            1000 * np.linalg.norm(diff, axis=-1), 8
                        ).tolist()

                    rows.append(
                        {
                            "index": r["index"],
                            "branch": r["branch"],
                            "command": j,
                            "max_state_error": max(errors),
                            "error_mm": {
                                k: mm(v - expert[j + 1 : j + 3])
                                for k, v in moved.items()
                            },
                            "separation_mm": {
                                k: mm(v - moved["forward"])
                                for k, v in moved.items()
                                if k != "forward"
                            },
                            "static_mm": mm(moved["prior"] - moved["current"]),
                        }
                    )
                print(r["label"], len(rows), flush=True)
            assert 0 < len(rows) == len(source.files) <= 144
    finally:
        if env is not None:
            env.close()
    a.out.write_text(
        "".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows
        )
    )


if __name__ == "__main__":
    main()
