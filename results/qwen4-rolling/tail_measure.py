"""Measure simulation, native task and new physical conditions on saved states.

Run with the LIBERO interpreter. No control process or model is consulted.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from contact import free_joints
from tail_goals import RULES, bowl_events, evaluate
from world import make_env

PLAN_SHA = "598ce79561cd77fc239ed11b9a7261fe06eba6da13bf321d02734923347a71aa"


def position_errors(env, i, sim, ref, pose, expected):
    assert sim.shape == ref.shape and pose.shape == expected.shape
    assert np.allclose(sim[0], ref[0], atol=1e-9, rtol=0)
    joints = free_joints(env)
    q = joints[RULES[i][0] + "_joint0"]
    eef = np.linalg.norm(pose[:, :3] - expected[:, :3], axis=-1)
    obj = np.max(
        [np.linalg.norm(sim[:, j] - ref[:, j], axis=-1) for j in joints.values()],
        axis=0,
    )
    target = np.linalg.norm(sim[:, q] - ref[:, q], axis=-1)
    out = {}
    for label, v in [
        ("eef", eef),
        ("all_objects_max", obj),
        ("switch_subject", target),
    ]:
        assert np.isfinite(v).all()
        for name, measure in [
            ("last", v[-1]),
            ("mean", v[1:].mean()),
            ("first_second", v[10]),
            ("peak", v.max()),
        ]:
            out[f"{label}_{name}_mm"] = round(float(measure) * 1000, 5)
    return out


def assess(env, i, b, arm, a, it, log):
    with np.load(
        a.pack / it["folder"] / "rollouts" / (it["key"] + f"_{b}.npz"),
        allow_pickle=False,
    ) as z:
        n = len(z["a"])
        expected = z["state"][1:]
        commands = z["past"][1:]
    with np.load(a.reference / f"{i:03d}_{b}.npz", allow_pickle=False) as z:
        ref = z["sim"]
    assert len(ref) == len(expected) == n + 1
    if arm == "recording":
        track = motion = ref
        pose = expected
        dt = 0.1
    else:
        name = f"{i:03d}_{arm}_{b}"
        if arm == "replay":
            folder = a.replay
        else:
            folder = a.live
            rec = log[name]
            assert rec["physics_steps"] == 50 * n and len(rec["steps"]) == n
            commands = np.array([r["action"] for r in rec["steps"]])
        with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
            motion = z["motion"]
            pose = z["poses"]
            dt = float(z["dt"])
        assert len(motion) == n * 5 + 1 and np.isclose(dt, 0.02)
        if arm != "replay":
            assert np.array_equal(
                np.array([r["position"] for r in rec["steps"]]), pose[1:, :3]
            )
        track = motion[::5]
    out = {"index": i, "arm": arm, "branch": b, "ticks": n}
    out.update(position_errors(env, i, track, ref, pose, expected))
    out.update(evaluate(env, i, track))
    if i < 3:
        out["bowl"] = bowl_events(env, motion, commands, dt)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "pack": "pack",
        "plan": "plan.json",
        "reference": "reference_tail",
        "replay": "replay_tail",
        "live": "live_tail",
        "out": "tail_measures.json",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    ap.add_argument("--mode", choices=["references", "live", "both"], default="both")
    ap.add_argument("--limit", type=int, default=24)
    a = ap.parse_args()
    assert (
        hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
        and 0 < a.limit <= 24
        and len(RULES) == 24
    )
    arms = [] if a.mode == "live" else ["recording", "replay"]
    log = {}
    if a.mode != "references":
        settings = json.loads((a.live / "settings.json").read_text())
        assert settings["plan_sha256"] == PLAN_SHA
        arms.extend(settings["arms"])
        for line in (a.live / "live.jsonl").read_text().splitlines():
            if not line.endswith("}"):
                continue
            rec = json.loads(line)
            assert rec["label"] not in log
            log[rec["label"]] = rec
        if a.limit == 24:
            assert len(log) == settings["trajectories"]
    result = []
    env = task = None
    try:
        for i, it in enumerate(json.loads(a.plan.read_text())[: a.limit]):
            if task != it["task"]:
                if env is not None:
                    env.close()
                    env = None
                task = it["task"]
                env = make_env(task, 10, False)
            if a.mode != "live":
                with np.load(a.reference / f"{i:03d}_1.npz") as z:
                    static = np.repeat(z["sim"][:1], 5, axis=0)
                result.append(
                    {"index": i, "arm": "initial", **evaluate(env, i, static)}
                )
            for arm in arms:
                for b in [0, 1]:
                    x = assess(env, i, b, arm, a, it, log)
                    result.append(x)
                print(
                    "scored",
                    i,
                    arm,
                    "original",
                    result[-2]["native"],
                    "new",
                    result[-1]["new"],
                    flush=True,
                )
    finally:
        if env is not None:
            env.close()
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
