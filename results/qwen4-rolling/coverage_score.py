"""Offline physics replay and scoring, entirely separate from the live controller."""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from grip_later import score_one


def evaluate(env, row, folder, arm, pair, forced=0):
    from contact import free_joints
    from tail_replay import replay

    demo = arm.startswith("demo")
    change = arm.endswith("go")
    assert change or arm.endswith("stay")
    b = int(change)
    commands = pair[f"a{b}"]
    if demo:
        n = len(commands)
        folder.mkdir(exist_ok=True, parents=True)
        if not (folder / "sim.npz").exists():
            replay(
                env, pair["sim"][-1], pair["pre"][-10:], commands, folder / "sim.npz"
            )
    else:
        meta = read(folder / "complete.json")
        assert meta["n"] == (140 if change else 60)
        n = meta["n"]
    r = score_one(env, row, row["target"], folder, n, demonstration=True)
    with np.load(folder / "sim.npz", allow_pickle=False) as f:
        poses, traj = f["poses"], f["motion"]
        assert np.allclose(traj[0], pair["sim"][-1], rtol=0, atol=1e-9)
        assert poses.shape == (n + 1, 9)
    err = (
        np.linalg.norm(
            poses[: min(n, len(commands)) + 1, :3] - pair[f"s{b}"][: n + 1, :3], axis=1
        )
        * 1000
    )
    r.update(
        peak_hand_error_mm=round(float(err.max()), 5),
        error_at_1s_mm=round(float(err[10]), 4),
    )
    loc = free_joints(env)[row["target"] + "_joint0"]
    if forced:
        from coverage_handoff import cutoffs
        from tail_goals import finger_contact, restore, touches

        (stage,) = (s for s in ("carry", "drop", "reach") if arm.endswith(s + "go"))
        assert forced == cutoffs(pair)[stage]
        restore(env, traj[forced * 5])
        c0, c1 = [touches(env, row[k]) for k in ("object", "target")]
        r["handoff"] = {
            "first_held": bool(finger_contact(c0)),
            "first_floor": "floor" in c0,
            "second_held": bool(finger_contact(c1)),
            "second_floor": "floor" in c1,
            "self_contact": any(t > forced * 100 for t in r["contact_ms"]),
            "self_lift": any(t > forced * 100 for t in r["contact_off_floor_ms"]),
        }
    dest = traj[::5, loc][:, :3]
    diff = (poses[:, :3] - dest) * 1000
    near = int(np.argmin(np.linalg.norm(diff, axis=1)))
    r.update(
        closest_mm=round(float(np.linalg.norm(diff[near])), 4),
        when_nearest_ms=near * 100,
    )
    if not demo:
        with np.load(folder / "policy.npz", allow_pickle=False) as p:
            assert np.array_equal(p["states"], poses[:-1])
            assert np.array_equal(p["actions"][forced:], p["predictions"][forced:])
            if forced:
                assistance = read(folder / "forced.json")
                if "partial" in assistance:
                    from coverage_reach import verify_commands

                    assert (stage, forced) == ("reach", assistance["steps"])
                    assert assistance["full_steps"] == cutoffs(pair)["drop"]
                    verify_commands(p, assistance, commands)
                    r["partial"] = assistance["partial"]
                    r["full_steps"] = assistance["full_steps"]
                else:
                    assert np.array_equal(p["actions"][:forced], commands[:forced])
                r["forced"] = forced
                r["forced_error_mm"] = round(
                    float(err[: assistance.get("full_steps", forced) + 1].max()), 6
                )
            assert np.isfinite(p["actions"]).all()
            times = p["ticks"]
            assert times.shape == (n, 3) and (np.diff(times.ravel()) > 0).all()
            r["wall_seconds"] = (int(p["finish"]) - int(times[0, 0])) * 1e-9
            assert abs(r["wall_seconds"] - meta["seconds"]) < 1e-6
            cmd = p["actions"]
            r["switches"] = (
                np.flatnonzero(
                    np.sign(np.diff(np.concatenate(([1], np.sign(cmd[:, 6]))))) != 0
                )
            ).tolist()
    r["success"] = (
        r["first"]["outcome"] == "out" and r["second"]["outcome"] == "in"
        if change
        else r["first"]["outcome"] == "in"
    )
    return r


def main(a):
    from world import make_env

    env = task = None
    try:
        for row in sorted(
            read(a.inp / "pairs.json"), key=lambda r: (r["task"], r["i"])
        ):
            i = row["i"]
            base = a.runs / f"{i:03d}"
            arms = (
                ["demogo", "demostay"]
                if a.demo
                else [f.parent.name for f in sorted(base.glob("*/complete.json"))]
            )
            for arm in arms:
                folder = base / arm
                out = a.out / f"{i:03d}_{arm}.json"
                if out.exists():
                    continue
                if task != row["task"]:
                    if env is not None:
                        env.close()
                    task = row["task"]
                    env = make_env(task, 10, False)
                forced_file = folder / "forced.json"
                forced = read(forced_file)["steps"] if forced_file.is_file() else 0
                with np.load(a.inp / "pairs" / f"{i:03d}.npz", allow_pickle=False) as f:
                    r = evaluate(env, row, folder, arm, f, forced=forced)
                a.out.mkdir(exist_ok=True, parents=True)
                tmp = out.with_suffix(".tmp")
                save(tmp, r)
                tmp.rename(out)
                print(
                    i,
                    arm,
                    r["first"]["outcome"],
                    r["second"]["outcome"],
                    len(r["contact_ms"]),
                    len(r["contact_off_floor_ms"]),
                    r["peak_hand_error_mm"],
                    flush=True,
                )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "runs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--demo", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
