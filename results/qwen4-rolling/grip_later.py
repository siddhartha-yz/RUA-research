"""Post-run checks at 6 and 14 simulated seconds. Nothing here controls the robot."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

ARMS = ("baseline", "shortthen")
SNAPS = (60, 139)


def read(f):
    return json.loads(f.read_text())


def rows(a):
    selected = [
        r
        for r in read(a.inp / "pairs.json")
        if r["suite"] == "libero_object"
        and re.search(r"\b(back|return)\b", r["new"], re.IGNORECASE)
    ]
    assert len(selected) == 13
    return sorted(selected, key=lambda r: (r["task"], r["i"]))


def ask(a):
    import hashlib

    from PIL import Image

    from grip_query import OPEN, Client, picture
    from grip_words import variants

    session = Client(a)
    try:
        for row in rows(a):
            i = row["i"]
            if not a.first <= i <= a.last:
                continue
            for arm in ARMS:
                episode = a.runs / f"{i:03d}" / arm
                assert read(episode / "complete.json")["n"] == 140
                instruction = row["new"] if arm == "baseline" else variants(row)[arm]
                for step in SNAPS:
                    tag = f"e{i:03d}_{arm}_{step:03d}"
                    with (
                        Image.open(episode / f"view{step}.png") as image,
                        np.load(episode / "policy.npz", allow_pickle=False) as trace,
                    ):
                        assert image.mode == "RGB" and image.size == (400, 200)
                        assert (
                            hashlib.sha256(image.tobytes()).hexdigest()
                            == trace["digests"][step]
                        )
                    rgb = picture(episode / f"view{step}.png")
                    call = [tag, rgb, row["initial"], instruction]
                    session.run(*call)
                    original = np.load(
                        a.capture / f"grid{tag[1:]}.npy", allow_pickle=False
                    )
                    assert np.array_equal(
                        original,
                        np.load(a.capture / f"{tag}_raw.npy", allow_pickle=False),
                    )
                    result = session.run(*call, "target", *OPEN["target"], True)
                    assert result["diff"] == 0
    finally:
        session.close()


def score_one(env, row, target, d, n=140, demonstration=False):
    from contact import free_joints
    from grip_grid import physical
    from tail_goals import finger_contact, restore, touches

    if not demonstration:
        assert read(d / "complete.json")["n"] == n == 140
    with np.load(d / "sim.npz", allow_pickle=False) as z:
        path = z["motion"]
        assert len(path) == 5 * n + 1 and np.isclose(z["dt"], 0.02)
    q = free_joints(env)[target + "_joint0"]
    peak = (path[:, q][:, 2] - path[0, q][2]) * 1000
    hits = []
    held = []
    lifted = []
    ground = []
    for j, p in enumerate(path):
        restore(env, p)
        original = finger_contact(touches(env, row["object"]))
        near = touches(env, target)
        if original:
            held.append(j)
        if "floor" in near:
            ground.append(j)
        if finger_contact(near):
            hits.append(j)
            if "floor" not in near:
                lifted.append(j)
    assert held[0] == 0 and 0 not in hits
    return {
        "steps": n,
        "first": physical(env, row["object"], path[::5]),
        "second": physical(env, target, path[::5]),
        "held_last_ms": 20 * held[-1],
        "contact_ms": [20 * j for j in hits],
        "contact_off_floor_ms": [20 * j for j in lifted],
        "on_floor": len(ground),
        "peak_mm": round(float(peak.max()), 3),
    }


def score(a):
    from world import make_env

    targets = read(a.step / "target_full.json")
    env = None
    previous = None
    result = {}
    try:
        for row in rows(a):
            i = row["i"]
            folder = a.runs / f"{i:03d}"
            if not a.first <= i <= a.last:
                continue
            if previous != row["task"]:
                if env is not None:
                    env.close()
                previous = row["task"]
                env = make_env(previous, 10, False)
            target = targets[str(i)]["target"]
            if a.demo:
                from tail_replay import replay

                folder.mkdir(parents=True, exist_ok=False)
                with np.load(a.inp / "pairs" / f"{i:03d}.npz", allow_pickle=False) as z:
                    n = len(z["a1"])
                    replay(
                        env, z["sim"][-1], z["pre"][-10:], z["a1"], folder / "sim.npz"
                    )
                    with np.load(folder / "sim.npz", allow_pickle=False) as actual:
                        err = 1000 * np.linalg.norm(
                            actual["poses"][:, :3] - z["s1"][:, :3], axis=1
                        )
                report = score_one(env, row, target, folder, n, True)
                report["peak_hand_error_mm"] = round(float(err.max()), 4)
                result[str(i)] = report
                print(
                    i,
                    n,
                    report["first"]["outcome"],
                    report["second"]["outcome"],
                    report["contact_ms"][:1],
                    report["peak_hand_error_mm"],
                    flush=True,
                )
                continue
            result[str(i)] = {
                arm: score_one(env, row, target, folder / arm) for arm in ARMS
            }
            print(
                i,
                [
                    (
                        arm,
                        r["first"]["outcome"],
                        r["second"]["outcome"],
                        len(r["contact_ms"]),
                        r["peak_mm"],
                    )
                    for arm, r in result[str(i)].items()
                ],
                flush=True,
            )
    finally:
        if env is not None:
            env.close()
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False)


def render(a):
    from PIL import Image

    from tail_goals import finger_contact, restore, touches
    from world import make_env

    targets = read(a.step / "target_full.json")
    cases = {q["i"]: q for q in rows(a)}
    a.out.mkdir(exist_ok=False)
    clips = []
    for i in (23, 27):
        tag = f"{i:03d}"
        obj = cases[i]["object"]
        target = targets[str(i)]["target"]
        assert (obj, target) == {
            23: ("milk_1", "cream_cheese_1"),
            27: ("butter_1", "tomato_sauce_1"),
        }[i]
        env = make_env(cases[i]["task"], 10, True)
        try:
            initial = None
            for arm in ("demo", *ARMS):
                src = (
                    a.runs.parent / "demo" / tag
                    if arm == "demo"
                    else a.runs / tag / arm
                )
                with np.load(src / "sim.npz", allow_pickle=False) as z:
                    path = z["motion"][::5]
                if initial is None:
                    initial = path[0].copy()
                assert np.array_equal(initial, path[0])
                dest = a.out / (tag + "_" + arm)
                dest.mkdir()
                status = []
                for tick, state in enumerate(path):
                    restore(env, state)
                    n = touches(env, obj)
                    second = touches(env, target)
                    status.append(
                        [
                            bool(finger_contact(n)),
                            bool(finger_contact(second)),
                            "floor" in second,
                            "floor" in n,
                            "basket_1_main" in n
                            and bool(
                                env.env._eval_predicate(
                                    ["in", obj, "basket_1_contain_region"]
                                )
                            ),
                            "basket_1_main" in second
                            and bool(
                                env.env._eval_predicate(
                                    ["in", target, "basket_1_contain_region"]
                                )
                            ),
                        ]
                    )
                    frame = env.sim.render(
                        width=512, height=512, camera_name="agentview"
                    )
                    Image.fromarray(frame[::-1].copy()).save(
                        dest / f"{tick:03d}.jpg", quality=95, subsampling=0
                    )
                clips.append({"i": i, "arm": arm, "folder": dest.name, "state": status})
                print(i, arm, len(status), flush=True)
        finally:
            env.close()
    with (a.out / "index.json").open("x") as f:
        json.dump(clips, f, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inp", "runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--last", type=int, default=32)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--step", type=Path)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--movie", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if a.movie:
        assert a.step and not a.demo and not a.model
        render(a)
    elif a.model:
        assert a.capture and not a.step
        ask(a)
    else:
        assert a.step and not a.capture
        score(a)


if __name__ == "__main__":
    main()
