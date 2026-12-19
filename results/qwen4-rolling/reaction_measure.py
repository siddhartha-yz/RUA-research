"""Score stored actions and simulator trajectories. No inference service needed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tail_contacts import inspect
from tail_goals import evaluate
from tail_measure import PLAN_SHA
from world import make_env

CORE = {
    "now": ("keep", 0),
    "one": ("keep", 1),
    "two": ("keep", 2),
    "old_now": ("old_keep", 0),
    "redo_now": ("redo_keep", 0),
}
ALL = set(CORE) | {r[0] for r in CORE.values()}
NEW_WORDS = [
    "keep",
    "recorded",
    "direct",
    "alone_direct",
    "alone_recorded",
    "repeat_basket",
    "reverse",
    "instead",
    "clear",
    "clear_instead",
]


def first(mask):
    nz = np.flatnonzero(mask)
    return int(nz[0]) if len(nz) else None


def compare(a, b, release):
    p, q = a["actions"], b["actions"]
    assert p.shape == q.shape
    t = release
    # A step is compared to the matched no-update action at the same time.
    assert np.array_equal(p[:t], q[:t])
    assert np.array_equal(a["digests"][: t + 1], b["digests"][: t + 1])
    assert np.array_equal(a["states"][: t + 1], b["states"][: t + 1])
    assert np.array_equal(a["last"][:t], b["last"][:t])
    return {
        "release": t,
        "first_diff": first((p != q).any(1)),
        "first_grip_sign_diff": first((p[:, 6] > 0) != (q[:, 6] > 0)),
        "different_context": not np.array_equal(a["last"][t], b["last"][t]),
        "at_release_pose_l2": round(float(np.linalg.norm(p[t, :6] - q[t, :6])), 7),
        "at_release_gripper_abs": round(float(abs(p[t, 6] - q[t, 6])), 7),
        "hand_1s_mm": round(
            float(np.linalg.norm(a["poses"][10, :3] - b["poses"][10, :3]) * 1000), 4
        ),
        "hand_end_mm": round(
            float(np.linalg.norm(a["poses"][-1, :3] - b["poses"][-1, :3]) * 1000), 4
        ),
    }


def trial(env, i, r, path, digest, init):
    name = r["arm"]
    n = r["n"]
    tag = f"{i:03d}_{name}"
    with np.load(path / (tag + "_policy.npz"), allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    with np.load(path / (tag + ".npz"), allow_pickle=False) as z:
        motion = z["motion"]
        poses = z["poses"]
        assert np.isclose(z["dt"], 0.02) and len(motion) == 5 * n + 1
        assert np.allclose(motion[0], init, atol=1e-9, rtol=0)
    assert data["digests"][0] == digest
    assert data["actions"].shape == (n, 7) and np.isfinite(data["actions"]).all()
    assert np.array_equal(poses[:-1], data["states"]) and data["last"].shape == (
        n,
        2048,
    )
    data["poses"] = poses
    assert np.array_equal(data["first"][0], data["last"][0])
    assert len(data["words"]) == n and data["used"].sum() == r["hits"]
    assert len(set(data["positions"][data["words"]])) <= 1
    assert len(set(data["positions"][~data["words"]])) <= 1
    label = evaluate(env, i, motion[::5])
    report = {
        "index": i,
        "name": name,
        "n": n,
        "hits": r["hits"],
        "elapsed_ms": round(r["elapsed"] * 1000, 3),
        "second_sentence": first(data["words"]),
        "first_open": first(data["actions"][:, 6] < 0),
        "native": label["native"],
        "new": label["new"],
        "criteria": label["conditions"],
        "drift_mm": label["motion_last_400ms_mm"],
        "supports": label["support_samples"],
    }
    if i == 15 or label["new"]:
        event = inspect(env, i, motion)
        report["contacts"] = {
            k: event[k]
            for k in (
                "hand_at_start",
                "hand_at_end",
                "last_hand_ms",
                "first_support_ms",
                "above_rest_at_last_hand_mm",
            )
        }
    return data, report


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("reaction"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--words", action="store_true")
    mode.add_argument("--swap", action="store_true")
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--frames", type=Path, default=Path("observe_frames"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--indices", type=int, nargs="+")
    a = p.parse_args()
    assert hashlib.sha256(a.plan.read_bytes()).hexdigest() == PLAN_SHA
    plan = json.loads(a.plan.read_text())
    episodes = list(
        map(json.loads, (a.folder / "episodes.jsonl").read_text().splitlines())
    )
    indices = a.indices or ([15] if a.words or a.swap else list(range(24)))
    groups = {i: [r for r in episodes if r["index"] == i] for i in indices}
    if not a.indices:
        assert sum(map(len, groups.values())) == len(episodes)
    result = []
    env = task = None
    try:
        for i, group in groups.items():
            it = plan[i]
            if task != it["task"]:
                if env is not None:
                    env.close()
                env = None
                task = it["task"]
                env = make_env(task, 10, False)
            path = a.data / it["folder"] / "physics" / (it["key"] + "_physics.npz")
            with np.load(path, allow_pickle=False) as z:
                init = z["sim"][-1]
            with Image.open(a.frames / f"{i:03d}.png") as rgb:
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            table = {}
            traces = {}
            for r in group:
                name = r["arm"]
                assert name not in table
                traces[name], table[name] = trial(env, i, r, a.folder, digest, init)
            if a.swap:
                assert i == 15 and set(table) == {
                    p + "last_" + w
                    for p in ("", "redo_")
                    for w in ("direct", "recorded")
                }
                assert all(v["second_sentence"] == 0 for v in table.values())
            elif a.words:
                expect = {prefix + s for prefix in ("", "redo_") for s in NEW_WORDS} | {
                    "check_recorded",
                    "check_direct",
                }
                assert i == 15 and set(table) == expect
                for prefix in ("", "redo_"):
                    for name in NEW_WORDS:
                        key = prefix + name
                        condition = (
                            None
                            if name in ("keep", "alone_direct", "alone_recorded")
                            else 0
                        )
                        assert table[key]["second_sentence"] == condition
                        if name != "keep":
                            table[key]["comparison"] = compare(
                                traces[prefix + "keep"], traces[key], 0
                            )
                for name in ("recorded", "direct"):
                    key = "check_" + name
                    table[key]["identical"] = {
                        k: int(
                            np.count_nonzero(
                                np.all(
                                    (traces[key][k] == traces[name][k]).reshape(
                                        table[key]["n"], -1
                                    ),
                                    axis=1,
                                )
                            )
                        )
                        for k in ("actions", "digests", "last")
                    }
            else:
                assert set(table) == ALL
                assert len({v["n"] for v in table.values()}) == 1
                for name in ALL:
                    t = CORE[name][1] if name in CORE else table[name]["n"]
                    assert np.array_equal(
                        traces[name]["words"], np.arange(table[name]["n"]) >= t
                    )
                for name, (other, t) in CORE.items():
                    table[name]["comparison"] = compare(traces[other], traces[name], t)
                for name in ("now", "keep"):
                    for prefix in ("redo_", "old_"):
                        assert np.array_equal(
                            traces[name]["first"], traces[prefix + name]["first"]
                        )
                        table[prefix + name]["versus_fresh"] = compare(
                            traces[name], traces[prefix + name], 0
                        )
            result.extend([table[k] for k in sorted(table)])
            print(
                "SCORED",
                i,
                len(table),
                sum(r["new"] for r in table.values()),
                flush=True,
            )
    finally:
        if env is not None:
            env.close()
    a.out.write_text(
        json.dumps(
            result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
