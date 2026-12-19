"""Which items have actually touched a gripper after handoff? Evaluation only."""

import argparse
from pathlib import Path

import numpy as np

from contact import free_joints
from coverage_cases import read, save
from tail_goals import finger_contact, restore
from world import make_env


def audit(env, row, folder, check, ref, stage):
    start = check.get("forced", 0)
    assert (stage == "self") == (start == 0)
    with np.load(folder / "policy.npz", allow_pickle=False) as f:
        commands = f["actions"]
        assert np.array_equal(commands[start:], f["predictions"][start:])
    with np.load(folder / "sim.npz", allow_pickle=False) as f:
        trace = f["motion"]
        actual = f["poses"]
    assert len(trace) == 701 and len(commands) == 140 and len(ref) > start + 10
    assert np.array_equal(actual[: start + 1], ref[: start + 1])
    deviation = 1000 * np.linalg.norm(
        (actual[start + 1 : start + 11] - ref[start + 1 : start + 11])[:, :3], axis=-1
    )
    result = {
        "after_ms": np.round(deviation[[0, 4, 9]], 4).tolist(),
        "grip": (commands[start : start + 5, 6] > 0).astype(int).tolist(),
    }
    if stage not in ("drop", "self"):
        return result
    objects = {
        q.removesuffix("_joint0") for q in free_joints(env) if q.endswith("_joint0")
    }
    assert {row["target"], row["object"], "basket_1"} <= objects
    objects -= {"basket_1", row["object"]}
    bodies = {q + "_main": q for q in objects}
    m = env.sim.model
    targets = [m.body_id2name(i) or "" for i in m.geom_bodyid]
    assert set(bodies) <= set(targets)
    seen = {obj: [] for obj in objects}
    for j in range(start * 5 + 1, len(trace)):
        restore(env, trace[j])
        hits = set()
        for pair in env.sim.data.contact:
            a, b = targets[pair.geom1], targets[pair.geom2]
            if a in bodies and finger_contact([b]):
                hits.add(bodies[a])
            if b in bodies and finger_contact([a]):
                hits.add(bodies[b])
        for q in hits:
            seen[q].append(20 * j)
    v = seen.pop(row["target"])
    assert v == [t for t in check["contact_ms"] if t > 100 * start]
    others = sorted({t for ticks in seen.values() for t in ticks})
    result.update(
        other_times=len(others),
        intended_times=len(v),
        other_first=others[0] if others else None,
        intended_first=v[0] if v else None,
    )
    return result


def main(a):
    c = a.root
    a.out.mkdir(exist_ok=True, parents=True)
    env = task = None
    try:
        for row in sorted(
            read(c / "input/pairs.json"), key=lambda v: (v["task"], v["i"])
        ):
            i = row["i"]
            stem = f"{i:03d}"
            with np.load(c / f"demos/{stem}/demogo/sim.npz", allow_pickle=False) as f:
                reference = f["poses"]
            for tag in ("s2", "repair"):
                for stage in a.stages:
                    name = tag + ("" if stage == "self" else stage) + "go"
                    data = c / "transfers"
                    checks = c / "helped"
                    if stage == "self":
                        data = c / "tracks"
                        checks = c / "checks"
                        if (
                            not (data / stem / name / "complete.json").exists()
                            and tag == "s2"
                            and i < 100
                        ):
                            data = c / "archive"
                            checks = c / "old"
                    out = a.out / f"{stem}_{name}.json"
                    chk = checks / out.name
                    if out.exists() or not chk.is_file():
                        continue
                    if row["task"] != task:
                        if env is not None:
                            env.close()
                        task = row["task"]
                        env = make_env(task, 10, False)
                    info = audit(
                        env, row, data / stem / name, read(chk), reference, stage
                    )
                    save(out, info)
                    print(
                        i,
                        name,
                        info.get("intended_times"),
                        info.get("other_times"),
                        flush=True,
                    )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--stages", nargs="+", default=["self", "drop", "reach", "carry"])
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
