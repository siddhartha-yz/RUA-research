"""Post-hoc endpoint sensitivity using stored states only. No further commands or hand-crafted motion."""

import argparse
from pathlib import Path

import numpy as np

from contact import free_joints
from revision_report import read
from tail_goals import finger_contact, restore, touches
from world import make_env


def detail(env, obj, path, inside):
    pos = path[-5:, free_joints(env)[obj + "_joint0"]]
    distance = np.linalg.norm(pos - pos[-1], axis=1) * 1000
    supported = []
    clear = []
    for x in path[-5:]:
        restore(env, x)
        near = touches(env, obj)
        clear.append(not finger_contact(near))
        region = bool(env.env._eval_predicate(["in", obj, "basket_1_contain_region"]))
        supported.append(
            (region and "basket_1_main" in near)
            if inside
            else (not region and "floor" in near)
        )
    return {
        str(n): bool(
            sum(supported[-n:]) >= required
            and all(clear[-n:])
            and max(distance[-n:]) <= 10
        )
        for n, required in ((1, 1), (3, 3), (5, 4))
    } | {
        "finger": not clear[-1],
        "support": int(sum(supported)),
        "drift": round(float(max(distance)), 4),
    }


def main(a):
    import json

    info = {r["i"]: r for r in read(a.base / "input/pairs.json")}
    task = env = None
    try:
        for p in sorted(a.runs.glob("???/??/*.npz")):
            dest = a.dest / p.relative_to(a.runs).with_suffix(".json")
            if dest.exists() or not p.with_suffix(".json").exists():
                continue
            row = info[int(p.parents[1].name)]
            if task != row["task"]:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
            with np.load(p, allow_pickle=False) as f:
                first = detail(env, row["object"], f["states"], False)
                second = detail(env, row["target"], f["states"], True)
            old = read(p.with_suffix(".json"))["score"]
            assert first["5"] == old["first"] and second["5"] == old["second"]
            values = {
                "snapshot": first["1"] and second["1"],
                "last_three": first["3"] and second["3"],
                "finger": second["finger"],
                "target_count": second["support"],
                "drift": second["drift"],
            }
            dest.parent.mkdir(exist_ok=True, parents=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(values))
            tmp.replace(dest)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    p = argparse.ArgumentParser()
    for k in ["base", "runs", "dest"]:
        p.add_argument(k, type=Path)
    main(p.parse_args())
