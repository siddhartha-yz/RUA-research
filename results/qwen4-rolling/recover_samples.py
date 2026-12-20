"""Independently re-execute accepted *training* prefixes and suffixes and collect causal inputs."""

import argparse
from pathlib import Path

import numpy as np

from coverage_colors import linear
from recover_teacher import Ref, dump, invalid, move, save, shift, snapshot, start
from revision_report import at, detected, read
from revision_world import score
from world import make_env, state, views


def jobs(base, group):
    ids = {r["i"] for r in read(base / "input/pairs.json") if r["division"] == "train"}
    assert ids == set(range(100, 119))
    all_cases = {}
    for name in ("pilot", "midway", "axes"):
        files = sorted((group / name).glob("???/???.json"))
        assert len(files) == len(ids) * 9
        for f in files:
            x = read(f)
            i = x["i"]
            assert i in ids and str(i) == f.parent.name and x["k"] == int(f.stem)
            assert (x["status"] == "success") == f.with_suffix(".npz").exists()
            if x["status"] != "success":
                continue
            key = i, "event" if name != "axes" else "fixed", x["k"]
            all_cases[key] = (i, name, x["k"], f)
    ordered = [(i, "nominal", 0, None) for i in sorted(ids)]
    ordered += [v for k, v in sorted(all_cases.items())]
    return ordered


def replay(env, ref, file, render):
    if file is None:
        # Nominal control starts from the same handoff, without displacement.
        # Exclude any padding from training.
        shift_mm = (0.0, 0.0)
        inject = 0
        take = 0
        meta = {}
        actions = ref.act[:60].astype(float).copy()
        valid = len(actions)
        assert valid >= 50
        if valid < 60:
            final = np.zeros((60 - valid, 7))
            final[:, 6] = -1.0
            actions = np.concatenate([actions, final])
        slots = [0, 10, 20, 30, 40, min(50, valid - 10)]
        z = None
    else:
        meta = read(file)
        assert meta["i"] == ref.row["i"] and meta["status"] == "success"
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as k:
            z = {key: k[key] for key in k.files}
        shift_mm = tuple(meta["xy"])
        inject = meta["inject"]
        take = meta["take"]
        assert (
            inject < take < 10
            and meta["lag"] == 0
            and int(z["submit"]) == int(z["take"]) == take
        )
        assert tuple(z["offset"]) == shift_mm and int(z["inject"]) == inject
        np.testing.assert_array_equal(z["first"], ref.first)
        actions = z["actions"]
        assert actions.shape == (60, 7)
        np.testing.assert_array_equal(actions[:take], ref.first[:take])
        slots = [take, 10, 20, 30, 40, 50]
    obs = start(env, ref, shift_mm, inject)
    assert not invalid(env, ref)
    poses = [state(obs)]
    states = [snapshot(env)]
    bits = []
    images = []
    local = []
    label = []
    for j, a in enumerate(actions):
        if j == inject and j:
            assert not invalid(env, ref)
            shift(env, ref, shift_mm)
            assert not invalid(env, ref)
        if j in slots:
            assert not inject or j > inject
            prev = poses[j - 1] if j else ref.prev
            cmd = actions[j - 1] if j else ref.past[-1]
            local.append(np.r_[poses[j], cmd, poses[j][:3] - prev[:3]])
            label.append(actions[j : j + 10].copy())
            if render:
                images.append(views(obs)[::-1].copy())
        obs, b = move(env, a, ref.table if j < take else None)
        if j < take:
            bits.append(b)
        poses.append(state(obs))
        states.append(snapshot(env))
    states = np.stack(states)
    poses = np.stack(poses)
    if z is not None:
        np.testing.assert_array_equal(states, z["states"])
        np.testing.assert_array_equal(poses, z["poses"])
        np.testing.assert_array_equal(bits, z["touch"])
        if meta["when"] == "event":
            close, event = detected(ref.first, np.array(bits, dtype=np.uint8))
            assert (
                close == meta["close"] and event == meta["event"] and at(event) == take
            )
    result = score(env, states, ref.row)
    ok = result["first"] and result["second"] and result["lift"]
    if file is not None:
        assert ok and all(result[k] == meta["tries"][-1][k] for k in result)
    data = {
        "slots": np.asarray(slots),
        "local": np.asarray(local, dtype=np.float32),
        "label": np.asarray(label, dtype=np.float32),
    }
    assert data["local"].shape == (6, 19) and data["label"].shape == (6, 10, 7)
    if render:
        data["images"] = np.array(images)
        assert (
            data["images"].shape == (6, 200, 400, 3)
            and data["images"].dtype == np.uint8
        )
    return bool(ok), result, data


def main(a):
    if a.render:
        linear()
    rows = {
        r["i"]: r for r in read(a.base / "input/pairs.json") if r["division"] == "train"
    }
    group = jobs(a.base, a.data)
    if a.all:
        assert not a.render
        group = [
            (int(p.parent.name), k, int(p.stem), p)
            for k in ("pilot", "midway", "axes")
            for p in sorted((a.data / k).glob("???/???.json"))
            if read(p)["status"] == "success"
        ]
    group.sort(key=lambda v: (rows[v[0]]["task"], v[0], v[1], v[2]))
    env = task = ref = None
    a.dest.mkdir(parents=True, exist_ok=True)
    try:
        for j, (i, name, k, f) in enumerate(group):
            if j % a.workers != a.rank:
                continue
            key = f"{i:03d}-{name}-{k:03d}"
            out = a.dest / (key + ".json")
            if out.exists():
                continue
            row = rows[i]
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, a.render)
                ref = None
            if ref is None or ref.row["i"] != i:
                ref = Ref(env, a.base, row)
            ok, result, data = replay(env, ref, f, a.render)
            if ok and a.render:
                save(out.with_suffix(".npz"), **data)
            dump(out, {"i": i, "group": name, "k": k, "accepted": ok, "result": result})
            print(j, key, ok, flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    for k in ["base", "data", "dest"]:
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--all", action="store_true")
    p.add_argument("--render", action="store_true")
    main(p.parse_args())
