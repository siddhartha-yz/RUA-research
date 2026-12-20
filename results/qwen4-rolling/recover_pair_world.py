"""Two matched movements in opposite directions. No privileged labels leave the simulator."""

import argparse
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from contact import free_joints
from coverage_colors import linear
from recover_teacher import dump, move, prefix, snapshot
from revision_report import read
from revision_world import handoff, score
from touch_replay import instruments
from world import make_env, state, views


def offset(j):
    v = [0.0, 0.0]
    v[j // 2] = 24.0 if j % 2 else -24.0
    return v


def load(env, r, a):
    assert r["division"] != "train"
    i = r["i"]
    tick, prev, _last, past = handoff(a.base, i, 6)
    with np.load(a.check / f"{i:03d}/initial.npz", allow_pickle=False) as f:
        assert tick == int(f["tick"])
        np.testing.assert_array_equal(prev, f["s"])
        return SimpleNamespace(
            init=prev,
            past=past,
            first=f["first"],
            pose=f["pose"],
            target=r["target"],
            table=instruments(env),
            pos=free_joints(env)[r["target"] + "_joint0"],
        )


def begin(env, ref, k):
    data = prefix(env, ref, offset(k), 2, 3)
    if data is None:
        return "blocked", None
    if np.any(data[2]):
        return "touch", None
    return "ok", data


def sim(c, a):
    rows = {
        r["i"]: r for r in read(a.base / "input/pairs.json") if r["division"] != "train"
    }
    env = None
    current = None
    linear()
    try:
        while True:
            cmd, *args = c.recv()
            if cmd == "exit":
                break
            if cmd == "start":
                i, k = args
                if i != current:
                    if env is not None:
                        env.close()
                    row = rows[i]
                    current = i
                    env = make_env(row["task"], 10, True)
                    ref = load(env, row, a)
                status, z = begin(env, ref, k)
                assert status == "ok"
                pose, path, _, obs = z
                hist = list(pose)
                phys = list(path)
                c.send((views(obs)[::-1].copy().tobytes(), pose, path))
            elif cmd == "act":
                obs, _ = move(env, args[0])
                phys.append(snapshot(env))
                hist.append(state(obs))
                c.send((views(obs)[::-1].copy().tobytes(), hist[-1], phys[-1]))
            elif cmd == "score":
                assert len(phys) == 61
                c.send(score(env, np.array(phys), row))
            else:
                raise ValueError(cmd)
    finally:
        if env is not None:
            env.close()
        c.close()


def main(a):
    group = [r for r in read(a.base / "input/pairs.json") if r["division"] != "train"]
    assert len(group) == 13
    env = None
    task = None
    records = []
    try:
        for j, r in enumerate(group):
            if j % a.workers != a.rank:
                continue
            if r["task"] != task:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, False)
            ref = load(env, r, a)
            for axis in range(2):
                v = [begin(env, ref, 2 * axis + h) for h in range(2)]
                labels = [x[0] for x in v]
                if labels == ["ok", "ok"]:
                    np.testing.assert_array_equal(v[0][1][0], v[1][1][0])
                records.append({"source": j, "axis": axis, "status": labels})
                if a.mode == "audit" and labels == ["ok", "ok"]:
                    for k in [2 * axis, 2 * axis + 1]:
                        for file in sorted(
                            (a.runs / f"{j:02d}" / str(k)).glob("*.npz")
                        ):
                            target = a.dest / file.relative_to(a.runs).with_suffix(
                                ".json"
                            )
                            if target.exists():
                                continue
                            with np.load(file, allow_pickle=False) as z:
                                actions = z["actions"]
                                poses = z["poses"]
                                states = z["states"]
                            status, data = begin(env, ref, k)
                            assert status == "ok"
                            np.testing.assert_array_equal(ref.first[:3], actions[:3])
                            hp = list(data[0])
                            hx = list(data[1])
                            for u in actions[3:]:
                                obs, _ = move(env, u)
                                hp.append(state(obs))
                                hx.append(snapshot(env))
                            np.testing.assert_array_equal(hp, poses)
                            np.testing.assert_array_equal(hx, states)
                            outcome = score(env, states, r)
                            assert outcome == read(file.with_suffix(".json"))
                            target.parent.mkdir(parents=True, exist_ok=True)
                            dump(target, {"verified": True, "score": outcome})
            print(j, r["i"], [v["status"] for v in records[-2:]], flush=True)
        if a.mode == "scan":
            assert a.workers == 1
            dump(a.dest, records)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["scan", "serve", "audit"])
    for name in ("base", "check"):
        p.add_argument(name, type=Path)
    p.add_argument("--runs", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--sock", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    a = p.parse_args()
    if a.mode == "serve":
        sim(Connection(a.sock), a)
    else:
        main(a)
