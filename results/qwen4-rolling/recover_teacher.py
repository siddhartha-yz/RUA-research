"""Generate teacher continuations for the *training* split by executing actions in LIBERO."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from contact import free_joints
from revision_report import at, detected, read
from revision_world import handoff, score
from tail_goals import restore, touches
from touch_replay import instruments
from world import initialize, make_env, state

H = 10
N = 60


def xy(k):
    if k == 8:
        return (0.0, 0.0)
    assert k in range(8)
    a = (15.0 if k < 4 else 30.0) / math.sqrt(2.0)
    return (a if k % 4 >= 2 else -a, a if k % 2 else -a)


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def snapshot(env):
    return env.get_sim_state().copy()


def shift(env, ref, offset):
    before = snapshot(env)
    if not any(offset):
        return
    s = before.copy()
    s[ref.pos][:2] += np.asarray(offset) / 1000
    restore(env, s)
    np.testing.assert_allclose(snapshot(env), s, rtol=0, atol=1e-9)


def pressed(env, table):
    flags = 0
    for c in env.sim.data.contact:
        if c.efc_address >= 0:
            flags |= table[c.geom1][c.geom2]
    return flags


def move(env, cmd, table=None):
    u = np.asarray(cmd, dtype=float).copy()
    assert u.shape == (7,) and np.isfinite(u).all() and abs(u).max() <= 1.0
    b = []
    if table is not None:
        step = env.sim.step

        def record(*args, **kwargs):
            result = step(*args, **kwargs)
            b.append(pressed(env, table))
            return result

        env.sim.step = record
    try:
        obs = env.step(u)[0]
    finally:
        if table is not None:
            env.sim.step = step
    assert len(b) == (50 if table is not None else 0)
    return obs, b


class Ref:
    def __init__(self, env, base, row):
        i = row["i"]
        assert row["division"] == "train" and 100 <= i <= 118
        self.row = row
        self.target = row["target"]
        self.pos = free_joints(env)[self.target + "_joint0"]
        self.table = instruments(env)
        self.tick, self.init, self.prev, self.past = handoff(base, i, 6)
        root = base / f"dev/w8/{i:03d}"
        with np.load(root / "initial.npz", allow_pickle=False) as f:
            assert int(f["tick"]) == self.tick and str(f["tag"]) == "w8"
            np.testing.assert_array_equal(f["s"], self.init)
            self.first = f["first"]
            self.pose = f["pose"]
        with np.load(base / f"demos/{i:03d}/demogo/sim.npz", allow_pickle=False) as f:
            self.poses = f["poses"][self.tick :]
        with np.load(base / f"input/pairs/{i:03d}.npz", allow_pickle=False) as f:
            self.act = f["a1"][self.tick :]
        self.close, self.drop = (
            np.flatnonzero(np.diff((self.act[:, 6] > 0).astype(int))) + 1
        ).tolist()
        assert self.close == 6 and 32 <= self.drop <= 52
        assert (self.act[: self.close, 6] < 0).all()
        assert np.max(np.abs(self.first)) <= 1
        # The stored post-step kinematics and the observation from forwarding a
        # restored state can differ by one 2ms substep. Check the latter against
        # the original policy input exactly in start(), and physical state above.
        assert np.linalg.norm(self.pose[:3] - self.poses[0, :3]) < 0.001


def start(env, ref, offset, inject):
    env.seed(2026)
    env.reset()
    init = ref.init.copy()
    if inject == 0:
        init[ref.pos][:2] += np.asarray(offset) / 1000
    obs = initialize(env, init, ref.past)
    np.testing.assert_allclose(snapshot(env), init, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(state(obs), ref.pose)
    return obs


def invalid(env, ref):
    return bool(pressed(env, ref.table) or touches(env, ref.target) - {"floor"})


def prefix(env, ref, offset, inject, n, measure=True):
    assert 0 <= inject < n <= 10
    obs = start(env, ref, offset, inject)
    blocked = invalid(env, ref)
    poses = [state(obs)]
    states = [snapshot(env)]
    bits = []
    for i in range(n):
        if blocked:
            return None
        if inject and i == inject:
            if invalid(env, ref):
                return None
            shift(env, ref, offset)
            if invalid(env, ref):
                return None
        obs, mask = move(env, ref.first[i], ref.table if measure else None)
        bits.append(mask)
        poses.append(state(obs))
        states.append(snapshot(env))
    return np.array(poses), np.array(states), np.array(bits, dtype=np.uint8), obs


def blend(a, b, q):
    return a + np.clip(q, 0.0, 1.0) * (b - a)


def interp(arr, u):
    u = np.clip(u, 0, len(arr) - 1)
    j = int(u)
    return blend(arr[j], arr[min(j + 1, len(arr) - 1)], u - j)


def plan(
    env,
    ref,
    take,
    approach,
    height,
    gain,
    offset_y=0.0,
    offset_z=0.0,
    strategy="bridge",
):
    c = ref.close
    drop = ref.drop
    nominal = ref.init[ref.pos].copy()
    anchor = ref.poses[c, :3].copy()
    fixed = np.array([0.0, offset_y, offset_z]) / 1000.0
    initial = snapshot(env)[ref.pos].copy() - nominal
    initial[2] = 0.0
    change = initial.copy()
    p = None
    j0 = take + approach
    end = min(50, j0 + drop - c)
    assert end - j0 >= 20

    def controller(j, pose, sim):
        nonlocal change, p
        here = pose[:3]
        if p is None:
            p = here.copy()
        if strategy == "unchanged":
            return ref.act[min(j, len(ref.act) - 1)].astype(float).copy()
        u = np.zeros(7)
        h = j - take
        if h < approach:
            delta = sim[ref.pos] - nominal
            delta[2] = 0
            if h <= approach - 2:
                change = delta
            target = anchor + change + fixed
            nh = max(0, (approach - 3) // 2)
            ztop = max(p[2], target[2] + height * 0.001)
            if nh:
                q1 = np.r_[p[:2], ztop]
                q2 = np.r_[target[:2], ztop]
                if h < nh:
                    goal = blend(p, q1, (h + 1) / nh)
                elif h < approach - 3:
                    goal = blend(q1, q2, (h + 1 - nh) / (approach - 3 - nh))
                else:
                    goal = blend(q2, target, (h + 4 - approach) / 3.0)
            else:
                goal = blend(p, target, (h + 1) / approach)
            u[:3] = gain * (goal - here) / 0.05
            u[6] = -1
        else:
            # Replay the verified grasp and transport around the shifted grasp site.
            # Fade the translation on the approach to the unchanged basket.
            a = j - j0
            qdrop = end - j0

            def phi(i):
                if i <= 7:
                    return c + i
                return c + 7 + (drop - c - 7) * (i - 7) / (qdrop - 7)

            def dst(i):
                w = 1.0 - np.clip((i - 7) / max(qdrop - 12, 1), 0.0, 1.0)
                return interp(ref.poses, phi(i))[:3] + w * (change + fixed)

            if j < end:
                base = interp(ref.act, phi(a))
                v0 = interp(ref.poses, phi(a) + 1)[:3] - interp(ref.poses, phi(a))[:3]
                u[:6] = base[:6]
                u[:3] += (
                    gain * (dst(a) - here) + 2.15 * (dst(a + 1) - dst(a) - v0)
                ) / 0.05
                u[6] = 1.0
            else:
                idx = min(len(ref.act) - 1, drop + (j - end))
                u[:6] = ref.act[idx, :6]
                u[6] = -1.0
        return u.clip(-1.0, 1.0)

    return controller


def rollout(env, ref, seed, t, options):
    poses, states, _, _ = seed
    pose = list(poses)
    path = list(states)
    act = ref.first[:t].astype(float).tolist()
    assert len(path) == t + 1
    f = plan(env, ref, t, **options)
    for j in range(t, N):
        command = f(j, pose[-1], path[-1])
        obs, _ = move(env, command)
        act.append(command)
        path.append(snapshot(env))
        pose.append(state(obs))
    path = np.asarray(path)
    pose = np.asarray(pose)
    out = score(env, path, ref.row)
    dz = (path[:, ref.pos] - path[t, ref.pos])[:, 2]
    out["peak_mm"] = round(float(dz[t:].max() * 1000.0), 3)
    out["pass"] = bool(out["first"] and out["second"] and out["lift"])
    return out, {"actions": np.array(act), "states": path, "poses": pose}


def save(path, **fields):
    sub = path.with_suffix(".partial.npz")
    np.savez_compressed(sub, **fields)
    sub.replace(path)


def attempt(env, ref, folder, k, xy_mm, inject, when, options, compare=False, lag=0):
    folder.mkdir(exist_ok=True, parents=True)
    root = folder / f"{k:03d}"
    record = root.with_suffix(".json")
    if record.is_file():
        return read(record)
    item = {
        "i": ref.row["i"],
        "k": k,
        "xy": list(xy_mm),
        "inject": inject,
        "when": when,
        "lag": lag,
    }
    pre = prefix(env, ref, xy_mm, inject, 10)
    if pre is None:
        item["status"] = "invalid"
        dump(record, item)
        return item
    close, event = detected(ref.first, pre[2])
    t = at(event) if when == "event" else int(when)
    item.update(close=close, event=event, submit=t)
    if t is None or not inject < t or t + lag >= 10:
        item["status"] = "skip"
        dump(record, item)
        return item
    take = t + lag
    item.update(status="failed", take=take, tries=[])
    for variant, opt in enumerate(options):
        q = prefix(env, ref, xy_mm, inject, take, False)
        assert q is not None
        for a, b in zip(q[:2], pre[:2], strict=True):
            np.testing.assert_array_equal(a, b[: take + 1])
        result, data = rollout(env, ref, q, take, opt)
        item["tries"].append(result)
        if result["pass"]:
            item.update(status="success", choice=variant)
            save(
                root.with_suffix(".npz"),
                **data,
                take=take,
                submit=t,
                first=ref.first,
                offset=np.array(xy_mm),
                inject=inject,
                previous=ref.prev,
                past=ref.past[-1],
                touch=pre[2][:take],
            )
            break
    if compare:
        q = prefix(env, ref, xy_mm, inject, take, False)
        out, _ = rollout(
            env,
            ref,
            q,
            take,
            {"approach": 5, "height": 25, "gain": 1.6, "strategy": "unchanged"},
        )
        item["demo"] = out
    dump(record, item)
    return item


def make_opts(name):
    if name == "pilot":
        return [
            {"approach": x, "height": y, "gain": z}
            for x, y, z in [(8, 39, 1.65), (6, 28, 1.8), (4, 0, 1.45)]
        ]
    raise ValueError(name)


def case_offsets(recipe):
    if recipe == "grid":
        return [xy(k) for k in range(9)]
    if recipe == "axes":
        return [
            (x, y)
            for mm in (15.0, 30.0)
            for x, y in ((-mm, 0.0), (mm, 0.0), (0.0, -mm), (0.0, mm))
        ] + [(0.0, 0.0)]
    raise ValueError(recipe)


def main(a):
    selected = {int(i) for i in a.ids.split(",")} if a.ids else None
    rows = sorted(
        [
            r
            for r in read(a.base / "input/pairs.json")
            if r["division"] == "train" and (not selected or r["i"] in selected)
        ],
        key=lambda r: (r["task"], r["i"]),
    )
    env = task = None
    a.dest.mkdir(exist_ok=True, parents=True)
    try:
        for j, r in enumerate(rows):
            if j % a.workers != a.rank:
                continue
            if task != r["task"]:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, False)
            ref = Ref(env, a.base, r)
            options = make_opts(a.recipe)
            for k, offset in enumerate(case_offsets(a.shape)):
                result = attempt(
                    env,
                    ref,
                    a.dest / str(r["i"]),
                    k,
                    offset,
                    a.inject,
                    a.when,
                    options,
                    a.compare,
                    a.lag,
                )
                print(
                    r["i"],
                    k,
                    result["status"],
                    result.get("choice"),
                    result.get("submit"),
                    flush=True,
                )
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--ids")
    p.add_argument("--recipe", default="pilot")
    p.add_argument("--shape", default="grid", choices=["grid", "axes"])
    p.add_argument("--inject", type=int, default=0)
    p.add_argument("--when", default="event")
    p.add_argument("--lag", type=int, default=0)
    p.add_argument("--compare", action="store_true")
    main(p.parse_args())
