"""Run full post-interruption LIBERO tests. All scoring is done after control."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from commands import object_id, NAMES
from coverage_colors import linear
from contact import free_joints
from grip_grid import physical
from tail_goals import restore, touches
from world import make_env, initialize, state, views
from robot import Robot, Loop
from overlap import MODES, Planner

EXTRA = ("orange juice", "chocolate pudding", "bbq sauce", "ketchup")


def read(p):
    return json.loads(p.read_text())


def variants(r, study):
    if study == "original":
        yield "go", r["new"], r["target"], None
        yield "keep", "", r["target"], None
    elif study == "go":
        yield "go", r["new"], r["target"], None
    elif study == "keep":
        yield "keep", "", r["target"], None
    elif study == "orders":
        from orders import orders

        for p in orders():
            if p["scene"] == r["i"]:
                assert r["object"] == "butter_1"
                yield (
                    f"{p['num']:02d}{p['branch']}",
                    p["request"],
                    NAMES[p["y"]] + "_1",
                    None,
                )
    elif study == "butter":
        if r["i"] not in (24, 27, 30):
            return
        assert r["object"] == "butter_1" and r["target"] == "tomato_sauce_1"
        for k, word in enumerate(EXTRA):
            name = word.replace(" ", "_") + "_1"
            new = r["new"].replace("tomato sauce", word)
            assert new != r["new"]
            yield f"new{k}", new, name, None
            yield f"move{k}", r["new"], r["target"], name
            yield f"both{k}", new, name, name
    elif study == "transfer":
        if r["i"] not in (24, 27, 30):
            return
        for k, word in enumerate(EXTRA):
            name = word.replace(" ", "_") + "_1"
            new = r["new"].replace("tomato sauce", word)
            yield f"give{k}", r["new"], r["target"], None
            yield f"take{k}", new, name, None


def checks(env, row, target, path, keep, origin):
    # These measured physical outcomes are intentionally outside the control loop.
    q = free_joints(env)
    first = row["object"]
    a = physical(env, first, path)
    b = physical(env, target, path)
    here = q[first + "_joint0"]
    other = q[target + "_joint0"]
    gap = float(1000 * np.linalg.norm((path[-1, here] - origin[here])[:2]))
    correct = (
        a["outcome"] == "in" if keep else a["outcome"] == "out" and b["outcome"] == "in"
    )
    result = dict(
        first=a["outcome"],
        second=b["outcome"],
        gap_mm=gap,
        broad=correct,
        success=bool(correct and (keep or gap <= 50)),
        in_basket=[],
        first_drift_mm=a["drift_mm"],
        second_drift_mm=b["drift_mm"],
    )
    for k in NAMES:
        name = k + "_1"
        if name + "_joint0" in q and physical(env, name, path)["outcome"] == "in":
            result["in_basket"].append(object_id(name))
    peak = 1000 * (path[:, other][:, 2] - path[0, other][2])
    result["rise_mm"] = float(peak.max())
    return result


def run(env, loop, job, a):
    row, label, latest, target, swapped, seed = job
    i = row["i"]
    code = object_id(target)
    start = a.root / f"input/pairs/{i:03d}.npz"
    with np.load(start, allow_pickle=False) as d:
        init = d["sim"][-1].copy()
        pre = d["pre"][-10:]
    with np.load(a.root / f"origins/{i:03d}.npz") as d:
        origin = d["state"][0]
    with np.load(a.history / f"{i:03d}.npz") as d:
        past = d["hand"]
        cmd = d["issued"]
    if swapped:
        q = free_joints(env)
        s1, s2 = [q[s + "_joint0"] for s in [row["target"], swapped]]
        x = init.copy()
        init[s1][:2], init[s2][:2] = x[s2][:2], x[s1][:2]
        restore(env, init)
        assert not (touches(env, row["target"]) - {"floor"})
        assert not (touches(env, swapped) - {"floor"})
    env.seed(2026)
    env.reset()
    obs = initialize(env, init, pre)
    assert np.max(np.abs(env.get_sim_state() - init)) < 1e-9
    states = [state(obs)]
    paths = [env.get_sim_state()]
    starts = states[0]
    assert np.linalg.norm(starts[:3] - past[-1, :3]) < 0.005
    keep = label == "keep"
    teacher = [11] if keep else [10, code, 11]
    n = 60 if keep else 140
    controls = []
    logs = []
    hashes = []
    q = ThreadPoolExecutor(max_workers=1) if a.clock else None
    override = None
    donor = None
    if a.study == "transfer":
        # Transfer the second code from another actual LM call on this
        # same initial world. Keep the recipient's two user utterances.
        # Do not replace the third decision; the LM can disagree or recover.
        k = label[-1]
        base = a.donor if label.startswith("give") else a.reference
        source = f"new{k}" if label.startswith("give") else "go"
        name = f"{i:03d}_{source}_{seed}"
        donor = read(base / (name + ".json"))["requests"]
        assert donor[0]["code"] == 10 and not a.clock and not a.oracle
        with np.load(base / (name + ".npz")) as saved:
            original_digests = saved["views"][: donor[1]["used"] + 1]
            original_hands = saved["poses"][: donor[1]["used"] + 1]
        override = lambda j, code: donor[1]["code"] if j == 1 else code
    loop.start(
        past,
        cmd,
        row["initial"],
        latest,
        q,
        oracle=teacher if a.oracle else None,
        override=override,
    )
    first = time.perf_counter()
    for t in range(n):
        if a.clock:
            dt = first + t * 0.1 - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        tick = time.perf_counter()
        rgb = views(obs)[::-1].copy()
        hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
        u = loop.next(rgb, states[-1], t)
        sent = time.perf_counter()
        obs, *_ = env.step(u.astype(float).copy())
        controls.append(u)
        states.append(state(obs))
        paths.append(env.get_sim_state())
        logs.append([tick - first, sent - first, time.perf_counter() - first])
    if a.clock:
        dt = first + n * 0.1 - time.perf_counter()
        if dt > 0:
            time.sleep(dt)
    wall = time.perf_counter() - first
    if q:
        q.shutdown(wait=True)
    if isinstance(loop, Planner):
        loop.finish()
    paths = np.array(paths)
    if donor is not None:
        k = donor[1]["used"]
        assert loop.requests[1]["used"] == k and loop.requests[0]["code"] == 10
        assert np.array_equal(hashes[: k + 1], original_digests)
        assert np.array_equal(np.array(states[: k + 1]), original_hands)
    checked = checks(env, row, target, paths, keep, origin)
    times = np.array(logs)
    rec = dict(
        id=i,
        label=label,
        seed=seed,
        goal=code,
        oracle=a.oracle,
        clock=a.clock,
        task_steps=n,
        wall=wall,
        requests=loop.requests,
        actions=loop.robot.log,
        profile=a.profile,
        reason=loop.robot.note or "time_limit",
        ticks_late=int((times[:, 1] > (np.arange(len(times)) + 1) * 0.1).sum())
        if a.clock
        else None,
        **checked,
    )
    key = f"{i:03d}_{label}_{seed}"
    dst = a.out / (key + ".npz")
    with dst.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            poses=states,
            path=paths,
            cmd=controls,
            times=times,
            cost=loop.stamps,
            views=hashes,
        )
    dst.with_suffix(".part").replace(dst)
    with dst.with_suffix(".json").open("x") as f:
        json.dump(rec, f, allow_nan=False)
    print(
        key,
        "broad",
        rec["broad"],
        "strict",
        rec["success"],
        rec["reason"],
        [r["code"] for r in loop.requests if "code" in r],
        round(wall, 2),
        flush=True,
    )


def main(a):
    torch.set_num_threads(1)
    linear()
    a.out.mkdir(exist_ok=True, parents=True)
    rows = read(a.root / "input/pairs.json")
    jobs = []
    if a.study == "orders":
        from orders import orders

        assert (
            a.clock
            and not a.oracle
            and not a.train
            and len(set(a.modes)) == len(a.modes)
        )
        selected = {
            p["num"]
            for p in orders()
            if a.subset == "all" or p["sample"] == (a.subset == "first")
        }
    for row in rows:
        if (row["i"] >= 100) != a.train:
            continue
        if a.ids and row["i"] not in a.ids:
            continue
        for seed in a.seeds:
            for v in variants(row, a.study):
                if a.study == "orders":
                    if int(v[0][:2]) not in selected:
                        continue
                    rot = (2 * int(v[0][:2]) + int(v[0][-1])) % len(a.modes)
                    for mode in a.modes[rot:] + a.modes[:rot]:
                        jobs.append((row, mode + v[0], *v[1:], seed))
                else:
                    jobs.append((row, *v, seed))
    queue = sorted(
        jobs,
        key=lambda j: (
            j[-1],
            j[0]["task"],
            j[0]["i"],
            "" if a.study == "orders" else j[1],
        ),
    )
    current = env = None
    workspace = None if a.oracle else Path(os.environ["Q4_DECISION_WORK"])
    seed = None
    try:
        for k in np.array_split(np.arange(len(queue)), a.count)[a.worker]:
            job = queue[k]
            if (a.out / f"{job[0]['i']:03d}_{job[1]}_{job[-1]}.json").exists():
                continue
            if seed != job[-1]:
                seed = job[-1]
                cls = Planner if a.study == "orders" else Loop
                loop = cls(Robot(a.servo, seed, a.camera, a.profile), workspace)
            if a.study == "orders":
                loop.mode = job[1][:-3]
                assert loop.mode in MODES
            if current != job[0]["task"]:
                if env is not None:
                    env.close()
                current = job[0]["task"]
                env = make_env(current, 10, True)
            run(env, loop, job, a)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "history", "servo", "camera", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--study",
        choices=["original", "go", "keep", "butter", "transfer", "orders"],
        default="original",
    )
    p.add_argument("--subset", choices=["all", "first", "rest"], default="first")
    p.add_argument(
        "--modes",
        choices=list(MODES),
        nargs="+",
        default=["short", "overlap", "serial"],
    )
    p.add_argument("--donor", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--train", action="store_true")
    p.add_argument("--ids", nargs="+", type=int)
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--clock", action="store_true")
    p.add_argument(
        "--profile", choices=["raw", "align", "timely", "travel"], default="travel"
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[20261219])
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    assert 0 <= a.worker < a.count and (not a.clock or a.count == 1)
    main(a)
