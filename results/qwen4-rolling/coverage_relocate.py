"""When another object replaces the can, does the gripper still reach the old site?
Physical change at the fork only. All earlier inputs and issued commands are identical.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_confirm import EXTRA, IDS, TARGET, message, path
from coverage_focus import SEEDS
from coverage_route import captured
from coverage_run import assignment

ARMS = ("ticked", "seconds")
TASK = "libero_object/t06"


def other(w):
    assert 1 <= w <= 4
    return EXTRA[w - 1].replace(" ", "_") + "_1"


def name(k, s, w, b):
    return f"move{k}{s}n{w}a{b}go"


def area(c, i, w):
    return c / "relocate" / f"{i:03d}x{w}"


def initial(c):
    from contact import free_joints
    from coverage_colors import linear
    from coverage_swap import modified
    from tail_goals import restore, touches
    from world import initialize, make_env, state, views

    linear()
    rows = {v["i"]: v for v in read(c / "input/pairs.json")}
    env = make_env(TASK, 10, True)
    try:
        joints = free_joints(env)
        for i in IDS:
            r = rows[i]
            assert r["task"] == TASK and r["target"] == TARGET
            with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as z:
                vals = dict(z)
            with np.load(
                path(c, i, "ticked", 0, 0, "go") / "policy.npz", allow_pickle=False
            ) as z:
                before = z["states"][0]
                digest = z["digests"][0]
            for w in range(1, 5):
                d = area(c, i, w)
                folder = d / "pairs"
                folder.mkdir(exist_ok=True, parents=True)
                if (d / "ready.json").exists():
                    continue
                sim = vals["sim"].copy()
                slices = [joints[x + "_joint0"] for x in (TARGET, other(w))]
                orig = np.stack([sim[-1, q] for q in slices])
                sim[-1] = modified(sim[-1], slices, True)
                assert np.array_equal(sim[:-1], vals["sim"][:-1])
                assert np.array_equal(
                    orig[::-1, :2], np.stack([sim[-1, q] for q in slices])[:, :2]
                )
                restore(env, sim[-1])
                for obj in (TARGET, other(w)):
                    assert not (touches(env, obj) - {"floor"}), (
                        i,
                        w,
                        obj,
                        touches(env, obj),
                    )
                env.seed(2026)
                env.reset()
                obs = initialize(env, sim[-1], vals["pre"][-10:])
                assert np.array_equal(state(obs), before)
                new = hashlib.sha256(views(obs)[::-1].copy().tobytes()).hexdigest()
                assert new != digest
                np.savez_compressed(folder / f"{i:03d}.npz", **{**vals, "sim": sim})
                np.savez_compressed(d / "init.npz", sim=sim, pre_actions=vals["pre"])
                save(
                    d / "ready.json",
                    {"sites_mm": (orig[:, :2] * 1000).tolist(), "digest": new},
                )
                print("ready", i, w, flush=True)
    finally:
        env.close()


def jobs():
    for s in range(3):
        for i in IDS:
            for w in range(1, 5):
                for b in (0, 1):
                    yield i, s, w, b


def live(a):
    import torch

    from coverage_focus import get_focus
    from coverage_light import launch
    from grip_live import run
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    c = a.root
    rows = read(c / "input/pairs.json")
    owners = assignment(rows)
    items = {r["i"]: r for r in rows}
    k = a.mode
    nets = [Captured(get_focus(c / "fit" / k, "only8", s)) for s in SEEDS]
    conn, proc = launch(a.simulator)
    try:
        for i, s, w, b in list(jobs())[a.worker - 1 :: a.count]:
            d = area(c, i, w)
            check = read(d / "ready.json")
            a.inp = a.dest = d
            label = name(k, s, w, b)
            if (d / label / "complete.json").exists():
                continue
            src = c / f"worker{owners[i]}/capture"
            a.names = [label]
            text = message(items, i, w * b, "go")
            cache = None
            if k == "seconds":
                h = captured(c, f"linear{i:03d}_{name('ticked', 0, w, b)}_000")
                cache = h, check["digest"]
            run(
                a,
                conn,
                {**items[i], "original": None},
                nets[s],
                {label: text},
                series_steps=140,
                linear_png=True,
                image_every=10,
                history_dir=src,
                fixed_context=cache,
                elapsed=True,
            )
            with np.load(d / label / "policy.npz", allow_pickle=False) as z:
                assert z["digests"][0] == check["digest"]
                h = captured(c, f"linear{i:03d}_{name('ticked', 0, w, b)}_000")
                assert np.array_equal(z["last"][0], h[0])
                if k == "ticked":
                    assert np.array_equal(h, captured(c, f"linear{i:03d}_{label}_000"))
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
        assert all(
            (area(c, i, w) / name(k, s, w, b) / "complete.json").exists()
            for i, s, w, b in list(jobs())[a.worker - 1 :: a.count]
        )
        print("done", k, flush=True)
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def evaluate(env, folder, w, swap, sites):
    from contact import free_joints
    from grip_grid import physical
    from tail_goals import finger_contact, restore, touches

    with np.load(folder / "sim.npz", allow_pickle=False) as z:
        track = z["motion"]
        poses = z["poses"]
        assert len(track) == 701 and len(poses) == 141 and np.isclose(z["dt"], 0.02)
    names = ("butter_1", TARGET, other(w))
    joints = free_joints(env)
    actual = 1000 * np.stack([track[0, joints[k + "_joint0"]][:2] for k in names[1:]])
    assert np.allclose(actual, sites[::-1] if swap else sites, atol=1e-6, rtol=0)
    hits = np.zeros((701, 3), bool)
    for step, v in enumerate(track):
        restore(env, v)
        for q, obj in enumerate(names):
            hits[step, q] = finger_contact(touches(env, obj))
    assert hits[0].tolist() == [True, False, False]
    last = int(np.flatnonzero(hits[:, 0])[-1])
    times = []
    for u in hits[:, 1:].T:
        ticks = np.flatnonzero(u)
        times.append(int(ticks[0] * 20) if len(ticks) else None)
    result = [physical(env, obj, track[::5])["outcome"] for obj in names]
    # Distance to the two original XY sites, even if the corresponding items move afterwards.
    hand = poses[last // 5 + 1 :, :2] * 1000
    gaps = None
    if len(hand):
        dist = np.linalg.norm(hand[:, None] - sites[None, :], axis=-1)
        gaps = dist.min(0).round(5).tolist()
    return {
        "first": result[0],
        "in": [q == "in" for q in result[1:]],
        "touch_ms": times,
        "n_touch": hits[:, 1:].sum(0).tolist(),
        "butter_last": last * 20,
        "site_gap_mm": gaps,
    }


def judge(a):
    from tail_replay import replay
    from world import make_env

    c = a.root
    env = make_env(TASK, 10, False)
    try:
        for i, s, w, b in list(jobs())[a.worker - 1 :: a.count]:
            d = area(c, i, w)
            sites = np.array(read(d / "ready.json")["sites_mm"])
            with np.load(d / "init.npz", allow_pickle=False) as z:
                start = z["sim"][-1]
                past = z["pre_actions"][-10:]
            for k in ARMS:
                label = name(k, s, w, b)
                orig = path(c, i, k, s, w * b, "go")
                physical = d / ("repeat" + label)
                physical.mkdir(exist_ok=True)
                if a.mode == "physics":
                    if (physical / "score.json").exists():
                        continue
                    with np.load(orig / "policy.npz", allow_pickle=False) as z:
                        cmds = z["actions"]
                        assert np.array_equal(cmds, z["predictions"])
                    if not (physical / "sim.npz").exists():
                        replay(env, start, past, cmds, physical / "sim.npz")
                    save(
                        physical / "score.json",
                        {
                            "original": evaluate(env, orig, w, False, sites),
                            "replayed": evaluate(env, physical, w, True, sites),
                        },
                    )
                else:
                    dest = d / label
                    if (dest / "position.json").exists() or not (
                        dest / "complete.json"
                    ).exists():
                        continue
                    save(dest / "position.json", evaluate(env, dest, w, True, sites))
                print(i, s, w, b, k, flush=True)
    finally:
        env.close()


def compact(c):
    from coverage_handoff import cutoffs

    out = []
    for i, s, w, b in jobs():
        d = area(c, i, w)
        scene = read(d / "ready.json")
        with (
            np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as z,
            np.load(d / "init.npz", allow_pickle=False) as u,
        ):
            assert np.array_equal(u["sim"][:-1], z["sim"][:-1]) and np.array_equal(
                u["pre_actions"], z["pre"]
            )
            assert np.count_nonzero(u["sim"][-1] != z["sim"][-1]) in (2, 4)
            start = u["sim"][-1]
            tick = cutoffs(z)["reach"]
        h0 = captured(c, f"linear{i:03d}_{name('ticked', 0, w, b)}_000")
        for k in ARMS:
            label = name(k, s, w, b)
            orig = path(c, i, k, s, w * b, "go")
            dest = d / label
            control = d / ("repeat" + label)
            assert read(dest / "complete.json")["n"] == 140
            with (
                np.load(dest / "policy.npz", allow_pickle=False) as z,
                np.load(orig / "policy.npz", allow_pickle=False) as p,
                np.load(dest / "sim.npz", allow_pickle=False) as u,
                np.load(control / "sim.npz", allow_pickle=False) as q,
            ):
                assert np.array_equal(
                    z["actions"], z["predictions"]
                ) and np.array_equal(z["states"], u["poses"][:-1])
                assert np.array_equal(z["states"][0], p["states"][0])
                assert np.allclose(u["motion"][0], start, atol=1e-9, rtol=0)
                assert np.array_equal(q["motion"][0], u["motion"][0])
                assert (
                    z["digests"][0] == scene["digest"]
                    and p["digests"][0] != scene["digest"]
                )
                if k == "ticked":
                    h = np.stack(
                        [
                            captured(c, f"linear{i:03d}_{label}_{t:03d}")
                            for t in range(0, 140, 10)
                        ]
                    )
                    assert np.array_equal(h0, h[0])
                    assert np.array_equal(z["last"], h[:, 0].repeat(10, axis=0))
                else:
                    assert np.array_equal(z["last"], h0[:1].repeat(140, axis=0))
            v = read(control / "score.json")
            if b:
                initial = read(c / "alt_targets" / (f"{i:03d}_" + orig.name + ".json"))
                for k1, k2 in (("in", "inside"), ("n_touch", "hits")):
                    assert v["original"][k1] == [initial[k2][q] for q in (0, w)]
            first_command = []
            sites = np.array(scene["sites_mm"])
            for arm, run in (("original", orig), ("swapped", dest)):
                with (
                    np.load(run / "sim.npz", allow_pickle=False) as sim,
                    np.load(run / "policy.npz", allow_pickle=False) as p,
                ):
                    xy = sim["poses"][tick, :2] * 1000
                    gap = np.linalg.norm(xy - sites, axis=1)
                    first_command.append(p["actions"][0].copy())
                    fields = (
                        v[arm]
                        if arm == "original"
                        else v.setdefault("swapped", read(dest / "position.json"))
                    )
                    fields["at_demo_close_mm"] = gap.round(5).tolist()
            diffs = []
            if b:
                for u1, ref in zip(
                    first_command,
                    (path(c, i, k, s, 0, "go"), d / name(k, s, w, 0)),
                    strict=True,
                ):
                    with np.load(ref / "policy.npz", allow_pickle=False) as p:
                        diffs.append(
                            float(np.linalg.norm(u1[:3] - p["actions"][0, :3]))
                        )
            out.append(
                {
                    "i": i,
                    "seed": s,
                    "arm": k,
                    "alternative": w,
                    "ask_other": bool(b),
                    "sites_mm": sites.round(4).tolist(),
                    "close_ms": 100 * tick,
                    "change_xyz": diffs,
                    **v,
                }
            )
    assert len(out) == 144
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("initial", "ticked", "seconds", "physics", "score"))
    for arg in ("root", "simulator", "capture", "model"):
        p.add_argument("--" + arg, type=Path, required=arg == "root")
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.count:
        raise ValueError("Invalid run")
    if a.mode == "initial":
        initial(a.root)
    elif a.mode in ARMS:
        live(a)
    else:
        judge(a)
