"""Replication with two other training seeds. Wording and alternative objects are separate diagnostics."""

import argparse
import re
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_focus import SEEDS
from coverage_route import captured
from coverage_run import assignment

ARMS = ("fullview", "fixed", "ticked", "seconds")
EXTRA = ("orange juice", "chocolate pudding", "bbq sauce", "ketchup")
TARGET = "tomato_sauce_1"
IDS = (24, 27, 30)


def identity(k, j, w, b):
    return f"check{k}{j}x{w}{b}"


def jobs(rows, which, part):
    # The private services use independent roots for recordings.
    # Camera jobs always generate the normal first observation from the current simulator.
    seed = part
    assert seed in (1, 2)
    if which == "challenge":
        for j, i in enumerate(IDS):
            for s in range(3):
                if (3 * j + s) % 2 + 1 != part:
                    continue
                conditions = (
                    list(range(1, 5))
                    + ([5] if i in (27, 30) else [])
                    + ([6] if s == 0 else [])
                )
                for w in conditions:
                    for k in ("ticked", "seconds"):
                        yield i, k, s, w, "go"
    else:
        assert which in ("fresh", "frozen")
        keys = ("fullview", "ticked") if which == "fresh" else ("fixed", "seconds")
        for r in sorted(rows, key=lambda z: (z["task"], z["i"])):
            for k in keys:
                for b in ("go", "stay"):
                    yield r["i"], k, seed, 0, b


def message(items, i, w, b):
    r = items[i]
    if not w:
        return r["new"] if b == "go" else ""
    assert i in IDS and r["object"] == "butter_1" and r["target"] == TARGET
    assert r["new"].count("tomato sauce") == 1 and b == "go"
    if 1 <= w <= 4:
        return r["new"].replace("tomato sauce", EXTRA[w - 1])
    if w == 5:
        assert i in (27, 30)
        q = items[57 - i]
        assert q["initial"] == r["initial"] and q["new"] != r["new"]
        assert re.findall("[a-z]+", q["new"].lower()) == re.findall(
            "[a-z]+", r["new"].lower()
        )
        return q["new"]
    assert w == 6
    return r["new"]


def path(c, i, k, j, w, b):
    if j == 0 and w == 0:
        return c / ("route" if k == "fullview" else "anchor") / f"{i:03d}" / (k + b)
    return c / "confirm" / f"{i:03d}" / identity(k, j, w, b)


def check_repeat(c, i, k):
    x = path(c, i, k, 0, 0, "go")
    y = path(c, i, k, 0, 6, "go")
    for name, fields in (
        ("policy", ("actions", "states", "predictions", "digests", "last")),
        ("sim", ("motion", "poses")),
    ):
        with (
            np.load(x / (name + ".npz"), allow_pickle=False) as p,
            np.load(y / (name + ".npz"), allow_pickle=False) as q,
        ):
            for f in fields:
                assert np.array_equal(p[f], q[f]), (i, k, f)


def run_live(a):
    import torch

    from coverage_focus import get_focus
    from coverage_light import launch
    from grip_live import run
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    c = a.root
    a.inp = c / "input"
    rows = read(a.inp / "pairs.json")
    owners = assignment(rows)
    items = {r["i"]: r for r in rows}
    samples = list(jobs(rows, a.mode, a.part))
    print("pending set", len(samples), flush=True)
    nets = {
        (k, j): Captured(get_focus(c / "fit" / k, "only8", SEEDS[j]))
        for k, j in sorted({(k, j) for _, k, j, _, _ in samples})
    }
    conn, proc = launch(a.simulator)
    try:
        for i, k, j, w, b in samples:
            stem = f"{i:03d}"
            r = items[i]
            a.dest = c / "confirm" / stem
            a.dest.mkdir(exist_ok=True, parents=True)
            label = identity(k, j, w, b)
            folder = a.dest / label
            if (folder / "complete.json").exists():
                continue
            a.names = [label]
            text = message(items, i, w, b)
            source = c / f"worker{owners[i]}/capture"
            with np.load(
                c / f"light/{stem}/s2slow{b}/policy.npz", allow_pickle=False
            ) as p:
                digest = str(p["digests"][0])
            active = k in ("ticked", "fullview")
            cached = None
            if not active:
                # The flicker-free control uses the matching first image of the active camera run.
                if w:
                    key = f"linear{stem}_{identity('ticked', j, w, b)}_000"
                    h = captured(c, key)
                else:
                    h = np.load(
                        source / f"linear{stem}_s2slow{b}_000.npy", allow_pickle=False
                    )
                cached = h, digest
            run(
                a,
                conn,
                {**r, "original": None},
                nets[k, j],
                {label: text},
                series_steps=140 if b == "go" else 60,
                linear_png=True,
                image_every=10,
                history_dir=source,
                fixed_context=cached,
                elapsed=k in ("ticked", "seconds"),
            )
            if active:
                h = np.load(
                    a.capture / f"linear{stem}_{label}_000.npy", allow_pickle=False
                )
                if w in (0, 6):
                    assert np.array_equal(
                        h,
                        np.load(
                            source / f"linear{stem}_s2slow{b}_000.npy",
                            allow_pickle=False,
                        ),
                    )
            with np.load(folder / "policy.npz", allow_pickle=False) as z:
                assert z["digests"][0] == digest and np.array_equal(h[0], z["last"][0])
            if w == 6:
                check_repeat(c, i, k)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
        assert all((path(c, *sample) / "complete.json").exists() for sample in samples)
        print("complete set", len(samples), flush=True)
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def targets(c):
    """Score all five possible second objects, with no access by the controller."""
    from contact import free_joints
    from grip_grid import physical
    from tail_goals import finger_contact, restore, touches
    from world import make_env

    dest = c / "alt_targets"
    dest.mkdir(exist_ok=True)
    rows = read(c / "input/pairs.json")
    objects = (TARGET, *(x.replace(" ", "_") + "_1" for x in EXTRA))
    assert {r["task"] for r in rows if r["i"] in IDS} == {"libero_object/t06"}
    env = make_env("libero_object/t06", 10, False)
    try:
        assert all(obj + "_joint0" in free_joints(env) for obj in objects)
        for part in (1, 2):
            for i, k, j, w, b in jobs(rows, "challenge", part):
                if w > 4:
                    continue
                label = identity(k, j, w, b)
                out = dest / (f"{i:03d}_" + label + ".json")
                if out.exists():
                    continue
                base = path(c, i, k, j, w, b)
                assert read(base / "complete.json")["n"] == 140
                with np.load(base / "sim.npz", allow_pickle=False) as z:
                    track = z["motion"]
                    assert len(track) == 701 and np.isclose(float(z["dt"]), 0.02)
                restore(env, track[0])
                assert all(
                    not env.env._eval_predicate(["in", obj, "basket_1_contain_region"])
                    for obj in objects
                )
                hits = np.zeros((len(track), len(objects)), bool)
                lifts = np.zeros_like(hits)
                for step, state in enumerate(track):
                    restore(env, state)
                    for idx, obj in enumerate(objects):
                        near = touches(env, obj)
                        hits[step, idx] = finger_contact(near)
                        lifts[step, idx] = hits[step, idx] and "floor" not in near
                ans = {
                    "hits": hits.sum(0).tolist(),
                    "lifts": lifts.sum(0).tolist(),
                    "inside": [
                        physical(env, obj, track[::5])["outcome"] == "in"
                        for obj in objects
                    ],
                }
                assert not hits[0].any()
                tmp = out.with_suffix(".tmp")
                save(tmp, ans)
                tmp.rename(out)
                print(
                    i, k, j, w, int(ans["inside"][w]), int(ans["inside"][0]), flush=True
                )
    finally:
        env.close()
    assert len(list(dest.glob("*.json"))) == 72


def compact(c, rows):
    from coverage_extract import record

    index = {r["i"]: r for r in rows}
    location = read(c / "locations.json")
    present = {p.name.rsplit("_", 1)[0] for p in c.glob("worker?/capture/linear*.npy")}
    out = []
    for mode in ("fresh", "frozen", "challenge"):
        for part in (1, 2):
            for i, k, j, w, b in jobs(rows, mode, part):
                r = index[i]
                stem = f"{i:03d}"
                label = identity(k, j, w, b)
                n = 60 if b == "stay" else 140
                cur = path(c, i, k, j, w, b)
                assert read(cur / "complete.json")["name"] == label
                message(index, i, w, b)
                score = record(stem + "/" + label, c / "confirm", c / "confirmed", n)
                result = {
                    "i": i,
                    "arm": k,
                    "seed": j,
                    "variant": w,
                    "branch": b,
                    "success": score["success"],
                }
                with (
                    np.load(
                        path(c, i, k, 0, 0, b) / "policy.npz", allow_pickle=False
                    ) as base,
                    np.load(cur / "policy.npz", allow_pickle=False) as p,
                    np.load(cur / "sim.npz", allow_pickle=False) as z,
                ):
                    assert np.array_equal(p["states"], z["poses"][:-1])
                    assert np.array_equal(p["states"][0], base["states"][0])
                    assert p["digests"][0] == base["digests"][0]
                    if w in (0, 6):
                        assert np.array_equal(p["last"][0], base["last"][0])
                    prefix = f"linear{stem}_{label}"
                    ref = captured(c, f"linear{stem}_s2slow{b}_000")
                    if k in ("ticked", "fullview"):
                        values = np.stack(
                            [captured(c, prefix + f"_{t:03d}") for t in range(0, n, 10)]
                        )
                        assert np.array_equal(
                            p["last"], values[:, 0].repeat(10, axis=0)
                        )
                        if w in (0, 6):
                            assert np.array_equal(values[0], ref)
                        else:
                            assert not np.array_equal(values[0], ref)
                    else:
                        assert prefix not in present
                        if w:
                            ref = captured(
                                c, f"linear{stem}_{identity('ticked', j, w, b)}_000"
                            )
                        assert np.array_equal(p["last"], ref[:1].repeat(n, axis=0))
                    if w == 6:
                        check_repeat(c, i, k)
                    if b == "go":
                        ix = location[r["task"]][r["object"] + "_joint0"]
                        with np.load(
                            c / f"origins/{stem}.npz", allow_pickle=False
                        ) as h:
                            gap = 1000 * np.linalg.norm(
                                z["motion"][-1, ix : ix + 2]
                                - h["state"][0, ix : ix + 2]
                            )
                        result.update(
                            first_out=score["first"]["outcome"] == "out",
                            first_in=score["first"]["outcome"] == "in",
                            gap_mm=round(float(gap), 5),
                            second_touch=score["contact_ms"][0] > 0,
                            second_lift=score["contact_off_floor_ms"][0] > 0,
                            second_in=score["second"]["outcome"] == "in",
                        )
                        assert result["success"] == (
                            result["first_out"] and result["second_in"]
                        )
                        if 1 <= w <= 4:
                            alt = read(
                                c / "alt_targets" / (stem + "_" + label + ".json")
                            )
                            assert (
                                alt["hits"][0] == score["contact_ms"][0]
                                and alt["lifts"][0] == score["contact_off_floor_ms"][0]
                            )
                            assert alt["inside"][0] == result["second_in"]
                            result["objects"] = alt
                out.append(result)
    assert len(out) == 602
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fresh", "frozen", "challenge", "targets"))
    for key in ("root", "simulator", "capture", "model"):
        p.add_argument("--" + key, type=Path, required=key == "root")
    p.add_argument("--part", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    if a.mode == "targets":
        targets(a.root)
    else:
        run_live(a)
