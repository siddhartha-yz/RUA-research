"""Train with re-rendered, serially encoded views at every second, not just the first.

Training uses the two recorded branches of the 19 training IDs only. All autonomous
trials see actual camera frames. Diagnostic replay of demonstration inputs is separate.
"""

import argparse
import hashlib
import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_focus import SEEDS
from coverage_run import FIRST_SEED, assignment

ARMS = ("stay", "go")
REPLACED = ("rendered", "fullview")


def capture_dir(c, i, owners):
    return c / f"worker{owners[i]}/capture"


def photo(a):
    from coverage_colors import linear
    from world import initialize, make_env, state, views

    c = a.root
    linear()
    ready = {
        x["i"]: x["digest"]
        for x in read(c / "colors/audit.json")["rows"]
        if x["mode"] == "linear"
    }
    out = c / "route_rgb"
    out.mkdir(exist_ok=True)
    rows = read(c / "input/pairs.json")
    task = env = None
    try:
        for row in sorted(rows, key=lambda r: (r["task"], r["i"])):
            if row["division"] != "train":
                continue
            i = row["i"]
            stem = f"{i:03d}"
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, True)
            for b, arm in enumerate(ARMS):
                dest = out / (stem + arm + ".npz")
                if dest.exists():
                    continue
                env.seed(2026)
                env.reset()
                with (
                    np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as q,
                    np.load(
                        c / f"demos/{stem}/demo{arm}/sim.npz", allow_pickle=False
                    ) as z,
                ):
                    obs = initialize(env, q["sim"][-1], q["pre"][-10:])
                    actions = q[f"a{b}"]
                    poses = z["poses"]
                    physics = z["motion"]
                frames = []
                assert len(actions) % 10 == 0 and len(actions) + 1 == len(poses)
                for t, cmd in enumerate(actions):
                    assert np.array_equal(state(obs), poses[t])
                    assert np.array_equal(env.get_sim_state(), physics[t * 5])
                    if t % 10 == 0:
                        frames.append(views(obs)[::-1].copy())
                    obs, *_ = env.step(cmd.copy())
                assert np.array_equal(state(obs), poses[-1])
                assert np.array_equal(env.get_sim_state(), physics[-1])
                assert hashlib.sha256(frames[0].tobytes()).hexdigest() == ready[i]
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, pixels=np.stack(frames))
                tmp.rename(dest)
                print("replayed", i, arm, len(frames), flush=True)
    finally:
        if env is not None:
            env.close()


def encode(a):
    from PIL import Image

    from encode import pack_unfiltered
    from grip_query import Observe

    c = a.root
    rows = read(c / "input/pairs.json")
    owners = assignment(rows)
    out = c / "route_h"
    out.mkdir(exist_ok=True)
    obs = Observe(a.model, a.capture)
    try:
        for r in rows:
            if r["division"] != "train":
                continue
            i = r["i"]
            stem = f"{i:03d}"
            for b, arm in enumerate(ARMS):
                dest = out / (stem + arm + ".npy")
                if dest.is_file():
                    continue
                with np.load(c / f"route_rgb/{stem}{arm}.npz", allow_pickle=False) as f:
                    pixels = f["pixels"]
                assert pixels.shape == (r["paths"][b]["n"] // 10, 200, 400, 3)
                hs = []
                for t, frame in enumerate(pixels):
                    tag = f"route{stem}_{arm}_{t:03d}"
                    path = a.capture / (tag + ".npy")
                    if not path.is_file():
                        obs.request(
                            tag,
                            pack_unfiltered(Image.fromarray(frame)),
                            r["initial"],
                            r["new"] if b else "",
                        )
                    h = np.load(path, allow_pickle=False)
                    assert h.shape == (9, 2048) and np.isfinite(h).all()
                    hs.append(h)
                check = capture_dir(c, i, owners) / f"linear{stem}_s2slow{arm}_000.npy"
                assert np.array_equal(hs[0], np.load(check, allow_pickle=False))
                tmp = dest.with_suffix(".tmp.npy")
                np.save(tmp, np.stack(hs), allow_pickle=False)
                tmp.rename(dest)
                print("encoded", i, arm, len(hs), flush=True)
    finally:
        obs.s.close()


def train_aligned(a, variant="fullview", seeds=SEEDS):
    import torch

    from coverage_fit import train
    from coverage_focus import dataset

    c = a.root
    a.inp = c / "input"
    a.fit = c / "fit"
    bank, dev, norm = dataset(a)
    assert variant in ("fullview", "fixed", "seconds", "ticked")
    constant = variant in ("fixed", "seconds")
    clock = variant in ("seconds", "ticked")
    time_input = bank.age.clone()
    ids = {
        r["id"]: r["i"]
        for r in read(c / "input/pairs.json")
        if r["division"] == "train"
    }
    assert len(ids) == 19 and set(ids) == set(bank.early.keys)
    replacement = bank.features.clone()
    assert replacement.dtype == torch.float16
    chosen = []
    audit = []
    for ix, key in enumerate(bank.early.keys):
        i = ids[key]
        for b, arm in enumerate(ARMS):
            start = int(bank.starts[ix, b])
            n = int(bank.lengths[ix, b])
            assert n % 10 == 0
            indices = bank.context[start : start + n]
            assert torch.equal(indices, indices[::10].repeat_interleave(10))
            v = np.load(c / f"route_h/{i:03d}{arm}.npy", allow_pickle=False)
            assert v.shape == (n // 10, 9, 2048) and np.isfinite(v).all()
            if constant:
                v = np.repeat(v[:1], len(v), axis=0)
            age = time_input[start : start + n]
            # Match the Python tick/K conversion used in the live controller,
            # without a CUDA multiply by a rounded reciprocal of 10.
            assert torch.equal(age, age.new_tensor([(t % 10) / 10 for t in range(n)]))
            if clock:
                age.copy_(age.new_tensor([t / 10 for t in range(n)]))
            h = torch.as_tensor(v, device=replacement.device, dtype=replacement.dtype)
            idx = indices[::10]
            same = (h == bank.features[idx]).flatten(1).all(1)
            replacement[idx] = h
            chosen.extend(idx.tolist())
            audit.append({"i": i, "arm": arm, "identical": same.tolist()})
    assert len(chosen) == len(set(chosen))
    diff = (replacement != bank.features).flatten(1).any(1)
    diff[chosen] = False
    assert not diff.any()
    nxt = replace(
        bank,
        features=replacement,
        age=time_input,
        early=replace(bank.early, c=bank.early.c.clone()),
    )
    nxt.early.c[:, 1:] = replacement[bank.context[bank.starts]]
    assert torch.equal(nxt.early.c[:, 0], bank.early.c[:, 0])
    dest = a.fit / variant
    dest.mkdir(exist_ok=True)
    if not (dest / "source.json").exists():
        save(dest / "source.json", audit)
    assert read(dest / "source.json") == audit
    for seed in seeds:
        check = (
            a.fit
            / ("rendered" if variant == "fullview" else "fullview")
            / f"focus_{seed}"
        )
        path = dest / f"focus_{seed}"
        if not (path / "done.json").exists():
            train(nxt, dev, 160, seed, dest, None, shared_norm=norm)
        for step in (2000, 8000):
            with (
                np.load(path / f"sample_{step}.npz", allow_pickle=False) as f,
                np.load(check / f"sample_{step}.npz", allow_pickle=False) as old,
            ):
                assert np.array_equal(f["keys"], old["keys"]) and np.array_equal(
                    f["counts"], old["counts"]
                )
            first, all_views = [
                torch.load(p / f"{step}.pt", weights_only=True, map_location="cpu")
                for p in (check, path)
            ]
            for k in ("cm", "cs", "lm", "ls", "am", "ass", "freq", "slot_t"):
                assert torch.equal(first[k], all_views[k])
            assert any(not torch.equal(first[k], all_views[k]) for k in first)
        print(variant, seed, flush=True)


def live(a):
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
    net = Captured(get_focus(c / "fit/fullview", "only8", FIRST_SEED))
    rng = random.Random(13773)
    conn, proc = launch(a.simulator)
    try:
        for row in sorted(rows, key=lambda r: (r["task"], r["i"])):
            i = row["i"]
            stem = f"{i:03d}"
            a.dest = c / "route" / stem
            a.dest.mkdir(parents=True, exist_ok=True)
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                label = "fullview" + arm
                if (a.dest / label / "complete.json").exists():
                    continue
                a.names = [label]
                past = capture_dir(c, i, owners)
                run(
                    a,
                    conn,
                    {**row, "original": None},
                    net,
                    {label: row["new"] if arm == "go" else ""},
                    series_steps=140 if arm == "go" else 60,
                    linear_png=True,
                    image_every=10,
                    history_dir=past,
                )
                observed = np.load(
                    a.capture / f"linear{stem}_{label}_000.npy", allow_pickle=False
                )
                first = np.load(
                    past / f"linear{stem}_s2slow{arm}_000.npy", allow_pickle=False
                )
                assert np.array_equal(observed, first)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def captured(c, key):
    files = [c / f"worker{n}/capture/{key}.npy" for n in range(1, 4)]
    matches = [p for p in files if p.is_file()]
    assert len(matches) == 1, (key, len(matches))
    return np.load(matches[0], allow_pickle=False)


def diagnostic(c, row, tag, h):
    from coverage_feedback import name
    from coverage_sources import cosine

    i = row["i"]
    stem = f"{i:03d}"
    n = row["paths"][1]["n"]
    with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as z:
        prior = z["pre"][-1]
        prev_pose = z["hist"][-2]
    ref = c / f"demos/{stem}/demogo"
    live = c / ("refresh" if tag == "rendered" else "route") / stem / (tag + "go")
    with np.load(ref / "sim.npz", allow_pickle=False) as d:
        teacher = d["poses"]
    u = captured(c, f"linear{stem}_{tag}go_010")
    data = {
        "one_second_cosine": [
            round(cosine(a, b), 7) for a, b in ((h[1, 0], u[0]), (h[1, 1:], u[1:]))
        ]
    }
    trials = {}
    with np.load(live / "policy.npz", allow_pickle=False) as p:
        assert np.array_equal(p["last"][10], u[0])
        expect = p["actions"][:n]
    for mode in ("path", "self"):
        folder = name(c, i, tag, mode)
        commands = np.load(folder / "issued.npy", allow_pickle=False)
        assert commands.shape == (n, 7) and np.isfinite(commands).all()
        d = data[mode] = read(folder / "score.json")
        assert d["n"] == n and np.array_equal(commands[:10], expect[:10])
        with np.load(folder / "sim.npz", allow_pickle=False) as q:
            pose = trials[mode] = q["poses"]
            if mode == "self":
                assert np.array_equal(commands, expect)
                with np.load(live / "sim.npz", allow_pickle=False) as f:
                    assert np.array_equal(pose, f["poses"][: n + 1])
                    assert np.array_equal(q["motion"], f["motion"][: 5 * n + 1])
            else:
                state = pose[:-1]
                last = np.vstack([prev_pose, pose[: n - 1]])
                prev = np.vstack([prior, commands[:-1]])
                loc = np.concatenate(
                    [state, prev, state[:, :3] - last[:, :3]], axis=-1
                ).astype("float32")
                assert np.array_equal(
                    loc, np.load(folder / "local.npy", allow_pickle=False)
                )
            delta = np.linalg.norm(teacher[:, :3] - pose[:, :3], axis=1) * 1000
            assert round(float(delta[10]), 5) == d["at_1s_mm"]
            d["at_2s_mm"] = round(float(delta[20]), 5)
            d["distance_each_second_mm"] = delta[::10].round(5).tolist()
    assert np.array_equal(trials["path"][:11], trials["self"][:11])
    return data


def compact(c, rows):
    from coverage_extract import record

    result = []
    checks = []
    ids = {row["i"] for row in rows if row["division"] == "train"}
    location = read(c / "locations.json")
    folder = c / "fit/fullview"
    audit = read(folder / "source.json")
    assert (
        len(ids) == 19
        and len(audit) == 38
        and {(x["i"], x["arm"]) for x in audit} == {(i, b) for i in ids for b in ARMS}
    )
    for seed in SEEDS:
        src = folder / f"focus_{seed}"
        other = c / f"fit/rendered/focus_{seed}"
        info = read(src / "done.json")
        meta = info["checks"][-1]
        assert (
            info["pairs"] == 19
            and meta["step"] == 8000
            and info["parameters"] == 1163687
        )
        with (
            np.load(src / "sample_8000.npz", allow_pickle=False) as p,
            np.load(other / "sample_8000.npz", allow_pickle=False) as q,
        ):
            assert np.array_equal(p["keys"], q["keys"]) and np.array_equal(
                p["counts"], q["counts"]
            )
            assert {r["id"] for r in rows if r["i"] in ids} == set(p["keys"].tolist())
            beyond = int(p["counts"][:, 1:3, 10:].sum())
        checks.append(
            {
                "seed": seed,
                "dev": meta["dev"],
                "seconds": meta["seconds"],
                "beyond_first": beyond,
            }
        )
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        r = {"i": i, "fullview": {}}
        arm = r["fullview"]
        hands = []
        for pos, branch in enumerate(ARMS):
            n = 60 if branch == "stay" else 140
            label = "fullview" + branch
            current = c / f"route/{stem}/{label}"
            v = arm[branch] = record(stem + "/" + label, c / "route", c / "routed", n)
            initial = captured(c, f"linear{stem}_{label}_000")
            assert np.array_equal(
                initial, captured(c, f"linear{stem}_s2slow{branch}_000")
            )
            with (
                np.load(current / "policy.npz", allow_pickle=False) as p,
                np.load(current / "sim.npz", allow_pickle=False) as z,
                np.load(
                    c / f"refresh/{stem}/rendered{branch}/policy.npz",
                    allow_pickle=False,
                ) as ref,
            ):
                for k in ("digests", "states", "last"):
                    assert np.array_equal(p[k][0], ref[k][0])
                assert np.array_equal(p["states"], z["poses"][:-1])
                assert np.array_equal(p["last"], p["last"][::10].repeat(10, axis=0))
                assert np.array_equal(p["last"][0], initial[0])
                hands.append(p["states"][10, :3])
                if branch == "go":
                    ix = location[row["task"]][row["object"] + "_joint0"]
                    with np.load(c / f"origins/{stem}.npz", allow_pickle=False) as src:
                        home = src["state"][0, ix : ix + 3]
                        assert np.allclose(
                            z["motion"][0], src["state"][-1], atol=1e-9, rtol=0
                        )
                    x = z["motion"][:, ix : ix + 3]
                    v["gap_mm"] = round(
                        float(1000 * np.linalg.norm(x[-1, :2] - home[:2])), 4
                    )
                    v["height_mm"] = round(
                        float(1000 * (x[v["held_last_ms"] // 20, 2] - home[2])), 4
                    )
                    with np.load(
                        c / f"demos/{stem}/demogo/sim.npz", allow_pickle=False
                    ) as d:
                        v["start_errors_mm"] = (
                            (
                                1000
                                * np.linalg.norm(
                                    z["poses"][:21, :3] - d["poses"][:21, :3], axis=1
                                )
                            )
                            .round(5)
                            .tolist()
                        )
            if i in ids:
                h = np.load(c / f"route_h/{stem}{branch}.npy", allow_pickle=False)
                assert h.shape == (row["paths"][pos]["n"] // 10, 9, 2048)
                assert np.array_equal(initial, h[0])
                if branch == "go":
                    r["diagnostic"] = {
                        tag: diagnostic(c, row, tag, h) for tag in REPLACED
                    }
        arm["mm"] = round(float(np.linalg.norm(hands[0] - hands[1]) * 1000), 5)
        result.append(r)
    return {"audit": audit, "checks": checks, "cases": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "data",
        "features",
        "pack",
        "tail",
        "capture",
        "model",
        "simulator",
    ):
        p.add_argument("--" + k, type=Path, required=k == "root")
    p.add_argument("phase", choices=("photo", "encode", "train", "live"))
    if not __debug__:
        raise ValueError("Enable assertions")
    a = p.parse_args()
    {"photo": photo, "encode": encode, "train": train_aligned, "live": live}[a.phase](a)


if __name__ == "__main__":
    main()
