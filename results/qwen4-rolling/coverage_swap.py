"""Exchange two objects inside LIBERO and test which way the hand and the language answer move.

These are one-second diagnostics on the 30 multibranch scenes. No retraining.
No goal or simulator state reaches the policy except in the labelled position control.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from coverage_cases import read, save

PAIRS = ((0, 1), (0, 2), (1, 2))
MODELS = ("repair", "three", "xy")
RUNS = ("original", "move", "physics")


def records(c):
    items = read(c / "names_in/items.json")
    places = read(c / "places/points.json")
    specs = read(c / "place_in/index.json")
    out = []
    for i, (row, p, s) in enumerate(zip(items, places, specs, strict=True)):
        assert s["i"] == p["i"] == i
        for m, (u, v) in enumerate(PAIRS):
            if row["goals"][u][1] != row["goals"][v][1]:
                continue
            assert row["goals"][u][1] == "in the basket"
            axis = int(np.argmax(abs(np.subtract(p["xy"][v], p["xy"][u]))))
            out.append(
                {
                    "i": i,
                    "m": m,
                    "ids": (u, v),
                    "tag": f"{i:03d}_{m}",
                    "task": s["task"],
                    "train": row["train"],
                    "names": [s["objects"][t] for t in (u, v)],
                    "axis": axis,
                }
            )
    assert len(out) == 64 and sum(r["train"] for r in out) == 16
    return out


def directory(c, r):
    return c / "swap" / r["tag"]


def modified(state, slices, flip):
    z = state.copy()
    if flip:
        u, v = slices
        z[u][:2], z[v][:2] = state[v][:2], state[u][:2]
        assert np.count_nonzero(z != state) in (2, 4)
    return z


def photos(a):
    from PIL import Image
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix,
        project_points_from_world_to_camera,
    )

    from contact import free_joints
    from coverage_colors import linear
    from tail_goals import restore, touches
    from world import initialize, make_env, state, views

    linear()
    c = a.root
    places = read(c / "places/points.json")
    current = env = None
    with np.load(c / "names_in/data.npz", allow_pickle=False) as z:
        local = z["local"]
    try:
        for r in sorted(records(c), key=lambda q: q["task"]):
            i, _m = r["i"], r["m"]
            d = directory(c, r)
            if (d / "view.json").exists():
                continue
            d.mkdir(exist_ok=True, parents=True)
            if r["task"] != current:
                if env is not None:
                    env.close()
                current = r["task"]
                env = make_env(current, 10, True)
            obj = r["names"]
            joints = free_joints(env)
            slices = [joints[n + "_joint0"] for n in obj]
            with np.load(c / f"place_in/{i:03d}.npz", allow_pickle=False) as z:
                photo, begin = z["image"], z["start"]
            both = []
            starts = []
            for flip in (0, 1):
                pic = modified(photo, slices, flip)
                start = modified(begin, slices, flip)
                starts.append(start)
                restore(env, start)
                near = [sorted(touches(env, n) - {"floor"}) for n in obj]
                h = state(initialize(env, start))
                if not flip:
                    first_hand = h.copy()
                    print(
                        i,
                        "hand abs difference",
                        np.round(abs(h - local[i, :9]), 6),
                        flush=True,
                    )
                else:
                    assert np.array_equal(h, first_hand)
                obs = initialize(env, pic)
                img = views(obs)[::-1]
                cam = get_camera_transform_matrix(env.sim, "agentview", 200, 200)
                xyz = np.stack([pic[k] for k in slices])
                assert np.linalg.norm(np.stack([start[k] for k in slices]) - xyz) < 1e-4
                xy = project_points_from_world_to_camera(xyz, cam, 200, 200)[:, ::-1]
                assert (xy > 0).all() and (xy < 199).all()
                Image.fromarray(img).save(d / f"{flip}.png")
                restore(env, pic)
                geom = env.sim.model
                labels = np.array([geom.body_id2name(n) for n in geom.geom_bodyid])
                seg = env.sim.render(
                    camera_name="agentview", width=200, height=200, segmentation=True
                )[::-1]
                pixels = []
                for n in obj:
                    ids = np.flatnonzero(labels == n + "_main")
                    assert len(ids)
                    mask = (seg[:, :, 0] == 5) & np.isin(seg[:, :, 1], ids)
                    pixels.append(int(mask.sum()))
                if not flip:
                    ref = places[i]
                    assert np.array_equal(xy, np.asarray(ref["xy"])[list(r["ids"])])
                    assert pixels == [ref["pixels"][k] for k in r["ids"]]
                both.append(
                    {
                        "xy": xy.tolist(),
                        "xyz": xyz.tolist(),
                        "pixels": pixels,
                        "near": near,
                        "hand_mm": 1000 * float(np.linalg.norm(h[:3] - local[i, :3])),
                        "contacts": [sorted(touches(env, n) - {"floor"}) for n in obj],
                    }
                )
            v = np.array([q["xyz"] for q in both])
            assert np.array_equal(v[0, :, :2], v[1, ::-1, :2]) and np.array_equal(
                v[0, :, 2], v[1, :, 2]
            )
            np.save(d / "world.npy", np.stack(starts), allow_pickle=False)
            save(d / "view.json", both)
            print(r["tag"], "objects", [q["pixels"] for q in both], flush=True)
    finally:
        if env is not None:
            env.close()


def embed(a):
    from encode import Encoder, load_image

    os.environ["Q4_PNG_FILTER_ZERO"] = "1"
    client = Encoder(a.model)
    c = a.root
    items = read(c / "names_in/items.json")
    cached = {}
    for r in records(c):
        i = r["i"]
        row = items[i]
        d = directory(c, r)
        dst = d / "h.npy"
        if dst.exists():
            continue
        out = []
        assert (d / "view.json").exists()
        for flip in (0, 1):
            pic = load_image(d / f"{flip}.png")
            branch = []
            for k in r["ids"]:
                if not flip and (i, k) in cached:
                    seen, h = cached[i, k]
                    assert np.array_equal(pic, seen)
                else:
                    h, _ = client.get(pic, row["initial"], row["original"][k])
                    if not flip:
                        cached[i, k] = (pic, h)
                branch.append(h)
            assert not np.array_equal(*branch)
            out.append(branch)
        values = np.stack(out)
        assert values.shape == (2, 2, 9, 2048) and not np.array_equal(
            values[0], values[1]
        )
        with (d / "h.part").open("wb") as f:
            np.save(f, values, allow_pickle=False)
        (d / "h.part").rename(dst)
        print("control", r["tag"], flush=True)


def pred(a):
    import torch

    from coverage_change import model
    from coverage_contrast import load
    from coverage_hint import Hint, add_input
    from experiment import noise_bank
    from tail_data import DRAWS, SEEDS

    torch.backends.cuda.matmul.allow_tf32 = False
    c = a.root
    rows = records(c)
    _, data, tr = load(c / "names_in", c / "conditions")
    _, x, age, _ = data
    # Reuse the earlier fit on the 8 train sources. Exchanging xy really swaps the two codes.
    xy = add_input(c, data, tr)[0]["xy"][0][:, 1, :, :, -10:]
    i = torch.tensor([r["i"] for r in rows], device="cuda")
    k = torch.tensor([r["ids"] for r in rows], device="cuda")
    prior = xy[i[:, None], k]
    positions = torch.stack([prior, prior.flip(1)], 1)
    h = torch.as_tensor(
        np.stack(
            [np.load(directory(c, r) / "h.npy", allow_pickle=False) for r in rows]
        ),
        device="cuda",
    )
    assert h.shape == (64, 2, 2, 9, 2048)
    pair = torch.cat([h, positions], -1)
    feature = x[i].repeat_interleave(4, dim=0)
    when = age[i].repeat_interleave(4, dim=0)
    assert len(DRAWS) == 4 and len(SEEDS) == 3
    out = np.empty((64, 3, 3, 4, 2, 2, 10, 7), dtype="float32")
    with torch.inference_mode():
        for b, tag in enumerate(MODELS):
            for j, seed in enumerate(SEEDS):
                net = model(c / "fit", "repair", seed)
                if tag == "xy":
                    net = Hint(net).cuda()
                    path = c / f"hint/xy_{seed}.pt"
                if tag == "three":
                    path = c / f"contrast/three_{seed}.pt"
                if tag != "repair":
                    net.load_state_dict(
                        torch.load(path, map_location="cuda", weights_only=True)
                    )
                net.eval()
                ctx = net.project((pair if tag == "xy" else h).flatten(0, 2))
                for g, draw in enumerate(DRAWS):
                    z = noise_bank(30, "cuda", draw)[i, :10].repeat_interleave(4, dim=0)
                    cmd = net.full(ctx, feature, when, z)
                    out[:, b, j, g] = cmd.reshape(64, 2, 2, 10, 7).cpu().numpy()
                print(tag, seed, flush=True)
    assert np.isfinite(out).all() and abs(out).max() <= 1
    for r, p in zip(rows, out, strict=True):
        dst = directory(c, r) / "commands.npz"
        with dst.open("xb") as f:
            np.savez_compressed(f, cmd=p, models=MODELS, seeds=SEEDS, draws=DRAWS)


def execute(a):
    from world import initialize, make_env, state

    c = a.root
    todo = sorted(records(c), key=lambda x: (x["task"], x["tag"]))[
        a.worker - 1 :: a.count
    ]
    current = env = None
    done = 0
    try:
        for r in todo:
            i = r["i"]
            d = directory(c, r)
            dest = d / "end.npz"
            if dest.exists():
                continue
            if current != r["task"]:
                if env is not None:
                    env.close()
                current = r["task"]
                env = make_env(current, 10, False)
            starts = np.load(d / "world.npy", allow_pickle=False)
            with np.load(c / f"before_turn/{i:03d}.npz", allow_pickle=False) as z:
                pre = z["pre"]
                truth = np.stack([z[f"actual{k}"] for k in r["ids"]])
                assert (pre[:, 6] == -1).all()
            with np.load(d / "commands.npz", allow_pickle=False) as z:
                cmd = z["cmd"]
                assert tuple(z["models"]) == MODELS and cmd.shape == (
                    3,
                    3,
                    4,
                    2,
                    2,
                    10,
                    7,
                )
            ends = np.empty((3, 3, 4, 3, 2, 3), dtype=float)

            def play(seq, layout, starts=starts, pre=pre, env=env):
                env.seed(2026)
                env.reset()
                obs = initialize(env, starts[layout], pre)
                assert np.allclose(
                    env.get_sim_state(), starts[layout], rtol=0, atol=1e-9
                )
                x0 = state(obs)[:3]
                for z in seq:
                    obs, *_ = env.step(z.astype(float).copy())
                return (state(obs)[:3] - x0) * 1000

            demos = np.stack([play(x, 0) for x in truth])
            for b, j, g, k in np.ndindex((3, 3, 4, 2)):
                p = cmd[b, j, g, :, k]
                ends[b, j, g, 0, k] = play(p[0], 0)
                ends[b, j, g, 1, k] = play(p[1], 1)
                ends[b, j, g, 2, k] = play(p[0], 1)
            assert np.isfinite(ends).all()
            with (d / "end.part").open("wb") as f:
                np.savez_compressed(f, ends=ends, demo=demos, models=MODELS, runs=RUNS)
            (d / "end.part").rename(dest)
            print(
                "hand",
                r["tag"],
                round(float(abs(ends[:, :, :, 2] - ends[:, :, :, 0]).max()), 4),
                flush=True,
            )
            done += 1
            if a.limit and done >= a.limit:
                return
    finally:
        if env is not None:
            env.close()


def questions(c, rows):
    from coverage_spatial import prompts

    items = read(c / "names_in/items.json")
    pts = read(c / "places/points.json")
    tasks = [
        v
        for v in prompts(items, pts)
        if v["form"] == "original" and v["kind"] == "explicit"
    ]
    assert len(tasks) == 64 * 4
    for r in rows:
        i, m = r["i"], r["m"]
        views = read(directory(c, r) / "view.json")
        entries = [q for q in tasks if q["i"] == i and q["slot"] == m]
        assert len(entries) == 4
        for layout, v in enumerate(views):
            u, o = [g[r["axis"]] for g in v["xy"]]
            assert u != o
            for j, q in enumerate(entries):
                b = j // 2
                assert q["k"] == r["ids"][b] and q["rev"] == j % 2
                corr = (b ^ (u > o)) ^ q["rev"]
                assert corr == int(q["correct"]) ^ layout
                yield r, layout, b, j % 2, corr, q["prompt"]


def ask(a):
    from grip_query import Observe, picture

    c = a.root
    jobs = records(c)[a.worker - 1 :: a.count]
    obs = Observe(a.model, a.capture)
    items = read(c / "names_in/items.json")
    hist = c / "swap" / f"answers_{a.worker}.jsonl"
    done = set()
    if hist.exists():
        done = {json.loads(line)["name"] for line in hist.read_text().splitlines()}
    try:
        with hist.open("a") as out:
            for r, f, b, rev, corr, prompt in questions(c, jobs):
                i, k = r["i"], r["ids"][b]
                d = directory(c, r)
                key = f"swap_{r['tag']}_{f}_{b}_{rev}"
                if key in done:
                    continue
                # Keep a separate name for any left-over capture on a retry.
                stamp = key
                while (a.capture / (stamp + ".npy")).exists():
                    stamp += "_r"
                pic = picture(d / f"{f}.png")
                result = obs.request(
                    stamp,
                    pic,
                    items[i]["initial"],
                    items[i]["original"][k],
                    prompt,
                    1,
                    True,
                )
                assert result["forced"] and result["len"] == 1
                h = np.load(a.capture / (stamp + ".npy"), allow_pickle=False)
                ref = np.load(d / "h.npy", allow_pickle=False)[f, b]
                assert np.array_equal(h, ref)
                result.update(name=key, capture=stamp, expected=corr, equal=True)
                out.write(json.dumps(result, allow_nan=False) + "\n")
                out.flush()
                done.add(key)
                if len(done) % 8 == 0:
                    print("matched observer", len(done), flush=True)
        assert len(done) == 8 * len(jobs)
    finally:
        obs.s.close()


def compact(c, include_language=True):
    # Questions are regenerated to audit chronological answer order and both images.
    tasks = records(c)
    answers = {}
    if include_language:
        for f in sorted((c / "swap").glob("answers_*.jsonl")):
            for line in f.read_text().splitlines():
                v = json.loads(line)
                assert (
                    v["name"] not in answers
                    and v["forced"]
                    and v["equal"]
                    and v["len"] == 1
                )
                answers[v["name"]] = v
        assert len(answers) == 512
    if include_language:
        targets = {
            (r["tag"], f, b, rev): corr for r, f, b, rev, corr, _ in questions(c, tasks)
        }
        assert len(targets) == 512
    out = []
    for r in tasks:
        i, m = r["i"], r["m"]
        d = directory(c, r)
        points = read(d / "view.json")
        clean = all(not any(x["contacts"]) and not any(x["near"]) for x in points)
        xyz = np.asarray([x["xyz"] for x in points])
        assert np.array_equal(xyz[0, :, :2], xyz[1, ::-1, :2])
        gap = xyz[0, 1, :2] - xyz[0, 0, :2]
        length = np.linalg.norm(gap)
        assert length > 0
        direction = gap / length
        sides = [x["xy"][1][r["axis"]] - x["xy"][0][r["axis"]] for x in points]
        assert sides[0] * sides[1] < 0
        z = {
            "i": i,
            "slot": m,
            "train": r["train"],
            "axis": r["axis"],
            "pair": r["names"],
            "gap_px": list(map(abs, sides)),
            "separation_mm": round(float(1000 * length), 5),
            "pixels": [x["pixels"] for x in points],
            "clean": clean,
            "hand_error_mm": round(max(x["hand_mm"] for x in points), 6),
        }
        if include_language:
            ans = []
            for f, b, rev in np.ndindex((2, 2, 2)):
                item = answers.pop(f"swap_{r['tag']}_{f}_{b}_{rev}")
                code = targets[r["tag"], f, b, rev]
                assert item["expected"] == code
                scores = np.array(item["scores"], dtype=float)
                q = np.logaddexp(scores[:2], scores[2:])
                delta = float(q[code] - q[1 - code])
                chose = item["picked"]
                mass = item["mass"] * np.exp(scores).sum() / np.exp(scores[:2]).sum()
                assert 0 <= mass <= 1.001
                ans.append(
                    [
                        round(delta, 8),
                        int(chose % 2 == code) if chose >= 0 else -1,
                        round(float(mass), 8),
                    ]
                )
            z["answer"] = ans
        with np.load(d / "end.npz", allow_pickle=False) as f:
            assert tuple(f["models"]) == MODELS and tuple(f["runs"]) == RUNS
            a, expert = f["ends"], f["demo"]
        assert a.shape == (3, 3, 4, 3, 2, 3) and expert.shape == (2, 3)
        assert np.isfinite(a).all() and np.isfinite(expert).all()
        with np.load(d / "commands.npz", allow_pickle=False) as f:
            assert tuple(f["models"]) == MODELS and tuple(f["seeds"]) == (
                20261219,
                20261220,
                20261221,
            )
            assert tuple(f["draws"]) == (18031, 62193, 72247, 91214)
        z["expert_mm"] = round(float((expert[1, :2] - expert[0, :2]) @ direction), 6)
        # All three are reported along the original, unflipped axis. Sign reverses in the last two.
        z["along_mm"] = ((a[..., 1, :2] - a[..., 0, :2]) @ direction).round(6).tolist()
        z["max_physical_mm"] = (
            np.linalg.norm(a[:, :, :, 0] - a[:, :, :, 2], axis=-1)
            .max((1, 2, 3))
            .round(7)
            .tolist()
        )
        z["change_mm"] = (
            np.linalg.norm(a[:, :, :, 1] - a[:, :, :, 2], axis=-1)
            .mean((1, 2, 3))
            .round(6)
            .tolist()
        )
        out.append(z)
    assert not answers
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("photos", "embed", "ask", "pred", "execute"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--capture", type=Path)
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Enable assertions")
    args = parser()
    assert 1 <= args.worker <= args.count
    globals()[args.mode](args)
