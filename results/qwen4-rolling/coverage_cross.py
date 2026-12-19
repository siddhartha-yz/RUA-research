"""Train / evaluate with crossed sources of the very first vector. Stop after one second.

Read no demonstrations after the decision. Run closed-loop motors with one frozen image.
Only compare with the demonstrations offline. Matrices use training by test source.
"""

import argparse
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_focus import SEEDS, get_focus
from coverage_run import assignment, get_model

WEIGHTS = ("only8", "samepic", "rendered", "s8")
SOURCES = (
    "archive",
    "samepic",
    "rendered",
    "end_from_archive",
    "tiles_from_archive",
    "rounded",
)
BRANCHES = ("stay", "go")
LAYOUTS = ("solo", "pair", "three", "outer")


def sources(a):
    return LAYOUTS if a.layout else SOURCES


def subdir(a):
    return a.root / ("batch_action" if a.layout else "cross")


def world(a):
    from world import initialize, make_env, state

    conn = Connection(a.world)
    rows = {r["i"]: r for r in read(a.root / "input/pairs.json")}
    task = env = None
    try:
        while True:
            i = conn.recv()
            if i is None:
                break
            row = rows[i]
            if task != row["task"]:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
            with np.load(
                a.root / f"input/pairs/{i:03d}.npz", allow_pickle=False
            ) as data:
                origin = data["sim"][-1]
                history = data["pre"][-10:]
            count = 0
            while conn.recv():
                env.seed(2026)
                env.reset()
                obs = initialize(env, origin, history)
                conn.send(state(obs))
                for _ in range(10):
                    cmd = conn.recv()
                    assert (
                        cmd.shape == (7,)
                        and np.isfinite(cmd).all()
                        and abs(cmd).max() <= 1
                    )
                    obs, *_ = env.step(cmd.copy())
                    conn.send(state(obs))
                count += 1
            assert count == len(BRANCHES) * len(sources(a)) * len(WEIGHTS) * len(SEEDS)
    finally:
        conn.close()
        if env is not None:
            env.close()


def views(a, i, key, owner):
    c = a.root
    stem = f"{i:03d}"
    cap = c / f"worker{owner}/capture"
    with np.load(a.features / (key + ".npz"), allow_pickle=False) as d:
        orig = d["features"][1:3].astype("float32")
    same = np.load(c / f"same/{stem}.npy", allow_pickle=False)
    live = np.stack(
        [
            np.load(cap / f"linear{stem}_s2slow{arm}_000.npy", allow_pickle=False)
            for arm in BRANCHES
        ]
    )
    hist = [
        np.load(cap / f"linear{stem}_past{j}.npy", allow_pickle=False)
        for j in range(10)
    ]
    mix = np.concatenate((orig[:, :1], live[:, 1:]), axis=1)
    other = np.concatenate((live[:, :1], orig[:, 1:]), axis=1)
    xs = np.stack(
        [orig, same, live, mix, other, live.astype("float16").astype("float32")]
    )
    assert xs.shape == (len(SOURCES), 2, 9, 2048) and np.isfinite(xs).all()
    if a.layout:
        inputs = []
        for b, arm in enumerate(BRANCHES):
            with np.load(c / f"batches/{stem}{arm}.npz", allow_pickle=False) as z:
                assert np.array_equal(z["solo"][0], same[b])
                inputs.append(
                    np.stack(
                        [z[k][1 if k in ("three", "outer") else 0] for k in LAYOUTS]
                    )
                )
        xs = np.stack(inputs, axis=1)
        assert xs.shape == (len(LAYOUTS), 2, 9, 2048) and np.isfinite(xs).all()
    return hist, xs


def play(a, conn, row, owner, nets):
    from corpus import local_inputs
    from live import cuda
    from reaction_run import init_buffer, noise_for, project

    i, key = row["i"], row["id"]
    history, h = views(a, i, key, owner)
    with np.load(a.root / f"input/pairs/{i:03d}.npz", allow_pickle=False) as data:
        poses, pre = data["hist"], data["pre"]
        x = local_inputs(poses[-11:-1], poses[-12:-2], pre[-11:-1])
    noise = noise_for(key, 140)
    local = [cuda(v)[None] for v in x]
    age = [cuda([j / 10]) for j in range(10)]
    conn.send(i)
    dims = (len(SEEDS), len(WEIGHTS), len(sources(a)), len(BRANCHES))
    actions = np.empty((*dims, 10, 7))
    produced = np.empty((*dims, 11, 9))
    for s, seed in enumerate(SEEDS):
        for w, tag in enumerate(WEIGHTS):
            net = nets[seed, tag]
            init = init_buffer(
                net, [project(net, v) for v in history], local, [age[0]] * 10, noise
            )
            for u, b in np.ndindex(h.shape[:2]):
                conn.send(True)
                out = produced[s, w, u, b]
                out[0] = conn.recv()
                buf, depth = [v.clone() for v in init]
                cmd = pre[-1]
                prev = poses[-2]
                ctx = project(net, h[u, b])
                for j in range(10):
                    loc = local_inputs(out[j], prev, cmd)
                    action, buf, depth = net.step(
                        ctx,
                        cuda(loc)[None],
                        age[j],
                        buf,
                        depth,
                        noise[:, 20 + j : 21 + j],
                    )
                    prev = out[j]
                    cmd = action[0].cpu().numpy().astype(float)
                    actions[s, w, u, b, j] = cmd
                    conn.send(cmd)
                    out[j + 1] = conn.recv()
    conn.send(False)
    assert np.all(produced[..., 0, :] == produced[0, 0, 0, 0, 0, :])
    path = subdir(a) / f"{i:03d}.npz"
    if a.layout:
        with np.load(a.root / f"cross/{i:03d}.npz", allow_pickle=False) as ref:
            assert np.array_equal(actions[:, :, 0], ref["commands"][:, :, 1])
            assert np.array_equal(produced[:, :, 0], ref["poses"][:, :, 1])
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(
        temp,
        poses=produced,
        commands=actions,
        weights=WEIGHTS,
        sources=sources(a),
        seeds=SEEDS,
        branches=BRANCHES,
    )
    temp.rename(path)
    print("one second", i, flush=True)


def measure(a):
    import torch

    from replay_action import Captured

    c = a.root
    rows = read(c / "input/pairs.json")
    owners = assignment(rows)
    subdir(a).mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    nets = {}
    for seed in SEEDS:
        for tag in WEIGHTS:
            if tag == "s8":
                model = get_model(c / "fit", tag, seed)
            else:
                path = c / "fit" if tag == "only8" else c / "fit" / tag
                model = get_focus(path, "only8", seed)
            nets[seed, tag] = Captured(model)
    left, right = socket.socketpair()
    proc = subprocess.Popen(
        [
            a.simulator,
            "-u",
            str(Path(__file__).resolve()),
            "--root",
            str(c),
            "--world",
            str(right.fileno()),
            *(["--layout"] if a.layout else []),
        ],
        pass_fds=(right.fileno(),),
    )
    right.close()
    conn = Connection(left.detach())
    try:
        with torch.inference_mode():
            for row in sorted(rows, key=lambda x: (x["task"], x["i"]))[
                a.worker - 1 :: a.workers
            ]:
                i = row["i"]
                if not (subdir(a) / f"{i:03d}.npz").exists():
                    play(a, conn, row, owners[i], nets)
        conn.send(None)
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def compact(c, rows, live=True):
    out = []
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        with np.load(c / f"cross/{stem}.npz", allow_pickle=False) as f:
            for k, ref in [
                ("weights", WEIGHTS),
                ("sources", SOURCES),
                ("seeds", SEEDS),
                ("branches", BRANCHES),
            ]:
                assert tuple(f[k]) == ref
            x, p = f["poses"], f["commands"]
        assert x.shape == (3, 4, 6, 2, 11, 9) and p.shape == (3, 4, 6, 2, 10, 7)
        assert np.isfinite(x).all() and np.isfinite(p).all() and np.max(abs(p)) <= 1
        assert np.all(x[..., 0, :] == x[0, 0, 0, 0, 0, :])
        for w, tag in enumerate(WEIGHTS):
            if tag in ("only8", "s8"):
                for j, name in enumerate(("past", "pastserial", "prefix")):
                    d = c / f"feedback/{stem}/{tag}_{name}"
                    assert np.array_equal(
                        np.load(d / "issued.npy", allow_pickle=False)[:10],
                        p[0, w, j, 1],
                    )
                    with np.load(d / "sim.npz", allow_pickle=False) as data:
                        assert np.array_equal(data["poses"][:11], x[0, w, j, 1])
            if live:
                for b, arm in enumerate(BRANCHES):
                    path = c / (
                        f"focus/{stem}/{tag}slow{arm}"
                        if tag in ("only8", "s8")
                        else f"refresh/{stem}/{tag}{arm}"
                    )
                    with (
                        np.load(path / "policy.npz", allow_pickle=False) as u,
                        np.load(path / "sim.npz", allow_pickle=False) as z,
                    ):
                        assert np.array_equal(u["actions"][:10], p[0, w, 2, b])
                        assert np.array_equal(z["poses"][:11], x[0, w, 2, b])
        d = {"i": i}
        for b, arm in enumerate(BRANCHES):
            with np.load(
                c / f"demos/{stem}/demo{arm}/sim.npz", allow_pickle=False
            ) as f:
                poses = f["poses"][:11]
            assert (x[:, :, :, b, 0, :] == poses[0]).all()
            delta = np.linalg.norm(x[:, :, :, b, :, :3] - poses[:, :3], axis=-1) * 1000
            d[arm] = delta[..., 10].round(6).tolist()
        out.append(d)
    return {
        "weights": list(WEIGHTS),
        "sources": list(SOURCES),
        "seeds": list(SEEDS),
        "rows": out,
    }


def compact_layout(c, rows):
    items = []
    for row in rows:
        i = row["i"]
        with np.load(c / f"batch_action/{i:03d}.npz", allow_pickle=False) as f:
            for k, ref in (
                ("weights", WEIGHTS),
                ("sources", LAYOUTS),
                ("seeds", SEEDS),
                ("branches", BRANCHES),
            ):
                assert tuple(f[k]) == ref
            x, p = f["poses"], f["commands"]
        assert x.shape == (3, 4, 4, 2, 11, 9) and p.shape == (3, 4, 4, 2, 10, 7)
        assert np.isfinite(x).all() and np.isfinite(p).all() and abs(p).max() <= 1
        assert (x[..., 0, :] == x[0, 0, 0, 0, 0, :]).all()
        with np.load(c / f"cross/{i:03d}.npz", allow_pickle=False) as ref:
            assert np.array_equal(p[:, :, 0], ref["commands"][:, :, 1])
            assert np.array_equal(x[:, :, 0], ref["poses"][:, :, 1])
        r = {"i": i}
        for b, arm in enumerate(BRANCHES):
            with np.load(
                c / f"demos/{i:03d}/demo{arm}/sim.npz", allow_pickle=False
            ) as f:
                poses = f["poses"][:11]
            v = x[:, :, :, b, -1, :3]
            diffs = np.stack(
                [v[:, :, 0] - v[:, :, k] for k in [1, 2, 3]]
                + [v[:, :, 2] - v[:, :, 3]],
                2,
            )
            r[arm] = {
                "errors": (np.linalg.norm(v - poses[-1, :3], axis=-1) * 1000)
                .round(6)
                .tolist(),
                "between": (np.linalg.norm(diffs, axis=-1) * 1000).round(6).tolist(),
            }
        items.append(r)
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "simulator", "features"):
        parser.add_argument("--" + key, type=Path, required=key == "root")
    parser.add_argument("--world", type=int)
    parser.add_argument("--layout", action="store_true")
    parser.add_argument("--worker", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.workers:
        raise ValueError("Enable checks and specify a valid worker")
    if a.world is not None:
        world(a)
    else:
        measure(a)
