"""Give a rolling expert true or self-generated motor inputs while fixing demonstration views.

For diagnosis only: the hybrids see images from the recorded paths, even after drifting.
The self run is the actual autonomous trajectory, scored again at the same horizon.
"""

import argparse
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_handoff import cutoffs
from coverage_run import FIRST_SEED, assignment, get_model

TAGS = ("s8", "only8")
ALIGNED = ("rendered", "fullview")
BASE = ("demo", "command", "pose", "both", "initial", "prefix")
CROSS = ("serial", "frame", "past", "pastserial")
VARIANTS = (*BASE, *CROSS, "self")


def name(c, i, tag, mode):
    return c / f"feedback/{i:03d}" / (tag + "_" + mode)


def score(c, row, env, tag, mode):
    from contact import free_joints
    from grip_later import score_one

    i = row["i"]
    stem = f"{i:03d}"
    base = name(c, i, tag, mode)
    n = row["paths"][1]["n"]
    d = score_one(env, row, row["target"], base, n, demonstration=True)
    with (
        np.load(base / "sim.npz", allow_pickle=False) as f,
        np.load(c / f"demos/{stem}/demogo/sim.npz", allow_pickle=False) as ref,
    ):
        traj = f["motion"]
        assert np.array_equal(traj[0], ref["motion"][0])
        assert f["poses"].shape == ref["poses"].shape == (n + 1, 9)
        gap = 1000 * np.linalg.norm(f["poses"][:, :3] - ref["poses"][:, :3], axis=1)
    with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as q:
        k = cutoffs(q)["reach"]
        delta = np.load(base / "issued.npy", allow_pickle=False) - q["a1"]
    ix = free_joints(env)[row["object"] + "_joint0"]
    with np.load(c / f"origins/{stem}.npz", allow_pickle=False) as src:
        home = src["state"][0, ix][:2]
    summary = {
        "n": n,
        "first": d["first"]["outcome"],
        "second": d["second"]["outcome"],
        "success": bool(
            d["first"]["outcome"] == "out" and d["second"]["outcome"] == "in"
        ),
        "touch": bool(d["contact_ms"]),
        "raised": bool(d["contact_off_floor_ms"]),
        "gap_mm": round(float(1000 * np.linalg.norm(traj[-1, ix][:2] - home)), 5),
        "at_close_mm": round(float(gap[k]), 5),
        "at_1s_mm": round(float(gap[10]), 5),
        "at_03s_mm": round(float(gap[3]), 5),
        "rms_cmd": round(float(np.sqrt(np.mean(delta[:, :3] ** 2))), 8),
    }
    temp = base / "score.tmp"
    temp.unlink(missing_ok=True)
    save(temp, summary)
    temp.rename(base / "score.json")
    print(i, tag, mode, summary["success"], summary["at_close_mm"], flush=True)


def world(a):
    import reaction_world
    from world import initialize, make_env

    # No offscreen renderer is needed for fixed image inputs.
    reaction_world.image = lambda obs: b""
    conn = Connection(a.world)
    env = task = None
    c = a.root
    rows = {r["i"]: r for r in read(c / "input/pairs.json")}
    try:
        while True:
            req = conn.recv()
            if req is None:
                break
            i, tag, mode = req
            assert (mode in VARIANTS[:-1] and tag in TAGS) or (
                mode == "path" and tag in ALIGNED and rows[i]["division"] == "train"
            )
            row = rows[i]
            n = row["paths"][1]["n"]
            if row["task"] != task:
                if env is not None:
                    env.close()
                task = row["task"]
                env = make_env(task, 10, False)
            env.seed(2026)
            env.reset()
            with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as q:
                obs = initialize(env, q["sim"][-1], q["pre"][-10:])
            dest = name(c, i, tag, mode)
            reaction_world.execute(env, conn, obs, n, dest / "sim.npz")
            assert conn.recv() == "score"
            score(c, row, env, tag, mode)
            conn.send("ready")
    finally:
        if env is not None:
            env.close()
        conn.close()


def launch(a):
    left, right = socket.socketpair()
    proc = subprocess.Popen(
        [
            a.simulator,
            "-u",
            str(Path(__file__).resolve()),
            "--root",
            str(a.root),
            "--world",
            str(right.fileno()),
        ],
        pass_fds=(right.fileno(),),
    )
    right.close()
    return Connection(left.detach()), proc


def trial(a, conn, owner, row, nets):
    from corpus import examples, local_inputs
    from live import cuda
    from policy import K
    from reaction_run import init_buffer, noise_for, project

    c = a.root
    i = row["i"]
    stem = f"{i:03d}"
    file = row["id"]
    base = row["base"]
    sample = examples(a.data / base / "targets" / (file + ".npz"))
    history = sample["local"][0]
    with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as q:
        actual = q["a1"]
        n = len(actual)
        positions = q["s1"]
        previous = q["hist"][-2]
        last = q["pre"][-1]
        assert np.array_equal(q["hist"][-1], positions[0])
        assert np.array_equal(
            history,
            local_inputs(q["hist"][-11:-1], q["hist"][-12:-2], q["pre"][-11:-1]),
        )
    with (
        np.load(a.features / (file + ".npz"), allow_pickle=False) as u,
        np.load(a.tail / (file + "_1.npz"), allow_pickle=False) as v,
    ):
        original = u["features"]
        vision = np.concatenate([original[2:3], v["h"]])
        hist_vis = [original[0]] * K
    assert vision.shape == (n // K, 9, 2048) and n == row["paths"][1]["n"]
    sources = c / f"worker{owner}/capture"
    past = [
        np.load(sources / f"linear{stem}_past{j}.npy", allow_pickle=False)
        for j in range(K)
    ]
    first = np.load(sources / f"linear{stem}_s2slowgo_000.npy", allow_pickle=False)
    same = np.load(c / f"same/{stem}.npy", allow_pickle=False)[1]
    noise = noise_for(file, 140)
    v_archive = vision
    for tag, net in nets.items():
        if a.route:
            assert tag in ALIGNED and row["division"] == "train"
            new_h = np.load(c / f"route_h/{stem}go.npy", allow_pickle=False)
            assert new_h.shape == vision.shape and np.array_equal(new_h[0], first)
            # At the decision itself use the exact online FP32 tensor for both heads.
            # From t=1s compare with the corresponding training sequence at FP16.
            vision = (
                np.concatenate([first[None], v_archive[1:]])
                if tag == "rendered"
                else np.concatenate([first[None], new_h[1:].astype("float16")])
            )
        for mode in (
            ("path",)
            if a.route
            else BASE
            if a.subset == "base"
            else CROSS
            if a.subset == "cross"
            else VARIANTS[:-1]
        ):
            dest = name(c, i, tag, mode)
            if (dest / "score.json").is_file():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            real_start = mode in ("initial", "prefix", "path", *CROSS)
            read_pose = mode in ("pose", "both") or real_start
            read_cmd = mode in ("command", "both") or real_start
            change_history = mode in ("prefix", "past", "pastserial", "path")
            hp = past if change_history else hist_vis
            delay = np.zeros(K) if change_history else sample["age"][0]
            buf, depth = init_buffer(
                net,
                [project(net, x) for x in hp],
                [cuda(x)[None] for x in history],
                [cuda([j]) for j in delay],
                noise,
            )
            commands = []
            local_series = []
            prev_issued = last
            prev_state = previous
            conn.send((i, tag, mode))
            for j in range(n):
                op, t, raw, state = conn.recv()
                assert (op, t, raw) == ("obs", j, b"")
                measured = np.asarray(state)
                at = j > 0 or real_start
                pose = measured if at and read_pose else positions[j]
                old = prev_state if read_pose else (positions[j - 1] if j else previous)
                cmd = prev_issued if read_cmd else (actual[j - 1] if j else last)
                loc = local_inputs(pose, old, cmd)
                local_series.append(loc)
                if j == 0 and not real_start:
                    assert np.array_equal(loc, sample["local"][2, 0])
                h = vision[j // K]
                if j < K and mode in ("frame", "prefix"):
                    h = first
                if j < K and mode in ("serial", "pastserial"):
                    h = same
                action, buf, depth = net.step(
                    project(net, h),
                    cuda(loc)[None],
                    cuda([j % K / K]),
                    buf,
                    depth,
                    noise[:, 2 * K + j : 2 * K + j + 1],
                )
                prev_issued = action[0].cpu().numpy().astype(float)
                commands.append(prev_issued)
                conn.send(("command", j, prev_issued.tolist()))
                prev_state = measured
            assert conn.recv() == ("done", n * 50)
            np.save(dest / "issued.npy", np.asarray(commands), allow_pickle=False)
            np.save(dest / "local.npy", np.asarray(local_series), allow_pickle=False)
            conn.send("score")
            assert conn.recv() == "ready"


def generate(a):
    import torch

    from coverage_focus import get_focus
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    rows = read(a.root / "input/pairs.json")
    workers = assignment(rows)
    conn, proc = launch(a)
    try:
        if a.route:
            rows = [r for r in rows if r["division"] == "train"]
        nets = (
            {
                k: Captured(get_focus(a.root / "fit" / k, "only8", FIRST_SEED))
                for k in ALIGNED
            }
            if a.route
            else {
                "s8": Captured(get_model(a.root / "fit", "s8")),
                "only8": Captured(get_focus(a.root / "fit", "only8", FIRST_SEED)),
            }
        )
        with torch.inference_mode():
            for r in sorted(rows, key=lambda x: (x["task"], x["i"]))[
                a.worker - 1 :: a.workers
            ]:
                trial(a, conn, workers[r["i"]], r, nets)
        conn.send(None)
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def trim(a):
    from world import make_env

    c = a.root
    env = task = None
    try:
        for row in sorted(
            read(c / "input/pairs.json"), key=lambda x: (x["task"], x["i"])
        ):
            i = row["i"]
            n = row["paths"][1]["n"]
            if a.route and row["division"] != "train":
                continue
            for tag in ALIGNED if a.route else TAGS:
                if a.route:
                    base = "route" if tag == "fullview" else "refresh"
                    src = c / f"{base}/{i:03d}/{tag}go"
                else:
                    src = c / f"focus/{i:03d}" / (tag + "slowgo")
                out = name(c, i, tag, "self")
                if (out / "score.json").is_file():
                    continue
                if not (src / "complete.json").is_file():
                    continue
                out.mkdir(exist_ok=True, parents=True)
                with (
                    np.load(src / "policy.npz", allow_pickle=False) as p,
                    np.load(src / "sim.npz", allow_pickle=False) as f,
                ):
                    cmds = p["actions"][:n]
                    assert np.array_equal(
                        cmds[:10],
                        np.load(
                            name(c, i, tag, "path" if a.route else "prefix")
                            / "issued.npy",
                            allow_pickle=False,
                        )[:10],
                    )
                    np.save(out / "issued.npy", cmds, allow_pickle=False)
                    np.savez_compressed(
                        out / "sim.npz",
                        poses=f["poses"][: n + 1],
                        motion=f["motion"][: 5 * n + 1],
                        dt=f["dt"],
                        physics_dt=f["physics_dt"],
                    )
                if row["task"] != task:
                    if env is not None:
                        env.close()
                    task = row["task"]
                    env = make_env(task, 10, False)
                score(c, row, env, tag, "self")
    finally:
        if env is not None:
            env.close()


def compact(c, rows, trimmed=True, cross=True):
    results = []
    for row in rows:
        i = row["i"]
        n = row["paths"][1]["n"]
        entry = {"i": i}
        with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as q:
            truth = q["s1"]
            actual = q["a1"]
            prev_pose = q["hist"][-2]
            prev_action = q["pre"][-1]
        for tag in TAGS:
            d = entry[tag] = {}
            seq = {}
            modes = BASE + (CROSS if cross else ()) + (("self",) if trimmed else ())
            for mode in modes:
                folder = name(c, i, tag, mode)
                v = d[mode] = read(folder / "score.json")
                commands = seq[mode] = np.load(
                    folder / "issued.npy", allow_pickle=False
                )
                assert v["n"] == n and commands.shape == (n, 7)
                assert np.isfinite(commands).all() and np.max(abs(commands)) <= 1
                assert v["rms_cmd"] == round(
                    float(np.sqrt(np.mean((commands[:, :3] - actual[:, :3]) ** 2))), 8
                )
                with np.load(folder / "sim.npz", allow_pickle=False) as sim:
                    poses = sim["poses"]
                    assert poses.shape == (n + 1, 9)
                    if mode == "self":
                        ref = c / f"focus/{i:03d}" / (tag + "slowgo")
                        with (
                            np.load(ref / "policy.npz", allow_pickle=False) as p,
                            np.load(ref / "sim.npz", allow_pickle=False) as f,
                        ):
                            assert np.array_equal(commands, p["actions"][:n])
                            assert np.array_equal(
                                sim["motion"], f["motion"][: 5 * n + 1]
                            )
                            assert np.array_equal(poses, f["poses"][: n + 1])
                        continue
                loc = np.load(folder / "local.npy", allow_pickle=False)
                assert loc.shape == (n, 19)
                states = (
                    poses
                    if mode in ("pose", "both", "initial", "prefix", *CROSS)
                    else truth
                )
                current = states[:-1].copy()
                if mode not in ("initial", "prefix", *CROSS):
                    current[0] = truth[0]
                previous = np.vstack([prev_pose, states[: n - 1]])
                chosen = (
                    commands
                    if mode in ("command", "both", "initial", "prefix", *CROSS)
                    else actual
                )
                before = np.vstack([prev_action, chosen[:-1]])
                assert np.array_equal(
                    loc,
                    np.concatenate(
                        [current, before, current[:, :3] - previous[:, :3]], axis=-1
                    ).astype("float32"),
                )
            for k in ("command", "pose", "both"):
                assert np.array_equal(seq["demo"][0], seq[k][0])
            if trimmed:
                assert np.array_equal(seq["prefix"][:10], seq["self"][:10])
        results.append(entry)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "simulator", "features", "data", "tail"):
        p.add_argument("--" + k, type=Path, required=k == "root")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--subset", choices=("base", "cross", "all"), default="all")
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--world", type=int)
    p.add_argument("--trim", action="store_true")
    p.add_argument("--route", action="store_true")
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.workers:
        raise ValueError("Enable assertions and specify valid workers.")
    if a.world is not None:
        world(a)
    elif a.trim:
        trim(a)
    else:
        generate(a)
