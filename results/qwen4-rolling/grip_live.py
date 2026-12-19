"""Paused simulation diagnostics on the milk correction, one action per 100 simulated ms.
Baseline and keep use the unmodified policy. No auxiliary language query in this run.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from corpus import local_inputs
from encode import pack_unfiltered
from evaluate import checkpoint
from grip_query import Observe
from live import cuda
from policy import K
from reaction_run import init_buffer, launch, noise_for, project
from replay_action import Captured

N = 130
CONDITIONS = (
    ["baseline"]
    + [f"{k}_{j}" for j in [10, 39] for k in ("hold", "fixed", "read", "move", "demo")]
    + [
        "keep",
        "read_10_old",
        "size_10",
        "size_10_old",
        "direction_10",
        "direction_10_old",
    ]
)


def clock():
    return time.perf_counter_ns()


def feedback(t, mode, limit, pre, cmd, demo):
    read = cmd.copy()
    if 1 <= t <= limit:
        if mode == "fixed":
            read[:3] = pre[-1, :3]
        if mode == "read":
            read[:3] = demo[t - 1, :3]
        if mode in ("size", "direction"):
            target = demo[t - 1, :3]
            oldlen = np.linalg.norm(cmd[:3])
            newlen = np.linalg.norm(target)
            assert oldlen > 0 and newlen > 0
            if mode == "size":
                read[:3] = cmd[:3] * (newlen / oldlen)
            else:
                read[:3] = target * (oldlen / newlen)
    return read


def intervene(t, mode, limit, pred, demo):
    cmd = pred.astype(np.float64)
    if t < limit:
        if mode == "hold" and cmd[6] <= 0:
            cmd[6] = 1.0
        if mode == "move":
            cmd[:6] = demo[t, :6]
        if mode == "demo":
            cmd = demo[t].copy()
    return cmd


@torch.inference_mode()
def run(
    a,
    conn,
    row=None,
    reused=None,
    alternatives=None,
    *,
    series_steps=None,
    take=0,
    common=None,
    after_take=None,
    linear_png=False,
    image_every=1,
    partial_reach=None,
    schedule="roll",
    history_dir=None,
    fixed_context=None,
    elapsed=False,
    time_factor=1.0,
):
    torch.backends.cuda.matmul.allow_tf32 = True
    if time_factor != 1:
        assert elapsed and fixed_context is not None and time_factor in (0.5, 1.5)
    series = row is not None
    extended = series and getattr(a, "extended", False)
    n = (140 if extended else 60) if series else N
    if extended:
        assert alternatives is not None and set(a.names) == {"baseline", "shortthen"}
    if series_steps is not None:
        assert series and not extended and alternatives is not None
        assert series_steps in (60, 140)
        n = series_steps
    if take:
        assert series_steps == 140 and 0 < take < n and common is not None
        assert after_take is None or (isinstance(after_take, str) and after_take)
    else:
        assert common is None and after_take is None
    if partial_reach is not None:
        finish_reach, part = partial_reach
        assert 0 < take < finish_reach < n and part in ("xyz", "other")
        assert after_take is None and not linear_png and image_every == 1
        selected = slice(0, 3) if part == "xyz" else slice(3, 7)
    if schedule != "roll":
        assert schedule in ("first", "block") and linear_png and image_every == K
        assert not take and n % K == 0
    prefix = f"grid{row['i']:03d}_" if series else "run_"
    if linear_png:
        assert series and not take and series_steps and image_every in (1, 10)
        prefix = f"linear{row['i']:03d}_"
    else:
        assert image_every == 1
    row = (
        row
        if series
        else next(
            p
            for p in json.loads((a.inp / "pairs.json").read_text())
            if p["original"] == 16
        )
    )
    assert series or (row["ticks"] == [4, 39] and row["object"] == "milk_1")
    if fixed_context is not None or elapsed:
        assert series and linear_png and image_every == K and history_dir is not None
        assert not take and len(a.names) == 1 and schedule == "roll"
    obs = Observe(a.model, a.capture) if fixed_context is None else None
    with np.load(a.inp / "pairs" / f"{row['i']:03d}.npz", allow_pickle=False) as z:
        poses, pre, demo = z["hist"], z["pre"], z["a1"]
        initial = a.dest / "init.npz"
        if not initial.is_file():
            np.savez_compressed(initial, sim=z["sim"], pre_actions=pre)
        else:
            with np.load(initial, allow_pickle=False) as q:
                assert np.array_equal(q["sim"], z["sim"]) and np.array_equal(
                    q["pre_actions"], pre
                )
    if series:
        conn.send(("history", row["task"], str(initial)))
        op, images = conn.recv()
        assert op == "history" and len(images) == K
        past = []
        for k, raw in enumerate(images):
            tag = prefix + f"past{k}"
            f = (a.capture if history_dir is None else history_dir) / (tag + ".npy")
            if history_dir is not None:
                assert f.is_file() and linear_png and image_every == K
            if not f.exists():
                assert obs is not None
                rgb = Image.frombuffer("RGB", (400, 200), raw, "raw", "RGB", 0, 1)
                obs.request(tag, pack_unfiltered(rgb), row["initial"], "")
            v = np.load(f, allow_pickle=False)
            assert v.shape == (9, 2048) and np.isfinite(v).all()
            past.append(v)
        if row["original"] == 16:
            with np.load(a.past, allow_pickle=False) as z:
                assert np.array_equal(past, z["features"])
        assert len(demo) >= 60 and np.all(demo[:10, 6] == 1)
    else:
        with np.load(a.past, allow_pickle=False) as z:
            past = z["features"]
        assert len(demo) == N and np.all(demo[:39, 6] == 1)
    history = local_inputs(poses[-11:-1], poses[-12:-2], pre[-11:-1])
    net = reused if series else Captured(checkpoint(a.checkpoint))
    noise = noise_for(row["id"], n)
    age = cuda([0.0])
    init = init_buffer(
        net,
        [project(net, x) for x in past],
        [cuda(v)[None] for v in history],
        [age] * K,
        noise,
    )
    try:
        for name in a.names:
            folder = a.dest / name
            if (folder / "complete.json").exists():
                print("already done", name, flush=True)
                continue
            if not series and name != "baseline":
                assert (a.dest / "baseline" / "complete.json").exists()
            folder.mkdir()
            recipe = name.removesuffix("_old")
            change = "" if name == "keep" or recipe != name else row["new"]
            if alternatives is not None:
                assert series and name in alternatives and "_" not in name
                change = alternatives[name]
            mode, limit = recipe.split("_") if "_" in recipe else (recipe, 0)
            limit = int(limit)
            if take:
                assert change == row["new"] and name.endswith("go")
                assert 0 < take < len(demo)
                mode, limit = "demo", take
                with (folder / "forced.json").open("x") as log:
                    spec = {"steps": take}
                    if partial_reach is not None:
                        assert finish_reach < len(demo)
                        spec = {
                            "steps": finish_reach,
                            "full_steps": take,
                            "partial": part,
                        }
                    json.dump(spec, log)
            buf, depth = (v.clone() for v in init)
            cmd = pre[-1]
            previous = poses[-2]
            actions = []
            proposals = []
            raw_predictions = []
            states = []
            digests = []
            last = []
            ticks = []
            opened = clock()
            h = None
            conn.send(("run", row["task"], str(initial), n, str(folder / "sim.npz")))
            for t in range(n):
                op, j, raw, state = conn.recv()
                got = clock()
                assert (op, j) == ("obs", t)
                current = np.asarray(state)
                rgb = Image.frombuffer("RGB", (400, 200), raw, "raw", "RGB", 0, 1)
                if extended and t in (60, 139):
                    rgb.save(folder / f"view{t}.png")
                tag = f"{prefix}{name}_{t:03d}"
                initial_words, current_words = row["initial"], change
                if after_take is not None and t >= take:
                    initial_words, current_words = after_take, ""
                if take and t <= take:
                    # Exact same observed prefix up to the takeover, including its first frame.
                    key = (
                        row["id"],
                        initial_words,
                        current_words,
                        t,
                        hashlib.sha256(raw).digest(),
                    )
                    if t == 0 and not (a.dest / "start.png").exists():
                        rgb.save(a.dest / "start.png")
                else:
                    key = None
                if fixed_context is not None:
                    # A separate control which receives no post-fork images.
                    if not t:
                        h, digest = fixed_context
                        assert hashlib.sha256(raw).hexdigest() == digest
                elif t % image_every:
                    assert linear_png and image_every == 10
                    # Hold the most recent actually observed image and its language input.
                    # The current arm pose and the previous command still update every tick.
                    assert h is not None
                elif key is not None and key in common:
                    h = common[key]
                else:
                    rec = obs.request(
                        tag, pack_unfiltered(rgb), initial_words, current_words
                    )
                    h = np.load(a.capture / (tag + ".npy"), allow_pickle=False)
                    assert rec["n"] >= 75
                    if key is not None:
                        common[key] = h
                assert h.shape == (9, 2048) and np.isfinite(h).all()
                read = feedback(t, mode, limit, pre, cmd, demo)
                ready = clock()
                local = cuda(local_inputs(current, previous, read))[None]
                image_age = age if image_every == 1 else cuda([(t % image_every) / K])
                if elapsed:
                    image_age = cuda([time_factor * t / K])
                if schedule == "roll":
                    action, buf, depth = net.step(
                        project(net, h),
                        local,
                        image_age,
                        buf,
                        depth,
                        noise[:, 2 * K + t : 2 * K + t + 1],
                    )
                else:
                    if schedule == "first" or t % K == 0:
                        # Slot K+t is the initial noise of the action due at t.
                        proposals.append(
                            net.full(
                                project(net, h),
                                local,
                                image_age,
                                noise[:, K + t : 2 * K + t],
                            )
                        )
                    action = proposals[-1][:, 0 if schedule == "first" else t % K]
                pred = action[0].cpu().numpy().copy()
                cmd = intervene(t, mode, limit, pred, demo)
                if partial_reach is not None and take <= t < finish_reach:
                    cmd[selected] = demo[t, selected]
                conn.send(("command", t, cmd.tolist()))
                sent = clock()
                actions.append(cmd)
                raw_predictions.append(pred)
                states.append(current)
                digests.append(hashlib.sha256(raw).hexdigest())
                last.append(h[0].copy())
                ticks.append([got, ready, sent])
                previous = current
            assert conn.recv() == ("done", n * 50)
            finish = clock()
            if schedule != "roll":
                plans = torch.cat(proposals).cpu().numpy()
                issued = plans[:, 0] if schedule == "first" else plans.reshape(-1, 7)
                assert np.array_equal(issued, actions)
                np.save(folder / "proposals.npy", plans, allow_pickle=False)
            if not series and mode == "baseline":
                with np.load(
                    a.reference / "live" / "policy.npz", allow_pickle=False
                ) as z:
                    for k, v in zip(
                        ["actions", "states", "digests", "last"],
                        [actions, states, digests, last],
                        strict=True,
                    ):
                        assert np.array_equal(z[k], v), k
                with (
                    np.load(a.reference / "live" / "sim.npz", allow_pickle=False) as z,
                    np.load(folder / "sim.npz", allow_pickle=False) as v,
                ):
                    assert np.array_equal(z["motion"], v["motion"])
            if series and alternatives is None and row["original"] == 16:
                with np.load(
                    a.reference / name / "policy.npz", allow_pickle=False
                ) as z:
                    for k, v in zip(
                        ["actions", "states", "digests", "last"],
                        [actions, states, digests, last],
                        strict=True,
                    ):
                        assert np.array_equal(z[k][:n], v), k
                with (
                    np.load(a.reference / name / "sim.npz", allow_pickle=False) as z,
                    np.load(folder / "sim.npz", allow_pickle=False) as v,
                ):
                    assert np.array_equal(z["motion"][: 5 * n + 1], v["motion"])
            np.savez_compressed(
                folder / "policy.npz",
                actions=actions,
                states=states,
                digests=digests,
                last=last,
                predictions=raw_predictions,
                ticks=ticks,
                opened=opened,
                finish=finish,
            )
            times = np.array(ticks)
            info = {
                "name": name,
                "n": n,
                "seconds": (finish - times[0, 0]).item() / 1.0e9,
                "first_open": next(
                    (i for i, v in enumerate(actions) if v[6] < 0), None
                ),
            }
            with (folder / "complete.json").open("x") as f:
                json.dump(info, f, allow_nan=False)
            print(info, flush=True)
    finally:
        if obs is not None:
            obs.s.close()


def main(a):
    a.dest.mkdir(parents=True, exist_ok=True)
    conn, proc = launch(a.simulator)
    try:
        if a.series:
            torch.backends.cuda.matmul.allow_tf32 = True
            net = Captured(checkpoint(a.checkpoint))
            root = a.dest
            rows = [
                r
                for r in json.loads((a.inp / "pairs.json").read_text())
                if r["suite"] == "libero_object"
            ]
            assert len(rows) == 23
            rng = random.Random(61723)
            for row in sorted(
                rows, key=lambda r: (r["original"] != 16, r["task"], r["i"])
            ):
                a.names = ["keep", "baseline", "read_10_old", "read_10"]
                rng.shuffle(a.names)
                a.dest = root / f"{row['i']:03d}"
                a.dest.mkdir(exist_ok=True)
                print("case", row["i"], flush=True)
                if all((a.dest / k / "complete.json").exists() for k in a.names):
                    continue
                run(a, conn, row, net)
        else:
            run(a, conn)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for ky in (
        "inp",
        "past",
        "reference",
        "model",
        "capture",
        "checkpoint",
        "simulator",
        "dest",
    ):
        p.add_argument("--" + ky, type=Path, required=True)
    p.add_argument("--series", action="store_true")
    p.add_argument("--names", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
