"""Evaluate possible decisions at a fixed hand state with identical noise.

The 1 s executor never sees utterances, Qwen embeddings or simulator poses.
An invalid/no-detection result yields an open, stationary command and is
invalid for scoring. K-N operations are not part of the reach diagnostic.
"""

import argparse
from pathlib import Path
import json
import numpy as np

CUT = 0.1


def read(p):
    return json.loads(p.read_text())


def generate(c, features, models, out):
    import torch
    from coverage_hint import Hint
    from experiment import noise_bank
    from policy import Expert
    from tail_data import SEEDS, DRAWS

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = read(c / "location_v1/cue_order.json")
    idx = [r["i"] for r in rows]
    x = np.load(c / "names_in/data.npz", allow_pickle=False)
    local = x["local"][idx]
    age = x["age"][idx]
    v = np.load(features, allow_pickle=False)
    assert [r["tag"] for r in rows] == list(v["tags"])
    delta = v["xy"] - 1000 * local[:, None, None, :2].astype(float)
    valid = v["quality"] >= CUT
    assert delta.shape == (64, 2, 10, 2) and valid.shape == (64, 2, 10)
    norm = read(models / "xy_hide_context.json")["norm"]
    feats = np.zeros((64, 2, 10, 10), np.float32)
    feats[..., :2] = (delta - norm["shift"]) / norm["scale"]
    codes = torch.as_tensor(feats, device="cuda").reshape(-1, 1, 10).expand(-1, 9, -1)
    x, t = [
        torch.as_tensor(z, device="cuda").repeat_interleave(20, dim=0)
        for z in (local, age)
    ]
    commands = np.empty((64, 3, 4, 2, 10, 10, 7), np.float32)
    for j, seed in enumerate(SEEDS):
        net = Hint(Expert()).cuda()
        net.load_state_dict(
            torch.load(
                models / f"xy_hide_context_{seed}.pt",
                weights_only=True,
                map_location="cuda",
            )
        )
        net.eval()
        with torch.inference_mode():
            h = net.cm.expand(len(codes), -1, -1)
            ctx = net.project(torch.cat([h, codes], -1))
            for k, draw in enumerate(DRAWS):
                z = noise_bank(30, "cuda", draw)[idx, :10].repeat_interleave(20, dim=0)
                pred = net.full(ctx, x, t, z).reshape(64, 2, 10, 10, 7).cpu().numpy()
                commands[:, j, k] = pred
    assert np.isfinite(commands).all() and np.max(np.abs(commands)) <= 1
    with out.open("xb") as f:
        np.savez_compressed(f, cmd=commands, valid=valid, tags=v["tags"])
    print("predicted", commands.shape, "detected", int(valid.sum()), flush=True)


def simulate(c, folder, worker, count):
    from world import initialize, make_env, state

    rows = read(c / "cue_order.json")
    with np.load(folder / "motion.npz", allow_pickle=False) as q:
        assert list(q["tags"]) == [r["tag"] for r in rows]
        v = q["valid"]
        cmd = q["cmd"]
    tasks = sorted(enumerate(rows), key=lambda p: (p[1]["task"], p[1]["tag"]))
    subset = np.array_split(np.arange(len(tasks)), count)[worker]
    current = env = None
    dest = folder / "roll"
    dest.mkdir(exist_ok=True)
    try:
        for j in subset:
            i, r = tasks[j]
            path = dest / (r["tag"] + ".npz")
            if path.exists():
                continue
            if current != r["task"]:
                if env is not None:
                    env.close()
                current = r["task"]
                env = make_env(current, 10, False)
            init = np.load(c / "swap" / r["tag"] / "world.npy", allow_pickle=False)
            with np.load(c / f"before_turn/{r['i']:03d}.npz", allow_pickle=False) as q:
                pre = q["pre"]
            assert pre.shape == (10, 7) and (pre[:, 6] == -1).all()
            ends = np.empty((3, 4, 2, 11, 3))
            begin = None
            n = 0
            for side in (0, 1):
                for o in [10] + list(np.flatnonzero(v[i, side])):
                    for seed, draw in np.ndindex((3, 4)):
                        if o == 10 and (seed or draw):
                            ends[seed, draw, side, o] = ends[0, 0, side, o]
                            continue
                        env.seed(2026)
                        env.reset()
                        obs = initialize(env, init[side], pre)
                        assert np.allclose(
                            env.get_sim_state(), init[side], rtol=0, atol=1e-9
                        )
                        origin = state(obs)[:3].copy()
                        if begin is None:
                            begin = origin
                        assert np.array_equal(origin, begin)
                        controls = (
                            cmd[i, seed, draw, side, o]
                            if o < 10
                            else np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], (10, 1))
                        )
                        for u in controls:
                            obs, *_ = env.step(u.astype(float).copy())
                        ends[seed, draw, side, o] = (state(obs)[:3] - begin) * 1000
                        n += 1
                for o in np.flatnonzero(~v[i, side]):
                    ends[:, :, side, o] = ends[:, :, side, 10]
            assert np.isfinite(ends).all()
            with path.with_suffix(".part").open("wb") as f:
                np.savez(f, tag=r["tag"], begin=begin, ends=ends, valid=v[i], runs=n)
            path.with_suffix(".part").rename(path)
            print(r["tag"], n, flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--generate", type=Path)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if a.generate:
        generate(a.root, a.folder / "vision.npz", a.generate, a.folder / "motion.npz")
    else:
        assert 0 <= a.worker < a.count <= 64
        simulate(a.root, a.folder, a.worker, a.count)
