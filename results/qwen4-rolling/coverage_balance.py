"""Can a flow head learn to follow reversed layouts? First second of the reach only."""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_swap import directory, records

ARMS = ("one_layout", "both_layouts")
N = 1000


def sequence(c, r):
    with np.load(c / f"before_turn/{r['i']:03d}.npz", allow_pickle=False) as z:
        pre = z["pre"]
        commands = np.stack([z[f"actual{k}"] for k in r["ids"]])
    assert commands.shape == (2, 10, 7) and (commands[:, :, 6] == -1).all()
    return pre, commands


def unit(c, r):
    pos = np.array(read(directory(c, r) / "view.json")[0]["xyz"])
    line = pos[1, :2] - pos[0, :2]
    return line / np.linalg.norm(line)


def simulate(env, start, pre, cmd, check=False):
    from world import initialize, state

    env.seed(2026)
    env.reset()
    begin = state(initialize(env, start, pre))[:3].copy()
    assert np.allclose(env.get_sim_state(), start, rtol=0, atol=1e-9)
    hits = set()
    if check:
        from tail_goals import finger_contact

        model = env.sim.model
        names = [model.body_id2name(k) or "" for k in model.geom_bodyid]
        base = env.sim.step
        cnt = 0

        def step():
            nonlocal cnt
            base()
            cnt += 1
            for pair in env.sim.data.contact:
                u, v = names[pair.geom1], names[pair.geom2]
                for p, q in ((u, v), (v, u)):
                    if finger_contact([p]) and q.endswith("_main"):
                        hits.add(q)

        env.sim.step = step
    try:
        for x in cmd:
            obs, *_ = env.step(x.astype(float).copy())
    finally:
        if check:
            env.sim.step = base
    if check:
        assert cnt == 500, cnt
    return (state(obs)[:3] - begin) * 1000, sorted(hits)


def run(a):
    from world import make_env

    c = a.root
    q = c / "balance"
    q.mkdir(exist_ok=True)
    checking = a.mode == "check"
    folder = q / ("audit" if checking else "move")
    folder.mkdir(exist_ok=True)
    jobs = sorted(records(c), key=lambda x: (x["task"], x["tag"]))[
        a.worker - 1 :: a.count
    ]
    env = task = None
    try:
        for r in jobs:
            dest = folder / (r["tag"] + ".json")
            if dest.exists():
                continue
            if r["task"] != task:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, False)
            d = directory(c, r)
            start = np.load(d / "world.npy", allow_pickle=False)
            pre, seq = sequence(c, r)
            direction = unit(c, r)
            if checking:
                out = np.empty((2, 2, 3))
                contacts = []
                for f, k in np.ndindex(2, 2):
                    out[f, k], hit = simulate(env, start[f], pre, seq[k], True)
                    contacts.append(hit)
                with np.load(d / "end.npz", allow_pickle=False) as z:
                    assert np.array_equal(out[0], z["demo"])
                dist = (out[:, 1, :2] - out[:, 0, :2]) @ direction
                v = {
                    "i": r["i"],
                    "slot": r["m"],
                    "projection_mm": dist.round(6).tolist(),
                    "max_deviation_mm": float(abs(out[0] - out[1]).max()),
                    "contacts": contacts,
                }
                print(
                    "check",
                    r["tag"],
                    dist.round(3),
                    v["max_deviation_mm"],
                    contacts,
                    flush=True,
                )
            else:
                with np.load(q / (r["tag"] + ".npz"), allow_pickle=False) as z:
                    cmd = z["cmd"]
                    assert tuple(z["arms"]) == ARMS and cmd.shape == (
                        2,
                        3,
                        4,
                        2,
                        2,
                        10,
                        7,
                    )
                ends = np.empty((2, 3, 4, 2, 2, 3))
                for m, j, g, f, k in np.ndindex(ends.shape[:-1]):
                    ends[m, j, g, f, k], _ = simulate(
                        env, start[f], pre, cmd[m, j, g, f, k]
                    )
                assert np.isfinite(ends).all()
                project = (ends[..., 1, :2] - ends[..., 0, :2]) @ direction
                v = {"i": r["i"], "slot": r["m"], "along_mm": project.round(6).tolist()}
                print("run", r["tag"], flush=True)
            save(dest, v)
    finally:
        if env is not None:
            env.close()


def verify(c):
    audit = []
    for r in records(c):
        m = read(c / "balance/audit" / (r["tag"] + ".json"))
        assert (m["i"], m["slot"]) == (r["i"], r["m"])
        assert len(m["contacts"]) == 4
        m["used"] = bool(
            r["train"]
            and not any(m["contacts"])
            and min(m["projection_mm"]) > 10
            and m["max_deviation_mm"] == 0
        )
        audit.append(m)
    return audit


def learn(c):
    import hashlib

    import torch

    from coverage_change import model
    from experiment import noise_bank
    from tail_data import DRAWS, SEEDS

    audit = verify(c)
    q = c / "balance"
    examples = records(c)
    with np.load(c / "names_in/data.npz", allow_pickle=False) as z:
        idx = np.array([r["i"] for r in examples])
        local = z["local"][idx]
        age = z["age"][idx]
    obs = np.stack(
        [np.load(directory(c, r) / "h.npy", allow_pickle=False) for r in examples]
    )
    assert obs.shape == (64, 2, 2, 9, 2048)
    tr = np.flatnonzero([v["used"] for v in audit])
    n = len(tr)
    assert 0 < n <= 16 and all(examples[j]["train"] for j in tr)
    assert set(idx[tr]).isdisjoint([r["i"] for r in examples if not r["train"]])
    print("Training rows", n, "from", len(set(idx[tr])), "sources", flush=True)
    acts = np.stack([sequence(c, examples[j])[1] for j in tr]).astype(np.float32)
    assert acts.shape == (n, 2, 10, 7) and np.isfinite(acts).all()
    dev = "cuda"
    h, x, t, y = [torch.as_tensor(v, device=dev) for v in (obs, local, age, acts)]
    # A training batch contains both destinations twice. The second copy changes
    # the image and swaps the requested name, keeping the ordered actions fixed.
    cond = h[tr]
    fixed = cond[:, 0]
    flip = cond[:, 1].flip(1)
    same = torch.stack((fixed, fixed), dim=1).flatten(0, 2)
    both = torch.stack((fixed, flip), dim=1).flatten(0, 2)
    assert torch.equal(same[0::4], both[0::4]) and torch.equal(same[1::4], both[1::4])
    assert not torch.any(
        torch.eq(same.reshape(n, 4, -1)[:, 2:], both.reshape(n, 4, -1)[:, 2:]).all(-1)
    )
    tx = x[tr].repeat_interleave(4, dim=0)
    tt = t[tr].repeat_interleave(4, dim=0)
    ty = y[:, None].expand(-1, 2, -1, -1, -1).reshape(n * 4, 10, 7)
    valid = torch.ones(ty.shape[:2], device=dev)
    pred = np.empty((64, 2, 3, 4, 2, 2, 10, 7), dtype="float32")
    stats = []
    check = {}
    for b, (tag, features) in enumerate(zip(ARMS, (same, both), strict=True)):
        for j, seed in enumerate(SEEDS):
            torch.backends.cuda.matmul.allow_tf32 = True
            net = model(c / "fit", "repair", seed).train()
            assert sum(p.numel() for p in net.parameters()) == 1163687
            opt = torch.optim.AdamW(
                net.parameters(),
                lr=1e-4,
                betas=(0.9, 0.95),
                weight_decay=0.03,
                fused=True,
            )
            torch.manual_seed(seed + 741109)
            errors = []
            for _ in range(N):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.bfloat16):
                    loss = net.loss(features, tx, tt, ty, valid)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                errors.append(loss.detach())
            fingerprint = hashlib.sha256(
                torch.cuda.get_rng_state().cpu().numpy().tobytes()
            ).hexdigest()
            assert check.setdefault(seed, fingerprint) == fingerprint
            losses = torch.stack(errors)
            assert torch.isfinite(losses).all()
            stats.append(
                {
                    "seed": seed,
                    "arm": tag,
                    "first50": float(losses[:50].mean()),
                    "last50": float(losses[-50:].mean()),
                    "rng": fingerprint,
                }
            )
            torch.save(net.state_dict(), q / f"{tag}_{seed}.pt")
            torch.backends.cuda.matmul.allow_tf32 = False
            net.eval()
            with torch.inference_mode():
                ctx = net.project(h.flatten(0, 2))
                for g, draw in enumerate(DRAWS):
                    z = noise_bank(30, dev, draw)[idx, :10].repeat_interleave(4, dim=0)
                    cmd = net.full(
                        ctx,
                        x.repeat_interleave(4, dim=0),
                        t.repeat_interleave(4, dim=0),
                        z,
                    )
                    pred[:, b, j, g] = cmd.reshape(64, 2, 2, 10, 7).cpu().numpy()
            print(tag, seed, stats[-1]["last50"], flush=True)
    assert np.isfinite(pred).all() and abs(pred).max() <= 1
    for r, z in zip(examples, pred, strict=True):
        with (q / (r["tag"] + ".npz")).open("xb") as f:
            np.savez_compressed(f, cmd=z, arms=ARMS, seeds=SEEDS, draws=DRAWS)
    save(q / "log.json", stats)


def compact(c):
    audit = verify(c)
    q = c / "balance"
    logs = read(q / "log.json")
    assert len(logs) == 6
    rng = {}
    for v in logs:
        digest = v.pop("rng")
        assert rng.setdefault(v["seed"], digest) == digest
    items = []
    for r, m in zip(records(c), audit, strict=True):
        with np.load(q / (r["tag"] + ".npz"), allow_pickle=False) as z:
            assert tuple(z["arms"]) == ARMS
            assert tuple(z["seeds"]) == (20261219, 20261220, 20261221)
            assert tuple(z["draws"]) == (18031, 62193, 72247, 91214)
        run = read(q / "move" / (r["tag"] + ".json"))
        assert (run["i"], run["slot"]) == (r["i"], r["m"])
        items.append({**m, **run, "task": r["task"]})
    return {"rows": items, "training": logs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "learn", "move"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.count:
        raise ValueError("Check options")
    if a.mode == "learn":
        learn(a.root)
    else:
        run(a)
