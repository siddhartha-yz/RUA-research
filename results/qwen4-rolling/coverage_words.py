"""Match previous and new utterances and image source at the physical reach fork."""

import argparse
from pathlib import Path

import numpy as np

from coverage_balance import sequence, simulate, unit, verify
from coverage_cases import read, save
from coverage_swap import directory, records

# (training image, training initial instruction, training new instruction)
VARIANTS = ((0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1))


def matched(c):
    rows = records(c)
    chosen = [r for r, v in zip(rows, verify(c), strict=True) if v["used"]]
    result = []
    for r in rows:
        if r["train"]:
            continue
        known = [
            q for q in chosen if q["task"] == r["task"] and q["names"] == r["names"]
        ]
        if known:
            result.append((r, min(known, key=lambda q: q["i"])))
    assert len(result) == 19 and len({x[0]["i"] for x in result}) == 13
    return result


def encode(a):
    from grip_query import Observe, picture

    c = a.root
    q = c / "words"
    q.mkdir(exist_ok=True)
    obs = Observe(a.model, a.capture)
    items = read(c / "names_in/items.json")
    try:
        cache = {}
        for job in matched(c):
            r, ref = job
            dest = q / (r["tag"] + ".npy")
            if dest.exists():
                continue
            out = []
            for v, (image, old, new) in enumerate(VARIANTS):
                prev = items[job[old]["i"]]["initial"]
                d = directory(c, job[image])
                text = items[job[new]["i"]]["original"]
                block = np.empty((2, 2, 9, 2048), dtype=np.float32)
                for f, b in np.ndindex(2, 2):
                    wording = text[job[new]["ids"][b]]
                    key = (d, f, prev, wording)
                    if key not in cache:
                        tag = f"mix{r['tag']}_{v}{f}{b}"
                        p = a.capture / (tag + ".npy")
                        if not p.exists():
                            obs.request(tag, picture(d / f"{f}.png"), prev, wording)
                        h = np.load(p, allow_pickle=False)
                        assert h.shape == (9, 2048) and np.isfinite(h).all()
                        cache[key] = h
                    block[f, b] = cache[key]
                if old == new == image:
                    assert np.array_equal(
                        block, np.load(d / "h.npy", allow_pickle=False)
                    )
                out.append(block)
            with dest.open("xb") as fd:
                np.save(fd, np.stack(out), allow_pickle=False)
            print(r["tag"], ref["tag"], len(cache), flush=True)
    finally:
        obs.s.close()


def predict(c, variant_names=VARIANTS, part="words"):
    import torch

    from coverage_change import model
    from experiment import noise_bank
    from tail_data import DRAWS, SEEDS

    torch.backends.cuda.matmul.allow_tf32 = False
    rows = records(c)
    jobs = matched(c)
    idx = np.array([q["i"] for q in rows])
    chosen = np.array([rows.index(q) for q, _ in jobs])
    q = c / part
    with np.load(c / "names_in/data.npz", allow_pickle=False) as z:
        x = torch.as_tensor(z["local"][idx], device="cuda").repeat_interleave(4, dim=0)
        age = torch.as_tensor(z["age"][idx], device="cuda").repeat_interleave(4, dim=0)
    base = np.stack(
        [np.load(directory(c, r) / "h.npy", allow_pickle=False) for r in rows]
    )
    obs = np.stack(
        [np.load(q / (r["tag"] + ".npy"), allow_pickle=False) for r, _ in jobs]
    )
    assert obs.shape == (19, len(variant_names), 2, 2, 9, 2048)
    if part == "words":
        assert np.array_equal(obs[:, 0], base[chosen])
    pred = np.empty((19, len(variant_names), 3, 4, 2, 2, 10, 7), dtype=np.float32)
    with torch.inference_mode():
        for j, seed in enumerate(SEEDS):
            net = model(c / "fit", "repair", seed)
            net.load_state_dict(
                torch.load(
                    c / f"balance/both_layouts_{seed}.pt",
                    map_location="cuda",
                    weights_only=True,
                )
            )
            net.eval()
            for k in range(len(variant_names)):
                # Keep the same batch shape, row order and noise as the balanced arms.
                curr = base.copy()
                curr[chosen] = obs[:, k]
                ctx = net.project(torch.as_tensor(curr, device="cuda").flatten(0, 2))
                for g, draw in enumerate(DRAWS):
                    z = noise_bank(30, "cuda", draw)[idx, :10].repeat_interleave(
                        4, dim=0
                    )
                    cmd = net.full(ctx, x, age, z)
                    pred[:, k, j, g] = (
                        cmd.reshape(64, 2, 2, 10, 7).cpu().numpy()[chosen]
                    )
            print(seed, flush=True)
    assert np.isfinite(pred).all() and np.max(abs(pred)) <= 1
    for (r, _), a in zip(jobs, pred, strict=True):
        if part == "words":
            with np.load(c / f"balance/{r['tag']}.npz", allow_pickle=False) as z:
                assert np.array_equal(a[0], z["cmd"][1])
        else:
            assert part == "sights"
            with np.load(c / f"words/{r['tag']}.npz", allow_pickle=False) as z:
                assert np.array_equal(a[[0, 7]], z["cmd"][[3, 5]])
        with (q / (r["tag"] + ".npz")).open("xb") as fd:
            np.savez_compressed(
                fd, cmd=a, variants=variant_names, seeds=SEEDS, draws=DRAWS
            )


def move(a, variant_names=VARIANTS, part="words"):
    from world import make_env

    c = a.root
    q = c / part
    jobs = sorted(matched(c), key=lambda pair: (pair[0]["task"], pair[0]["tag"]))
    env = task = None
    try:
        for r, _ in jobs[a.worker - 1 :: a.count]:
            dest = q / (r["tag"] + ".json")
            if dest.exists():
                continue
            if r["task"] != task:
                if env is not None:
                    env.close()
                task = r["task"]
                env = make_env(task, 10, False)
            pre, _ = sequence(c, r)
            starts = np.load(directory(c, r) / "world.npy", allow_pickle=False)
            with np.load(q / (r["tag"] + ".npz"), allow_pickle=False) as z:
                cmd = z["cmd"]
                assert cmd.shape == (len(variant_names), 3, 4, 2, 2, 10, 7)
                assert np.array_equal(z["variants"], variant_names)
            ends = np.empty((*cmd.shape[:-2], 3))
            cache = {}
            for k, j, g, f, b in np.ndindex(ends.shape[:-1]):
                seq = cmd[k, j, g, f, b]
                key = (f, seq.tobytes())
                if key not in cache:
                    cache[key] = simulate(env, starts[f], pre, seq)[0]
                ends[k, j, g, f, b] = cache[key]
            v = ((ends[..., 1, :2] - ends[..., 0, :2]) @ unit(c, r)).round(6)
            if part == "words":
                orig = read(c / f"balance/move/{r['tag']}.json")
                assert np.array_equal(v[0], orig["along_mm"][1])
            else:
                assert part == "sights"
                orig = read(c / f"words/{r['tag']}.json")
                assert np.array_equal(v[[0, 7]], np.asarray(orig["along_mm"])[[3, 5]])
            save(dest, {"along_mm": v.tolist(), "runs": len(cache)})
            print(r["tag"], len(cache), flush=True)
    finally:
        if env is not None:
            env.close()


def compact(c):
    rows = []
    items = read(c / "names_in/items.json")
    for r, ref in matched(c):
        d = c / "words"
        tag = r["tag"]
        h = np.load(d / (tag + ".npy"), allow_pickle=False)
        assert np.isfinite(h).all()
        for k, obj in ((0, r), (-1, ref)):
            assert np.array_equal(
                h[k], np.load(directory(c, obj) / "h.npy", allow_pickle=False)
            )
        initial = items[r["i"]]["initial"] == items[ref["i"]]["initial"]
        new = [
            items[r["i"]]["original"][j] == items[ref["i"]]["original"][k]
            for j, k in zip(r["ids"], ref["ids"], strict=True)
        ]
        for j in range(2):
            if new[j]:
                assert np.array_equal(h[0, :, j], h[2, :, j])
            if initial:
                assert np.array_equal(h[0, :, j], h[1, :, j])
        points = [
            np.array(read(directory(c, obj) / "view.json")[0]["xyz"])[:, :2]
            for obj in (r, ref)
        ]
        delta = 1000 * np.linalg.norm(points[1] - points[0], axis=-1)
        rows.append(
            {
                "i": r["i"],
                "slot": r["m"],
                "ref": [ref["i"], ref["m"]],
                "same_initial": initial,
                "same_new": new,
                "locations_mm": delta.round(5).tolist(),
                **read(d / (tag + ".json")),
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("encode", "predict", "move"))
    for k in ("root", "capture", "model"):
        p.add_argument("--" + k, type=Path, required=k == "root")
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.count:
        raise ValueError("Invalid run")
    if a.mode == "encode":
        encode(a)
    elif a.mode == "predict":
        predict(a.root)
    else:
        move(a)
