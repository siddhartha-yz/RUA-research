"""Train the same focused action head, changing only the 38 vectors at the fork."""

import argparse
import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_focus import SEEDS
from coverage_run import FIRST_SEED, assignment

VARIANTS = ("samepic", "rendered")
ALL = ("only8", *VARIANTS)


def align(a):
    import torch

    from coverage_fit import train
    from coverage_focus import dataset

    c = a.root
    a.inp = c / "input"
    a.fit = c / "fit"
    bank, dev, norm = dataset(a)
    rows = read(c / "input/pairs.json")
    owners = assignment(rows)
    ids = {r["id"]: r["i"] for r in rows if r["division"] == "train"}
    assert len(ids) == 19 and set(ids) == set(bank.early.keys)
    slots = bank.context[bank.starts]
    assert len(slots.flatten().unique()) == 38
    assert bank.features.dtype == bank.early.c.dtype == torch.float16
    for tag in a.variants:
        new = bank.features.clone()
        audit = []
        for ix, uid in enumerate(bank.early.keys):
            i = ids[uid]
            stem = f"{i:03d}"
            if tag == "samepic":
                v = np.load(c / "same" / (stem + ".npy"), allow_pickle=False)
            else:
                folder = c / f"worker{owners[i]}/capture"
                v = np.stack(
                    [
                        np.load(
                            folder / f"linear{stem}_s2slow{arm}_000.npy",
                            allow_pickle=False,
                        )
                        for arm in ("stay", "go")
                    ]
                )
            assert v.shape == (2, 9, 2048) and np.isfinite(v).all()
            x = torch.as_tensor(v, dtype=new.dtype, device=new.device)
            new[slots[ix]] = x
            audit.append(
                {
                    "i": i,
                    "identical": [
                        torch.equal(x[b], bank.early.c[ix, b + 1]) for b in (0, 1)
                    ],
                }
            )
            for b in range(2):
                start = bank.starts[ix, b].item()
                assert torch.all(bank.context[start : start + 10] == slots[ix, b])
                assert bank.context[start + 10] != slots[ix, b]
        changed = (bank.features != new).flatten(1).any(1)
        changed[slots.flatten()] = False
        assert not changed.any()
        nxt = replace(
            bank, features=new, early=replace(bank.early, c=bank.early.c.clone())
        )
        nxt.early.c[:, 1:] = new[slots]
        assert torch.equal(nxt.early.c[:, 0], bank.early.c[:, 0])
        dest = a.fit / tag
        dest.mkdir(exist_ok=True)
        if not (dest / "source.json").exists():
            save(dest / "source.json", audit)
        assert read(dest / "source.json") == audit
        for seed in a.seeds:
            origin = a.fit / f"focus_{seed}"
            root = dest / f"focus_{seed}"
            if not (root / "done.json").exists():
                train(nxt, dev, 160, seed, dest, None, shared_norm=norm)
            for n in (2000, 8000):
                base, updated = [
                    torch.load(r / f"{n}.pt", map_location="cpu", weights_only=True)
                    for r in (origin, root)
                ]
                for k in ("cm", "cs", "lm", "ls", "am", "ass", "freq", "slot_t"):
                    assert torch.equal(updated[k], base[k])
                assert any(not torch.equal(updated[k], base[k]) for k in base)
                with (
                    np.load(origin / f"sample_{n}.npz", allow_pickle=False) as old,
                    np.load(root / f"sample_{n}.npz", allow_pickle=False) as new_draw,
                ):
                    for k in ("counts", "keys"):
                        assert np.array_equal(old[k], new_draw[k])
            print("matched", tag, seed, flush=True)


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
    nets = {
        k: Captured(get_focus(c / "fit" / k, "only8", FIRST_SEED)) for k in VARIANTS
    }
    rng = random.Random(a.worker + 77903)
    conn, proc = launch(a.simulator)
    try:
        for row in sorted(rows, key=lambda r: (r["task"], r["i"])):
            i = row["i"]
            if owners[i] != a.worker:
                continue
            stem = f"{i:03d}"
            a.dest = c / "refresh" / stem
            a.dest.mkdir(parents=True, exist_ok=True)
            jobs = [(k, arm) for k in VARIANTS for arm in ("go", "stay")]
            rng.shuffle(jobs)
            for k, arm in jobs:
                label = k + arm
                if (a.dest / label / "complete.json").exists():
                    continue
                a.names = [label]
                run(
                    a,
                    conn,
                    {**row, "original": None},
                    nets[k],
                    {label: row["new"] if arm == "go" else ""},
                    series_steps=140 if arm == "go" else 60,
                    linear_png=True,
                    image_every=10,
                )
                prefix = f"linear{stem}_"
                now = np.load(
                    a.capture / (prefix + label + "_000.npy"), allow_pickle=False
                )
                base = np.load(
                    a.capture / (prefix + "s2slow" + arm + "_000.npy"),
                    allow_pickle=False,
                )
                assert np.array_equal(now, base)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def training(c, rows):
    ids = {r["id"]: r["i"] for r in rows if r["division"] == "train"}
    result = {}
    for tag in VARIANTS:
        folder = c / "fit" / tag
        audit = read(folder / "source.json")
        lookup = {v["i"]: v["identical"] for v in audit}
        assert len(lookup) == 19 and set(lookup) == set(ids.values())
        runs = []
        for seed in SEEDS:
            p = folder / f"focus_{seed}"
            origin = c / f"fit/focus_{seed}"
            report = read(p / "done.json")
            final = report["checks"][-1]
            assert (
                report["pairs"] == 19
                and report["parameters"] == 1163687
                and report["seed"] == seed
                and final["step"] == 8000
            )
            with (
                np.load(p / "sample_8000.npz", allow_pickle=False) as f,
                np.load(origin / "sample_8000.npz", allow_pickle=False) as q,
            ):
                for k in ("counts", "keys"):
                    assert np.array_equal(f[k], q[k])
                assert set(f["keys"].tolist()) == set(ids)
                w = f["counts"][:, 1:3, :10].sum(-1)
                altered = int(
                    sum(
                        int(k)
                        for key, pair in zip(f["keys"], w, strict=True)
                        for k, eq in zip(pair, lookup[ids[key]], strict=True)
                        if not eq
                    )
                )
            runs.append(
                {
                    "seed": seed,
                    "dev": final["dev"],
                    "seconds": final["seconds"],
                    "updated": altered,
                    "considered": int(w.sum()),
                }
            )
        result[tag] = {"audit": audit, "runs": runs}
    return result


def compact(c, rows):
    from coverage_extract import record

    out = []
    owners = assignment(rows)
    locations = read(c / "locations.json")
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        capture = c / f"worker{owners[i]}/capture"
        ref = c / "focus" / stem
        ix = locations[row["task"]][row["object"] + "_joint0"]
        with np.load(c / f"origins/{stem}.npz", allow_pickle=False) as o:
            home = o["state"][0, ix : ix + 3]
            initial = o["state"][-1]
        d = {"i": i}
        for tag in ALL:
            motors = {}
            for arm, n in (("stay", 60), ("go", 140)):
                keep = tag == "only8"
                label = tag + ("slow" if keep else "") + arm
                rollout = ref / label if keep else c / "refresh" / stem / label
                h = np.load(
                    capture / f"linear{stem}_{label}_000.npy", allow_pickle=False
                )
                match = np.load(
                    capture / f"linear{stem}_s2slow{arm}_000.npy", allow_pickle=False
                )
                assert np.array_equal(h, match)
                with (
                    np.load(rollout / "policy.npz", allow_pickle=False) as p,
                    np.load(rollout / "sim.npz", allow_pickle=False) as q,
                    np.load(
                        ref / ("only8slow" + arm) / "policy.npz", allow_pickle=False
                    ) as compare,
                ):
                    x = p["states"]
                    for k in ("digests", "states", "last"):
                        assert np.array_equal(p[k][0], compare[k][0])
                    assert np.array_equal(x, q["poses"][:-1]) and np.array_equal(
                        h[0], p["last"][0]
                    )
                    assert np.array_equal(p["actions"], p["predictions"])
                    assert np.array_equal(p["last"], p["last"][::10].repeat(10, axis=0))
                    with np.load(
                        c / f"demos/{stem}/demo{arm}/sim.npz", allow_pickle=False
                    ) as f:
                        assert np.array_equal(x[0], f["poses"][0])
                        distances = 1000 * np.linalg.norm(
                            x[:11, :3] - f["poses"][:11, :3], axis=1
                        )
                    motors[arm] = (x[10, :3], distances)
                    if keep:
                        continue
                    obs = record(stem + "/" + label, c / "refresh", c / "refreshed", n)
                    d.setdefault(tag, {})[arm] = obs
                    if arm == "go":
                        m = q["motion"]
                        assert np.allclose(m[0], initial, atol=1e-9, rtol=0)
                        obs["gap_mm"] = round(
                            float(1000 * np.linalg.norm(m[-1, ix : ix + 2] - home[:2])),
                            4,
                        )
                        obs["height_mm"] = round(
                            float(
                                1000 * (m[obs["held_last_ms"] // 20, ix + 2] - home[2])
                            ),
                            4,
                        )
            if not keep:
                d[tag]["mm"] = round(
                    float(np.linalg.norm(motors["go"][0] - motors["stay"][0]) * 1000), 5
                )
            d.setdefault("errors", {})[tag] = {
                key: v[1].round(6).tolist() for key, v in motors.items()
            }
        out.append(d)
    return {"training": training(c, rows), "cases": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "data",
        "pack",
        "features",
        "tail",
        "model",
        "capture",
        "simulator",
    ):
        p.add_argument("--" + k, type=Path, required=k == "root")
    p.add_argument("--train", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--worker", type=int, choices=(1, 2, 3))
    a = p.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    if a.train:
        align(a)
    else:
        assert a.worker is not None
        live(a)
