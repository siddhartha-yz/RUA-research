"""Compare one initial view vs self-observed updates with phase or elapsed time.

No target position or future demonstration reaches the controller.
"""

import argparse
import random
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_focus import SEEDS
from coverage_route import captured, train_aligned
from coverage_run import FIRST_SEED, assignment

TRAIN = ("ticked", "fixed", "seconds")
MODELS = ("stop", "fixed", "seconds", "ticked")


def train(a):
    for seed in a.seeds:
        for k in a.tags:
            if k in TRAIN:
                train_aligned(a, k, [seed])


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
        tag: Captured(
            get_focus(
                c / "fit" / ("fullview" if tag == "stop" else tag), "only8", FIRST_SEED
            )
        )
        for tag in a.tags
    }
    rng = random.Random(91822)
    conn, proc = launch(a.simulator)
    try:
        for r in sorted(rows, key=lambda z: (z["task"], z["i"]))[
            a.worker - 1 :: a.workers
        ]:
            i = r["i"]
            stem = f"{i:03d}"
            a.dest = c / "anchor" / stem
            a.dest.mkdir(exist_ok=True, parents=True)
            past = c / f"worker{owners[i]}/capture"
            jobs = [(k, b) for k in a.tags for b in ("stay", "go")]
            rng.shuffle(jobs)
            for k, b in jobs:
                label = k + b
                current = a.dest / label
                if (current / "complete.json").exists():
                    continue
                h = np.load(
                    past / f"linear{stem}_s2slow{b}_000.npy", allow_pickle=False
                )
                with np.load(
                    c / f"light/{stem}/s2slow{b}/policy.npz", allow_pickle=False
                ) as p:
                    digest = str(p["digests"][0])
                if k == "ticked":
                    assert a.capture is not None and a.model is not None
                a.names = [label]
                run(
                    a,
                    conn,
                    {**r, "original": None},
                    nets[k],
                    {label: r["new"] if b == "go" else ""},
                    series_steps=140 if b == "go" else 60,
                    linear_png=True,
                    image_every=10,
                    history_dir=past,
                    fixed_context=None if k == "ticked" else (h, digest),
                    elapsed=k in ("ticked", "seconds"),
                )
                if k == "ticked":
                    assert np.array_equal(
                        h,
                        np.load(
                            a.capture / f"linear{stem}_{label}_000.npy",
                            allow_pickle=False,
                        ),
                    )
                if k == "stop":
                    with (
                        np.load(
                            c / f"route/{stem}/fullview{b}/policy.npz",
                            allow_pickle=False,
                        ) as ref,
                        np.load(current / "policy.npz", allow_pickle=False) as out,
                    ):
                        for f in ("actions", "states", "last", "digests"):
                            assert np.array_equal(out[f][:10], ref[f][:10])
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def compact(c, rows):
    from coverage_extract import record
    from coverage_handoff import cutoffs

    checks = {}
    present = {p.name.rsplit("_", 1)[0] for p in c.glob("worker?/capture/linear*.npy")}
    location = read(c / "locations.json")
    for tag in TRAIN:
        folder = c / "fit" / tag
        audit = read(folder / "source.json")
        assert len(audit) == 38 and sum(len(v["identical"]) for v in audit) == 476
        assert not any(any(v["identical"]) for v in audit)
        checks[tag] = []
        for seed in SEEDS:
            d = folder / f"focus_{seed}"
            origin = c / f"fit/fullview/focus_{seed}"
            log = read(d / "done.json")
            assert (
                log["parameters"] == 1163687
                and log["pairs"] == 19
                and log["seed"] == seed
            )
            assert log["checks"][-1]["step"] == 8000
            for end in (2000, 8000):
                with (
                    np.load(d / f"sample_{end}.npz", allow_pickle=False) as p,
                    np.load(origin / f"sample_{end}.npz", allow_pickle=False) as q,
                ):
                    assert np.array_equal(p["keys"], q["keys"]) and np.array_equal(
                        p["counts"], q["counts"]
                    )
                    assert set(p["keys"]) == {
                        r["id"] for r in rows if r["division"] == "train"
                    }
            checks[tag].append(
                {"seed": seed, "last_loss": log["checks"][-1]["avg_loss"]}
            )
    out = []
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        v = {"i": i}
        ix = location[row["task"]][row["object"] + "_joint0"]
        with np.load(c / f"origins/{stem}.npz", allow_pickle=False) as z:
            home = z["state"][0, ix : ix + 2]
        with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as z:
            closing = cutoffs(z)["reach"]
        with np.load(c / f"demos/{stem}/demogo/sim.npz", allow_pickle=False) as z:
            demo = z["poses"]
        for tag in ("fullview", *MODELS):
            arms = v[tag] = {}
            for b in ("stay", "go"):
                n = 60 if b == "stay" else 140
                key = f"{stem}/{tag}{b}"
                run, info = (
                    ("route", "routed") if tag == "fullview" else ("anchor", "anchored")
                )
                result = record(key, c / run, c / info, n)
                for k in ("input_to_send_us", "prepared_to_send_us", "wall_seconds"):
                    result.pop(k)
                cur = c / run / key
                with (
                    np.load(
                        c / f"route/{stem}/fullview{b}/policy.npz", allow_pickle=False
                    ) as ref,
                    np.load(cur / "policy.npz", allow_pickle=False) as p,
                    np.load(cur / "sim.npz", allow_pickle=False) as z,
                ):
                    t = 10 if tag == "stop" else 1
                    for k in ("states", "last", "digests"):
                        assert np.array_equal(p[k][:t], ref[k][:t])
                    if tag == "stop":
                        assert np.array_equal(p["actions"][:t], ref["actions"][:t])
                    assert np.array_equal(p["states"], z["poses"][:-1])
                    prefix = f"linear{stem}_{tag}{b}_"
                    if tag in ("ticked", "fullview"):
                        values = np.stack(
                            [captured(c, prefix + f"{j:03d}") for j in range(0, n, 10)]
                        )
                        assert np.array_equal(
                            values[0], captured(c, f"linear{stem}_s2slow{b}_000")
                        )
                        assert np.array_equal(
                            p["last"], values[:, 0].repeat(10, axis=0)
                        )
                    else:
                        assert np.array_equal(
                            p["last"], ref["last"][:1].repeat(n, axis=0)
                        )
                        assert prefix.removesuffix("_") not in present
                    if b == "go":
                        result["gap_mm"] = round(
                            float(
                                1000
                                * np.linalg.norm(z["motion"][-1, ix : ix + 2] - home)
                            ),
                            5,
                        )
                        limit = min(len(demo), n + 1)
                        errors = (
                            np.linalg.norm(
                                (z["poses"][:limit] - demo[:limit])[:, :3], axis=-1
                            )
                            * 1000
                        )
                        result["hand_errors_mm"] = errors[::10].round(5).tolist()
                        result["at_close_mm"] = round(float(errors[closing]), 5)
                arms[b] = result
        out.append(v)
    return {"checks": checks, "rows": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "live"))
    for k in (
        "root",
        "data",
        "features",
        "tail",
        "pack",
        "simulator",
        "model",
        "capture",
    ):
        p.add_argument("--" + k, type=Path, required=k == "root")
    p.add_argument("--tags", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.workers:
        raise ValueError("Check worker and assertions")
    (train if a.mode == "train" else live)(a)
