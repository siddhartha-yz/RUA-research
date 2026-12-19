"""Collect autonomous keep and change runs. This worker does not compute scores."""

import argparse
import random
from pathlib import Path

from coverage_cases import read

CONFIG = {"s2": (160, 2000), "w2": (512, 2000), "s8": (160, 8000), "w8": (512, 8000)}
FIRST_SEED = 20261219


def assignment(rows):
    train = [r["i"] for r in rows if r["division"] == "train"]
    test = [r["i"] for r in rows if r["division"] != "train"]
    assert len(train) == 19 and len(test) == 13 and 23 in test
    rng = random.Random(290138)
    rng.shuffle(train)
    rng.shuffle(test)
    # Assign the extra test case to a worker with fewer training cases.
    return {
        **{i: j % 3 + 1 for j, i in enumerate(train)},
        **{i: (j + 1) % 3 + 1 for j, i in enumerate(test)},
    }


def order(rows, worker, phase="size", all_baselines=False):
    owners = assignment(rows)
    rng = random.Random(41369 + worker)
    mine = [r for r in rows if owners[r["i"]] == worker]
    if phase == "size":
        initial = [
            (r, "s2")
            for r in mine
            if all_baselines or r["division"] == "train" or r["i"] == 23
        ]
        more = [(r, tag) for r in mine for tag in ("s8", "w2", "w8")]
    elif phase == "sampling":
        from coverage_change import TAGS

        initial = []
        more = [(r, tag) for r in mine for tag in TAGS]
    else:
        raise ValueError(phase)
    rng.shuffle(more)
    for row, tag in sorted(
        initial, key=lambda z: (z[0]["i"] != 23, z[0]["task"])
    ) + sorted(more, key=lambda z: z[0]["task"]):
        arms = ["go", "stay"]
        rng.shuffle(arms)
        yield row, tag, arms


def get_model(directory, tag, seed=FIRST_SEED):
    import torch

    from policy import Expert

    width, step = CONFIG[tag]
    path = directory / f"w{width}_{seed}" / f"{step}.pt"
    net = Expert(dim=width).cuda()
    net.load_state_dict(
        torch.load(path, map_location="cuda", weights_only=True), strict=True
    )
    return net.eval()


def run(a):
    import torch

    from grip_live import run as play
    from reaction_run import launch
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    folder = a.dest
    plans = read(a.inp / "pairs.json")
    if a.phase == "size":
        nets = {k: Captured(get_model(a.fit, k)) for k in CONFIG}
    else:
        from coverage_change import TAGS, model

        nets = {k: Captured(model(a.fit, k, FIRST_SEED)) for k in TAGS}
    conn, proc = launch(a.simulator)
    try:
        for r, tag, arms in order(plans, a.worker, a.phase, a.all_baselines):
            row = {**r, "original": None}
            i = row["i"]
            a.dest = folder / f"{i:03d}"
            a.dest.mkdir(parents=True, exist_ok=True)
            for which in arms:
                change = which == "go"
                name = tag + which
                if (a.dest / name / "complete.json").exists():
                    continue
                a.names = [name]
                print("case", i, name, flush=True)
                play(
                    a,
                    conn,
                    row,
                    nets[tag],
                    {name: row["new"] if change else ""},
                    series_steps=140 if change else 60,
                )
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "capture", "fit", "simulator", "inp", "dest"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--worker", type=int, required=True, choices=(1, 2, 3))
    p.add_argument(
        "--all-baselines",
        action="store_true",
        help="Collect all 13 held-out s2 pairs instead of reusing prior traces.",
    )
    p.add_argument("--phase", choices=("size", "sampling"), default="size")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(p.parse_args())
