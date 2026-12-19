"""Give the old or retrained head the same expert prefix. All these trials are assisted."""

import argparse
import random
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_run import FIRST_SEED, assignment, get_model


def cutoffs(f):
    a = f["a1"]
    release, close, final = (np.flatnonzero(a[1:, 6] * a[:-1, 6] < 0) + 1).tolist()
    assert 10 <= release < release + 5 < close < close + 8 < final < len(a)
    return {"drop": release + 5, "reach": close, "carry": close + 8}


def main(a):
    import torch

    from coverage_change import model
    from grip_live import run
    from reaction_run import launch
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    plans = read(a.inp / "pairs.json")
    owners = assignment(plans)
    nets = {
        "s2": Captured(get_model(a.fit, "s2")),
        "repair": Captured(model(a.fit, "repair", FIRST_SEED)),
    }
    folder = a.dest
    rng = random.Random(910937 + a.worker)
    conn, proc = launch(a.simulator)
    try:
        for row in sorted(plans, key=lambda r: (r["task"], r["i"])):
            i = row["i"]
            if owners[i] != a.worker:
                continue
            a.dest = folder / f"{i:03d}"
            a.dest.mkdir(parents=True, exist_ok=True)
            cache = {}
            with np.load(a.inp / "pairs" / f"{i:03d}.npz", allow_pickle=False) as f:
                ends = cutoffs(f)
            jobs = [(tag, stage) for stage in ends for tag in nets]
            rng.shuffle(jobs)
            for tag, stage in jobs:
                name = tag + stage + "go"
                if (a.dest / name / "complete.json").is_file():
                    continue
                a.names = [name]
                print(i, name, ends[stage], flush=True)
                run(
                    a,
                    conn,
                    {**row, "original": None},
                    nets[tag],
                    {name: row["new"]},
                    series_steps=140,
                    take=ends[stage],
                    common=cache,
                )
                root = a.archive if i < 100 and tag == "s2" else a.runs
                with (
                    np.load(a.dest / name / "policy.npz", allow_pickle=False) as z,
                    np.load(
                        root / f"{i:03d}" / (tag + "go") / "policy.npz",
                        allow_pickle=False,
                    ) as b,
                ):
                    for k in ("predictions", "last", "digests", "states"):
                        assert np.array_equal(z[k][0], b[k][0])
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "dest", "runs", "fit", "archive", "capture", "model", "simulator"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--worker", type=int, required=True, choices=(1, 2, 3))
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
