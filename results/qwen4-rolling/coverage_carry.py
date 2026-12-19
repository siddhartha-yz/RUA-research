"""Disentangle sampling and dialogue effects after the demonstrator has already grasped the new object."""

import argparse
import random
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_handoff import cutoffs
from coverage_run import FIRST_SEED, assignment, get_model

ARMS = (
    ("onset", ""),
    ("later", ""),
    ("s2", "target"),
    ("s2", "old"),
    ("repair", "target"),
    ("repair", "old"),
)


def imperative(token):
    x = token.removesuffix("_1").replace("_", " ")
    alias = {
        "bbq sauce": "barbecue sauce",
        "chocolate pudding": "pudding",
        "alphabet soup": "soup can",
    }
    return f"Put the {alias.get(x, x)} in the basket."


def prior(a, row, stop):
    i = row["i"]
    folder = a.root / f"transfers/{i:03d}"
    found = {}
    with np.load(folder / "s2carrygo/policy.npz", allow_pickle=False) as reference:
        for source in sorted(folder.glob("*/forced.json")):
            length = read(source)["steps"]
            assert length <= stop
            with np.load(source.parent / "policy.npz", allow_pickle=False) as p:
                for k in ("last", "states", "digests"):
                    assert np.array_equal(
                        reference[k][: length + 1], p[k][: length + 1]
                    )
                for j in range(length + 1):
                    capture = (
                        a.capture / f"grid{i:03d}_{source.parent.name}_{j:03d}.npy"
                    )
                    if not capture.is_file():
                        continue
                    key = (
                        row["id"],
                        row["initial"],
                        row["new"],
                        j,
                        bytes.fromhex(str(p["digests"][j])),
                    )
                    x = np.load(capture, allow_pickle=False)
                    assert np.array_equal(x[0], p["last"][j]) and x.shape == (9, 2048)
                    assert key not in found
                    found[key] = x
    assert len(found) == stop + 1
    return found


def verify(root, stem, tag, variant):
    base = root / "transfers" / stem
    folder = root / "carry" / stem / (tag + variant + "carrygo")
    old = base / ((tag if variant else "s2") + "carrygo")
    n = read(folder / "forced.json")["steps"]
    assert read(old / "forced.json")["steps"] == n
    with (
        np.load(folder / "policy.npz", allow_pickle=False) as p,
        np.load(old / "policy.npz", allow_pickle=False) as q,
    ):
        assert np.array_equal(p["actions"][:n], q["actions"][:n])
        for k in ("states", "digests"):
            assert np.array_equal(p[k][: n + 1], q[k][: n + 1])
        assert np.array_equal(p["last"][:n], q["last"][:n])
        assert (not np.array_equal(p["last"][n], q["last"][n])) == bool(variant)
        assert np.array_equal(p["predictions"][n:], p["actions"][n:])
        if variant:
            assert np.array_equal(p["predictions"][:n], q["predictions"][:n])
    with (
        np.load(folder / "sim.npz", allow_pickle=False) as p,
        np.load(old / "sim.npz", allow_pickle=False) as q,
    ):
        assert np.array_equal(p["motion"][: 5 * n + 1], q["motion"][: 5 * n + 1])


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
        tag: Captured((get_model if tag == "s2" else model)(a.fit, tag, FIRST_SEED))
        for tag in ("s2", "onset", "later", "repair")
    }
    rng = random.Random(197381 + a.worker)
    conn, proc = launch(a.simulator)
    try:
        for r in sorted(plans, key=lambda r: (r["task"], r["i"])):
            i = r["i"]
            if owners[i] != a.worker:
                continue
            stem = f"{i:03d}"
            with np.load(a.inp / f"pairs/{stem}.npz", allow_pickle=False) as z:
                n = cutoffs(z)["carry"]
            a.dest = a.root / "carry" / stem
            a.dest.mkdir(parents=True, exist_ok=True)
            cache = prior(a, r, n)
            jobs = list(ARMS)
            todo = {
                v
                for tag, v in jobs
                if v
                and not (a.dest / (tag + v + "carrygo") / "complete.json").is_file()
            }
            rng.shuffle(jobs)
            for tag, variant in jobs:
                name = tag + variant + "carrygo"
                if (a.dest / name / "complete.json").is_file():
                    verify(a.root, stem, tag, variant)
                    continue
                a.names = [name]
                fresh = (
                    imperative(r["target" if variant == "target" else "object"])
                    if variant
                    else None
                )
                run(
                    a,
                    conn,
                    {**r, "original": None},
                    nets[tag],
                    {name: r["new"]},
                    series_steps=140,
                    take=n,
                    common=cache,
                    after_take=fresh,
                )
                verify(a.root, stem, tag, variant)
                assert not list(a.capture.glob(f"grid{stem}_{name}_000.npy"))
                assert len(cache) <= n + 3
            assert len(cache) == n + 1 + len(todo)
            assert all(
                (a.dest / (tag + v + "carrygo") / "complete.json").exists()
                for tag, v in jobs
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
    for k in ("inp", "root", "fit", "model", "capture", "simulator"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--worker", type=int, choices=(1, 2, 3), required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
