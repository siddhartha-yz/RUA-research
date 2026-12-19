"""Two partial controls between the recorded release and the next grasp. Assisted diagnostics only."""

import argparse
import random
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_handoff import cutoffs
from coverage_run import assignment, get_model

PARTS = ("xyz", "other")


def verify_commands(p, meta, actual):
    stop = meta["steps"]
    start = meta["full_steps"]
    assert 0 < start < stop < len(actual)
    part = meta["partial"]
    assert part in PARTS
    ref = p["predictions"].astype(float).copy()
    ref[:start] = actual[:start]
    if part == "xyz":
        ref[start:stop, :3] = actual[start:stop, :3]
    else:
        ref[start:stop, 3:] = actual[start:stop, 3:]
    assert np.array_equal(ref, p["actions"])
    assert not np.array_equal(ref[start:stop], actual[start:stop])
    assert not np.array_equal(ref[start:stop], p["predictions"][start:stop])


def path(c, i, part):
    stem = f"{i:03d}"
    if part in PARTS:
        return c / "reach" / stem / ("s2" + part + "reachgo")
    return c / "transfers" / stem / ("s2" + part + "go")


def check(c, i, part):
    assert part in PARTS
    folder = path(c, i, part)
    meta = read(folder / "forced.json")
    stem = f"{i:03d}"
    base = path(c, i, "drop")
    with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as pair:
        stops = cutoffs(pair)
        assert meta == {
            "steps": stops["reach"],
            "full_steps": stops["drop"],
            "partial": part,
        }
        before = stops["drop"]
        with (
            np.load(folder / "policy.npz", allow_pickle=False) as p,
            np.load(base / "policy.npz", allow_pickle=False) as b,
        ):
            verify_commands(p, meta, pair["a1"])
            for k in ("states", "predictions", "digests", "last"):
                assert np.array_equal(p[k][: before + 1], b[k][: before + 1])
            with (
                np.load(folder / "sim.npz", allow_pickle=False) as z,
                np.load(base / "sim.npz", allow_pickle=False) as v,
            ):
                assert np.array_equal(
                    v["motion"][: before * 5 + 1], z["motion"][: before * 5 + 1]
                )
                assert np.array_equal(p["states"], z["poses"][:-1])


def main(a):
    import torch

    from coverage_carry import prior
    from grip_live import run
    from reaction_run import launch
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    plans = read(a.inp / "pairs.json")
    owners = assignment(plans)
    net = Captured(get_model(a.fit, "s2"))
    rng = random.Random(411365 + a.worker)
    conn, proc = launch(a.simulator)
    try:
        for row in sorted(plans, key=lambda r: (r["task"], r["i"])):
            i = row["i"]
            if owners[i] != a.worker:
                continue
            stem = f"{i:03d}"
            with np.load(a.inp / f"pairs/{stem}.npz", allow_pickle=False) as pair:
                stops = cutoffs(pair)
            # Only the strictly shared observations may be reused.
            common = {
                k: h
                for k, h in prior(a, row, stops["carry"]).items()
                if k[3] <= stops["drop"]
            }
            assert len(common) == stops["drop"] + 1
            a.dest = a.root / "reach" / stem
            a.dest.mkdir(parents=True, exist_ok=True)
            parts = list(PARTS)
            rng.shuffle(parts)
            for part in parts:
                folder = path(a.root, i, part)
                if not (folder / "complete.json").is_file():
                    name = folder.name
                    a.names = [name]
                    run(
                        a,
                        conn,
                        {**row, "original": None},
                        net,
                        {name: row["new"]},
                        series_steps=140,
                        take=stops["drop"],
                        common=common,
                        partial_reach=(stops["reach"], part),
                    )
                assert len(common) == stops["drop"] + 1
                check(a.root, i, part)
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def compact(c, rows):
    from coverage_extract import record

    data = []
    for row in rows:
        i = row["i"]
        stem = f"{i:03d}"
        with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as pair:
            stops = cutoffs(pair)
        end = stops["reach"]
        item = {"i": i, "gap": {}, "hold": {}}
        with np.load(path(c, i, "reach") / "sim.npz", allow_pickle=False) as z:
            gt = z["poses"][end, :3]
        for part in ("drop", *PARTS, "reach"):
            folder = path(c, i, part)
            with np.load(folder / "policy.npz", allow_pickle=False) as p:
                delta = p["states"][end, :3] - gt
                item["gap"][part] = round(float(np.linalg.norm(delta) * 1000), 5)
                item["hold"][part] = bool(p["actions"][end, 6] > 0)
            if part in PARTS:
                check(c, i, part)
                item[part] = record(
                    stem + "/" + folder.name,
                    c / "reach",
                    c / "reached",
                    140,
                    phase="reach",
                )
        data.append(item)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("inp", "root", "model", "capture", "fit", "simulator"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--worker", type=int, choices=(1, 2, 3), required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
