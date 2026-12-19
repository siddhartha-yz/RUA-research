"""Change only the explicit time input on an otherwise fixed first-view policy."""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_confirm import path
from coverage_focus import SEEDS
from coverage_run import assignment

RATES = {"half": 0.5, "fast": 1.5}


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
    nets = [Captured(get_focus(c / "fit/seconds", "only8", s)) for s in SEEDS]
    conn, proc = launch(a.simulator)
    try:
        jobs = sorted(rows, key=lambda z: (z["task"], z["i"]))[a.worker - 1 :: a.count]
        for r in jobs:
            i = r["i"]
            stem = f"{i:03d}"
            a.dest = c / "speed" / stem
            a.dest.mkdir(exist_ok=True, parents=True)
            origin = c / f"worker{owners[i]}/capture"
            h = np.load(origin / f"linear{stem}_s2slowgo_000.npy", allow_pickle=False)
            for s, model in enumerate(nets):
                with np.load(
                    path(c, i, "seconds", s, 0, "go") / "policy.npz", allow_pickle=False
                ) as z:
                    digest = z["digests"][0]
                    initial = z["actions"][0]
                for k, rate in RATES.items():
                    name = f"{k}{s}go"
                    d = a.dest / name
                    if (d / "complete.json").exists():
                        continue
                    a.names = [name]
                    run(
                        a,
                        conn,
                        {**r, "original": None},
                        model,
                        {name: r["new"]},
                        series_steps=140,
                        linear_png=True,
                        image_every=10,
                        history_dir=origin,
                        fixed_context=(h, digest),
                        elapsed=True,
                        time_factor=rate,
                    )
                    with np.load(d / "policy.npz", allow_pickle=False) as z:
                        assert np.array_equal(initial, z["actions"][0])
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
        assert (
            sum(
                (c / "speed" / f"{r['i']:03d}" / f"{k}{s}go" / "complete.json").exists()
                for r in jobs
                for s in range(3)
                for k in RATES
            )
            == len(jobs) * 6
        )
        print("done", len(jobs) * 6, flush=True)
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def compact(c, rows):
    from coverage_extract import record

    location = read(c / "locations.json")
    out = []
    for r in rows:
        i = r["i"]
        stem = f"{i:03d}"
        ix = location[r["task"]][r["object"] + "_joint0"]
        with np.load(c / f"origins/{stem}.npz", allow_pickle=False) as z:
            home = z["state"][0, ix : ix + 2]
        for s in range(3):
            ref = path(c, i, "seconds", s, 0, "go")
            case = {"i": i, "seed": s}
            for k in ("normal", *RATES):
                if k == "normal":
                    d = ref
                    folder = "confirmed" if s else "anchored"
                else:
                    folder = "scaled"
                    d = c / "speed" / stem / f"{k}{s}go"
                v = record(stem + "/" + d.name, d.parent.parent, c / folder, 140)
                switches = v["switches"]
                with (
                    np.load(ref / "policy.npz", allow_pickle=False) as control,
                    np.load(d / "policy.npz", allow_pickle=False) as z,
                    np.load(d / "sim.npz", allow_pickle=False) as p,
                ):
                    assert np.array_equal(z["actions"][0], control["actions"][0])
                    assert np.array_equal(z["last"], control["last"])
                    assert np.array_equal(z["states"], p["poses"][:-1])
                    assert z["digests"][0] == control["digests"][0]
                    gap = float(
                        1000 * np.linalg.norm(p["motion"][-1, ix : ix + 2] - home)
                    )
                    assert np.count_nonzero(z["actions"][:, 6]) == 140
                case[k] = {
                    "switches": switches[:2],
                    "success": v["success"],
                    "contact": v["contact_ms"][0] > 0,
                    "gap_mm": round(gap, 5),
                    "strict": bool(v["success"] and gap <= 50),
                }
            out.append(case)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("live",))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--simulator", type=Path, required=True)
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.count:
        raise ValueError("invalid worker")
    live(a)
