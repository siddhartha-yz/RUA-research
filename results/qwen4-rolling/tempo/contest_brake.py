"""Limit how much movement a tentative decision can authorize.

The original placement decision, arrival time, camera exposures seen by the
LM and early pickup signal stay fixed. Cancel the remaining commands after a
specified lifetime, then wait for the real update while holding the fingers.
No new physical state is used as language evidence in this diagnostic.
"""

import argparse
from pathlib import Path

import numpy as np
from act import Infer
from contest_live import Head, digest
from demos import store
from pulse_swap import execute, load
from pulse_task import Display

LIMITS = (6, 12, 18, 24, 30, 36, 44, 52)


def timeline(r, ev, limit):
    if "latent" not in ev:
        return None
    start = ev["latent"][0]
    stop = ev["dest"][0] if "dest" in ev else r["steps"]
    assert start <= stop
    at = start + limit
    if at >= stop:
        return None
    plan = {start: ev["latent"][2], at: None}
    final = None
    if "dest" in ev:
        final = ev["dest"][2]
        plan[stop] = final
    return at, stop, plan, final


def run(a):
    head = Head(a.readout, a.gate)
    net = Infer(a.weights)
    keys = tuple(map(digest, [a.weights, a.readout, a.gate]))
    tab = Display()
    try:
        for i in range(a.count):
            for k in range(8):
                if (i * 8 + k) % a.workers != a.rank:
                    continue
                path = a.src / ("race" if i % 2 else "fee") / f"{i:03d}" / str(k)
                r, ev = load(path, head)
                assert r["kind"] == "early" and (r["case"], r["pair"]) == (i, k)
                assert (r["weights"], r["readout"], r["gate_tag"]) == keys
                for limit in a.limits:
                    method = f"cap{limit}"
                    stem = a.folder / method / f"{i:03d}" / str(k)
                    if stem.with_suffix(".json").exists():
                        continue
                    schedule = timeline(r, ev, limit)
                    if schedule is None:
                        continue
                    t, last, signals, final = schedule
                    record, z = execute(
                        tab, net, path, r, r, method, signals, final, t, t, 240
                    )
                    n = min(last, len(z["actions"]))
                    u = np.asarray(z["actions"])
                    assert (
                        t >= 1
                        and (u[t:n, :6] == 0).all()
                        and (u[t:n, 6] == u[t - 1, 6]).all()
                    )
                    record.update(
                        lifetime=limit,
                        pick=int(np.argmax(ev["latent"][2][:2])),
                        pick_tick=ev["latent"][0],
                        last=last if final is not None else None,
                    )
                    store(stem, record, z)
                    print(
                        i,
                        k,
                        limit,
                        t,
                        n,
                        record["success"],
                        record["steps"],
                        flush=True,
                    )
    finally:
        tab.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--gate", type=Path, default=Path("hazardNet/0.15-82723.npz"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--limits", type=int, nargs="+", default=list(LIMITS))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
