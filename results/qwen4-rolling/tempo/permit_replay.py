"""Causal controls for the same delivery times from the monitored LM stream.

Only the lifetime and use of each authorization are changed. The counterfactual
camera never goes back to the LM. An unrecorded action query takes one tick.
"""

import argparse
from pathlib import Path

import numpy as np

from act import Infer
from contest_live import digest
from demos import store
from extract import read
from permit_live import Translator
from pulse_swap import execute
from pulse_task import Display

MODES = ("identical", "free", "firm", "no_place", "no_final", "wait", "invert")


def events(path, head, kind):
    r = read(path.with_suffix(".json"))
    assert r["kind"] == kind and kind in ("contact", "strict", "locked")
    with np.load(path.with_suffix(".npz")) as z:
        hs = z["activations"]
    stage = {}
    active = []
    for x, h in zip(r["signals"], hs, strict=True):
        value, score, item = head.read(kind, x["stage"], h, stage)
        assert item == x["proposal"] and abs(score - x["score"]) < 1e-5
        if value is None:
            assert x["value"] is None and not x["active"]
            continue
        np.testing.assert_allclose(x["value"], value, atol=1e-5)
        if x["active"]:
            active.append((x["tick"], x["stage"], np.asarray(x["value"], dtype="f")))
    return r, active


def program(src, mode):
    plan = {}
    tentative = None
    for i, stage, y in src:
        if mode == "firm" and stage == "approach":
            continue
        if mode == "wait" and stage != "dest":
            continue
        if mode == "no_place" and stage in ("grasp", "place"):
            if stage == "place":
                continue
            y = y.copy()
            y[2:] = 0.0
        if mode == "no_final" and stage == "dest":
            continue
        if stage == "approach" and mode == "invert":
            y = y.copy()
            y[:2] = y[:2][::-1]
        plan[i] = (stage, y)
    for i, (stage, _) in plan.items():
        if stage == "approach":
            tentative = (i, min((t for t in plan if t > i), default=240))
    guard = []

    def veto(t, u):
        deny = (
            mode != "free"
            and tentative is not None
            and tentative[0] <= t < tentative[1]
            and u[6] > 0
        )
        if deny:
            assert not guard
            guard.append(t)
        return deny

    return plan, veto, guard


def branch(world, motor, path, r, signals, mode):
    base, _, _ = program(signals, "identical")
    sel, veto, guard = program(signals, mode)
    n = r["steps"]
    times = set(base) | set(sel)
    cuts = [
        i
        for i in times
        if i not in sel or i not in base or not np.array_equal(sel[i][1], base[i][1])
    ]
    if mode == "free":
        cuts.extend(x["tick"] for x in r["denied"])
    cut = min(cuts, default=n)
    last = next((v for s, v in sel.values() if s == "dest"), None)
    schedule = {i: v for i, (_, v) in sel.items()}
    record, z = execute(
        world,
        motor,
        path,
        r,
        r,
        mode,
        schedule,
        last,
        cut,
        cut,
        n if not cuts else 240,
        veto=veto,
    )
    if not cuts:
        assert guard == [x["tick"] for x in r["denied"]]
        assert record["changed"] is None
    record.update(guard=guard, timeline=[[i, stage] for i, (stage, _) in sel.items()])
    return record, z


def run(a):
    translator = Translator(a.kind, a.readout, a.gate)
    motor = Infer(a.weights)
    tags = tuple(map(digest, [a.weights, a.readout, a.gate]))
    world = Display()
    try:
        for i in range(a.start, a.start + a.count):
            for k in range(8):
                if (8 * i + k) % a.workers != a.rank:
                    continue
                f = (
                    a.source
                    / a.kind
                    / ("route" if i % 2 == 0 else "inventory")
                    / f"{i:03d}"
                    / str(k)
                )
                # demos.store publishes JSON atomically after the arrays. This
                # only overlaps jobs. The final sweep requires every source.
                if a.only_finished and not f.with_suffix(".json").is_file():
                    continue
                r, signals = events(f, translator, a.kind)
                assert (r["weights"], r["readout"], r["gate_tag"]) == tags
                assert (r["case"], r["pair"]) == (i, k)
                for name in a.methods:
                    out = a.folder / name / f"{i:03d}" / str(k)
                    if out.with_suffix(".json").is_file():
                        continue
                    record, z = branch(world, motor, f, r, signals, name)
                    store(out, record, z)
                    print(
                        i,
                        k,
                        name,
                        record["steps"],
                        record["success"],
                        record["changed"],
                        flush=True,
                    )
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--kind", choices=("contact", "strict", "locked"), default="contact")
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--gate", type=Path, default=Path("permitA/permit-82723-0.15.npz"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--methods", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument(
        "--only-finished",
        action="store_true",
        help="Start available trials while the live batch runs. Omit on the final sweep.",
    )
    run(p.parse_args())
