"""Diagnose recorded and repeated executions of one uneditable amount trial.

Raw camera packets and model states stay local. No repeated trial is scored.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scene import frozen

NAMES = ("same", "placebo", "flip")


def changes(ref, new):
    a, b = ref["actions"], new["actions"]
    n = min(len(a), len(b))
    diff = np.abs(a[:n] - b[:n])
    steps = np.flatnonzero(diff.any(1))
    result = {
        "digest": frozen(b)[:16],
        "steps": len(b),
        "first_different_action_1based": int(steps[0]) + 1 if len(steps) else None,
        "different_steps": len(steps),
        "max_absolute_action_delta": float(diff.max()),
        "same_finger": bool((a[:n, 6] == b[:n, 6]).all()),
        "same_checks": np.array_equal(ref["checks"], new["checks"]),
    }
    if len(steps):
        np.testing.assert_array_equal(
            ref["states"][: steps[0] + 1], new["states"][: steps[0] + 1]
        )
        result["max_delta_at_first_difference"] = float(diff[steps[0]].max())
    return result


def recorded(path):
    records = {k: json.loads((path / (k + ".json")).read_bytes()) for k in NAMES}
    for key in (
        "message",
        "input",
        "init",
        "steps",
        "stable",
        "lift",
        "success",
        "opposite",
    ):
        assert all(x[key] == records["same"][key] for x in records.values())
    trials = {}
    for name in NAMES:
        with np.load(path / (name + ".npz")) as f:
            trials[name] = dict(f)
    for key in ("actions", "states", "checks"):
        np.testing.assert_array_equal(trials["placebo"][key], trials["flip"][key])
    return {k: changes(trials["same"], v) for k, v in trials.items()}


class Trace:
    def __init__(self, net, table):
        self.net, self.table = net, table
        self.calls = []

    def predict(self, packet):
        value = self.net.predict(packet)
        self.calls.append((self.table.n, *(x.copy() for x in packet), value.copy()))
        return value


def first_change(ref, new, net):
    for a, b in zip(ref, new):
        if all(np.array_equal(x, y) for x, y in zip(a, b, strict=True)):
            continue
        rgb = np.abs(a[1].astype(int) - b[1].astype(int))
        return {
            "tick": [a[0], b[0]],
            "different_rgb_values": int(np.count_nonzero(rgb)),
            "largest_rgb_difference": int(rgb.max()),
            "proprio_equal": np.array_equal(a[2], b[2]),
            "decision_equal": np.array_equal(a[3], b[3]),
            "max_action_change": float(np.max(np.abs(a[4] - b[4]))),
            "recompute_matches": [
                np.array_equal(net.predict(q[1:4]), q[4]) for q in (a, b)
            ],
            "change_rgb_only_recreates_second": np.array_equal(
                net.predict((b[1], a[2], a[3])), b[4]
            ),
        }
    return None


def rerun():
    from act import Infer
    from amount_tasks import TREATMENTS
    from motor_map import Latent
    from pulse_live import digest
    from pulse_swap import execute, load
    from pulse_task import Display
    from reveal_fork import group, target

    head_path, motor_path = Path("depth/temporal.npz"), Path("join_partial_1/5200.pt")
    head = Latent(head_path, factor=True)
    net = Infer(motor_path)
    path = Path("amLive27/carry/fee/024/6")
    r, events = load(path, head)
    assert digest(motor_path) == r["weights"] and digest(head_path) == r["readout"]
    work, features = group(Path("amProbe27"), 24, TREATMENTS)
    plan = {}
    if "pick" in events and events["pick"][0] < 80:
        plan[events["pick"][0]] = events["pick"][2]
    cut = min(events["dest"][0] if "dest" in events else r["steps"], 80)
    sends = [target(head, features, work[6, name]) for name in NAMES]
    assert all(not work[6, name]["begin"]["valid"] for name in NAMES)
    assert all(np.array_equal(sends[0], x) for x in sends)
    plan[80] = sends[0]
    alt = work[4, "same"]
    table = Display()
    runs = []
    try:
        for label in NAMES * 4:
            trace = Trace(net, table)
            meta, values = execute(
                table, trace, path, r, alt, label, plan, sends[0], 80, cut, 240
            )
            values = {k: np.asarray(v) for k, v in values.items()}
            if not runs:
                base, requests = values, trace.calls
            stats = changes(base, values)
            stats.update(
                arm=label,
                ok=meta["success"],
                other=meta["opposite"],
                first_changed_call=first_change(requests, trace.calls, net),
            )
            runs.append(stats)
    finally:
        table.close()
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--recorded-only", action="store_true")
    a = p.parse_args()
    report = {"original": recorded(Path("amFork27/fee/024/6"))}
    if not a.recorded_only:
        report["additional_unscored"] = rerun()
    a.out.write_text(
        json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
