"""Fixed LM and arrival times on the original LIBERO-PRO camera and init.

Every new arm computes its own feedback actions. Camera samples for the
original arm are replayed from its archive to verify exact identity. After
divergence any new request at a previously unused tick takes one tick.
No simulation result is counted as a live success.
"""

import argparse
from pathlib import Path

import numpy as np
from act import form
from demos import store
from pro_live import CARDS, ENC, LM, Axis
from pro_world import OBJECT_ID, Pro, records
from reach_actor import policies
from reach_link import EXPECTED, check
from scene import NEUTRAL, frozen

from extract import read


def outcomes(t, arm, head, src, mode, experiment="reach"):
    original = mode == "aligned"
    r = read(src.with_suffix(".json"))
    assert r["mode"] == "aligned" and r["who"] == "qwen" and r["readout"] == LM["qwen"]
    assert r["device"]["digest"] == CARDS["aligned"] and r["device"]["encoder"] == ENC
    if original:
        assert arm.card == r["device"]
    elif experiment == "reach":
        check(mode, arm.card)
    elif experiment == "compose":
        from compose_replay import verify

        verify(mode, arm.card)
    else:
        assert experiment == "site" and arm.card["method"] == "site"
    arm.reset()
    with np.load(src.with_suffix(".npz")) as z:
        oi, past, motor, baseline, act, trace, calls, hidden = (
            z["initial"],
            z["states"],
            z["motor_rgb"],
            z["plans"],
            z["actions"],
            z["trace"],
            z["calls"],
            z["activations"],
        )
    events = {}
    for h, s in zip(hidden, r["signals"], strict=True):
        v, score = head(s["stage"], h)
        np.testing.assert_array_equal(v, s["value"])
        assert abs(score - s["score"]) < 1.0e-4
        if s["active"]:
            events[s["tick"]] = v
    assert (
        r["goal"] == t.origin
        and r["question"] == t.instruction
        and r["init"] == frozen(oi)
    )
    assert np.array_equal(oi, t.original[r["case"]])
    delay = {int(c[0]): int(c[1] - c[0]) for c in calls}
    assert all(d >= 1 for d in delay.values())
    obs = t.reset(oi)
    initial = t.snapshot()
    np.testing.assert_array_equal(initial, past[0])
    item = int(OBJECT_ID[r["goal"]])
    known = queued = None
    ref = -1
    previous = NEUTRAL.copy()
    old = None
    queue = []
    states = [initial]
    flags = []
    actions = []
    restored = []
    requests = []
    plans = []
    robot = []
    first_view = None
    reserve = None
    common_to = None
    limit = r["steps"] if original else 240
    for step in range(limit):
        if step in events:
            ref += 1
            known = events[step]
            queue.clear()
        if queued is not None and step >= queued[0]:
            if queued[1] == ref:
                queue.extend(queued[2])
            queued = None
        packet, old = form(
            obs, old, previous, known if known is not None else np.zeros(7, "f")
        )
        if known is not None and len(queue) <= 1 and queued is None:
            j = len(requests)
            causal_prefix = experiment == "compose" and common_to is None
            if original or j == 0 or causal_prefix:
                assert j < len(calls) and step == calls[j, 0]
                np.testing.assert_array_equal(states[-1], past[step])
                if not np.array_equal(packet[0], motor[j]):
                    packet = (motor[j], packet[1], packet[2])
                    restored.append(step)
            if j == 0:
                first_view = frozen(packet[0])[:16]
                reserve = states[-1][t.joints[t.moving[item]]][:2].copy()
            chunk = arm.predict(packet)
            if causal_prefix and arm.status[-1][3]:
                common_to = step
            if original or (causal_prefix and common_to is None):
                np.testing.assert_array_equal(chunk, baseline[j])
            offset = len(queue)
            lag = delay.get(step, 1)
            requests.append([step, step + lag, ref, offset])
            plans.append(chunk)
            queued = (
                step + lag,
                ref,
                [(j, k, chunk[k]) for k in range(offset, offset + 4)],
            )
        if queue:
            j, k, u = queue.pop(0)
        else:
            j = k = -1
            u = NEUTRAL.copy()
            u[-1] = previous[-1]
        if original:
            assert tuple(trace[step, :2]) == (j, k)
            np.testing.assert_array_equal(u, act[step])
        obs, bits = t.step(u)
        previous = u.copy()
        states.append(t.snapshot())
        if original:
            np.testing.assert_array_equal(states[-1], past[step + 1])
        flags.append(bits)
        robot.append([j, k])
        actions.append(previous)
        if t.end[t.origin] > 0:
            break
    if original:
        assert len(requests) == len(calls) and len(actions) == r["steps"]
        assert t.end.tolist() == r["stable"]
    error = None
    if not original and first_view is not None and experiment != "compose":
        error = float(np.linalg.norm(arm.grab.points[item, :2] - reserve) * 1e3)
    result = {
        k: r[k]
        for k in (
            "init",
            "start",
            "case",
            "family",
            "pair",
            "split",
            "goal",
            "question",
            "signals",
        )
    }
    result.update(
        **t.outcome(),
        mode=mode,
        method="fixed",
        first_image=first_view,
        device=arm.card,
        restored=restored,
        pickup_error=error,
        success=bool(t.end[t.origin] > 0),
        source_control=frozen(act)[:16],
    )
    if experiment == "compose":
        m = len(act) if common_to is None else common_to
        np.testing.assert_array_equal(np.asarray(actions)[:m], act[:m])
        np.testing.assert_array_equal(np.asarray(states)[: m + 1], past[: m + 1])
        result.update(transport=common_to)
    return result, {
        "initial": oi,
        "states": states,
        "actions": actions,
        "checks": flags,
        "requests": requests,
        "curve": arm.status,
        "plans": plans,
        "used": robot,
    }


def run(a):
    book = records()
    head = Axis(a.readout)
    actors = policies(["aligned", *EXPECTED])
    for n, src in enumerate(sorted(a.source.glob("*/*.json"))):
        if n % a.workers != a.rank:
            continue
        meta = read(src)
        assert meta["split"] == "swap"
        t = Pro(book[meta["family"]])
        try:
            for mode, net in actors.items():
                p = a.folder / mode / meta["family"] / src.stem
                if p.with_suffix(".json").exists():
                    continue
                row, z = outcomes(t, net, head, src, mode)
                store(p, row, z)
                print(
                    n,
                    mode,
                    meta["family"],
                    meta["case"],
                    row["success"],
                    row["steps"],
                    flush=True,
                )
        finally:
            t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    run(p.parse_args())
