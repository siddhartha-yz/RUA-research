"""Hold one language run fixed and change how the early and late vectors are used.

All method choice and donor matching here are evaluator-only. At each query
the motor observes its own hand, its own image and the plan available then.
Preserve measured one-or-more-tick latencies at matching query times. A new
query defaults to one tick. Elapsed time from this file is never wall time.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from act import Infer
from bag_eval import outcome
from bag_model import Arm
from bag_swap import read
from bag_world import Basket
from demos import pixels, store
from release_read import Forecast
from scene import NEUTRAL, frozen

MODES = ("select", "wait", "always", "freeze", "swap")


def branch(t, actor, head, file, method):
    rec = read(file)
    alt = file.with_name(str(rec["pair"] ^ 1))
    donor = read(alt)
    assert rec["mode"] == donor["mode"] == "select" and rec["progress"] == "carry"
    assert rec["start"] == donor["start"] and rec["initial"] == donor["initial"]
    assert rec["reader"] == donor["reader"]
    assert rec["label"] != donor["label"] and rec["pair"] ^ 1 == donor["pair"]
    own, other = [list(map(int, r["label"])) for r in (rec, donor)]
    which = 1 - rec["pair"] // 2
    assert own[which] != other[which] and own[1 - which] == other[1 - which]
    with np.load(file.with_suffix(".npz")) as z:
        init, orig, poses, calls, pics, h, trace = (
            z[k]
            for k in (
                "init",
                "actions",
                "states",
                "calls",
                "motor_rgb",
                "activations",
                "trace",
            )
        )
    events = rec["signals"]
    assert len(events) == len(h) in (1, 2)
    front = events[0]
    assert front["stage"] == "front" and front["tick"] < rec["steps"]
    earlier, risk = head.early(h[0, 0])
    np.testing.assert_allclose(earlier, front["value"], atol=1e-4, rtol=1e-4)
    assert front["active"] == bool(risk <= head.cutoff)
    use = front["active"] if method not in ("wait", "always") else method == "always"
    late = len(events) == 2 and events[1]["active"]
    at = events[1]["tick"] if late else rec["limit"]
    assert front["tick"] <= at
    if method == "swap" and not (
        late and len(donor["signals"]) == 2 and donor["signals"][1]["active"]
    ):
        return None, None
    final = None
    if late:
        assert events[1]["stage"] == "both"
        final = head.late(*h[1])
        np.testing.assert_allclose(final, events[1]["value"], rtol=1e-4, atol=1e-4)
        if method == "swap":
            with np.load(alt.with_suffix(".npz")) as z:
                vectors = h[1].copy()
                vectors[which] = z["activations"][1, which]
            repl = head.late(*vectors)
            np.testing.assert_array_equal(
                repl.reshape(2, 6)[1 - which], final.reshape(2, 6)[1 - which]
            )
            np.testing.assert_allclose(
                repl.reshape(2, 6)[which],
                np.asarray(donor["signals"][1]["value"]).reshape(2, 6)[which],
                rtol=1e-4,
                atol=1e-4,
            )
            final = repl
        if method == "freeze" and use:
            final[:6] = earlier[:6]
    changes_release = use != front["active"]
    control = (
        method == "select"
        or (method in ("wait", "always") and not changes_release)
        or (method == "freeze" and not (late and use))
    )
    common = rec["steps"] if control else (front["tick"] if changes_release else at)
    delay = {int(i): int(j - i) for i, j in calls[:, :2]}
    assert len(delay) == len(calls) and all(v > 0 for v in delay.values())
    assert frozen(init) == rec["initial"]
    actor.model.reset_history()
    obs = t.reset(init)
    states = [t.snapshot()]
    np.testing.assert_array_equal(states[0], poses[0])
    arm = Arm()
    prev = NEUTRAL.copy()
    flags, commands, changed_pixels, marks, history = [], [], [], [], []
    queue = []
    pending = plan = None
    generation = -1
    changed = None
    for i in range(rec["steps"] if control else rec["limit"]):
        if i == front["tick"] and use:
            plan, generation = earlier, 0
        if i == at and late:
            plan, generation = final, 1
            queue.clear()
        current = arm.observe(obs, prev)
        if pending and pending[0] <= i:
            if pending[1] == generation:
                queue.extend(pending[2])
            pending = None
        if plan is not None and pending is None and len(queue) <= 1:
            k = len(marks)
            photo = pixels(obs)
            if i < common or (i == common and not changes_release):
                assert k < len(calls) and i == calls[k, 0]
                np.testing.assert_array_equal(states[i], poses[i])
                if not np.array_equal(photo, pics[k]):
                    photo = pics[k]
                    changed_pixels.append(i)
            p = actor.predict((photo, current, plan))
            assert p.shape == (8, 9)
            skip = len(queue)
            assert skip in (0, 1)
            stop = i + delay.get(i, 1)
            pending = (
                stop,
                generation,
                [(k, q, p[q, :7].copy()) for q in range(skip, skip + rec["chunk"])],
            )
            marks.append([i, stop, generation, skip, float(p[0, 7]), float(p[0, 8])])
        if queue:
            ref, offset, u = queue.pop(0)
        else:
            ref = offset = -1
            u = NEUTRAL.copy()
            u[6] = prev[6]
        if changed is None and (i >= len(orig) or not np.array_equal(u, orig[i])):
            changed = i
        if i < common:
            assert (ref, offset) == tuple(trace[i, :2])
            np.testing.assert_array_equal(u, orig[i])
        prev = u.copy()
        obs, bits = t.step(u)
        flags.append(bits)
        states.append(t.snapshot())
        history.append([ref, offset])
        commands.append(prev)
        if i < common:
            np.testing.assert_array_equal(states[-1], poses[i + 1])
        if not control and t.done(own):
            break
    if control:
        assert (
            changed is None
            and len(marks) == len(calls)
            and rec["success"] == t.done(own)
        )
    elif changed is not None:
        assert changed >= common
    assert len(commands) >= common
    report = outcome(t, own)
    report.update(
        method=method,
        begin=0,
        initial=rec["initial"],
        start=rec["start"],
        layout=rec["layout"],
        pair=rec["pair"],
        code=rec["label"],
        donor=donor["label"],
        alpha=[[row[0], row[4]] for row in marks],
        first_at=front["tick"],
        cut=at,
        late=late,
        use=use,
        control=control,
        pixel_restored=changed_pixels,
        common=common,
        changed=changed,
        orig=frozen(orig)[:16],
        changed_slot=which if method == "swap" else None,
    )
    return report, {
        "init": init,
        "states": states,
        "actions": commands,
        "checks": flags,
        "trace": history,
        "calls": np.asarray(marks, dtype="d").reshape(-1, 6),
    }


def run(a):
    assert a.source.name == "select"
    m = Infer(a.weights, progress="carry")
    h = Forecast(a.head)
    tag = hashlib.sha256(a.head.read_bytes()).hexdigest()[:16]
    weight = hashlib.sha256(a.weights.read_bytes()).hexdigest()[:16]
    assert weight == "732ac7da0d6fd9fb"
    t = Basket()
    try:
        files = sorted(a.source.glob("*/*.json"))
        assert files and len(files) % 4 == 0
        for i, f in enumerate(files):
            if i % a.workers != a.rank:
                continue
            r = read(f)
            assert r["reader"] == tag and r["weights"] == weight
            for kind in a.modes.split(","):
                assert kind in MODES
                stem = a.dest / kind / f.relative_to(a.source).with_suffix("")
                if stem.with_suffix(".json").is_file():
                    continue
                q, z = branch(t, m, h, f, kind)
                if q is None:
                    assert kind == "swap"
                    continue
                store(stem, q, z)
                print(
                    i,
                    kind,
                    r["layout"],
                    r["pair"],
                    q["steps"],
                    int(q["success"] and q["ordered"]),
                    q["changed"],
                    len(q["pixel_restored"]),
                    flush=True,
                )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--weights", type=Path, default=Path("bagfit3/read/18000.pt"))
    p.add_argument("--head", type=Path, default=Path("offer/read.npz"))
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
