"""Re-run frozen action policies with a running lower bound on attention to item two.

No task boundary is supplied. The request times are held fixed for this diagnostic.
Only policy inputs are regenerated. Until a changed plan can affect the world, replay
the same pixels on both branches. The evaluator is isolated from action selection.
"""

import argparse
from pathlib import Path

import numpy as np
from act import Infer
from bag_eval import outcome
from bag_model import Arm, intent
from bag_swap import language, read
from bag_world import Basket
from demos import pixels, store
from scene import NEUTRAL, frozen


def stream(r, f):
    if r["mode"] == "target":
        return [(0, intent(r["targets"]))]
    _, ev, _ = language(f)
    return [(e["tick"], np.asarray(e["value"], "f")) for e, _ in ev]


def rolling(raw, kind):
    # Independent scalar reconstruction of the recurrent gate.
    previous = cap = 0.0
    out = []
    assert kind in ("watch", "carry", "leak")
    for p in raw:
        joint = min(p, previous)
        if kind != "watch":
            cap = max(
                cap * (0.965 if kind == "leak" else 1.0),
                joint if joint >= 0.95 else 0.0,
            )
        out.append(max(p, cap))
        previous = p
    return np.array(out)


def simulate(t, net, base, signals, kind, src, shadow):
    net.model.reset_history()
    own = base["targets"]
    init, old, vis, calls = src
    gap = {int(i): int(j - i) for i, j in calls[:, :2]}
    assert len(gap) == len(calls) and all(v > 0 for v in gap.values())
    obs = t.reset(init)
    h = Arm()
    prev = NEUTRAL.copy()
    states = [t.snapshot()]
    assert frozen(states[0]) == base["start"]
    checks, actions, marks = [], [], []
    waiting = slots = None
    active = -1
    queue = []
    altered = None
    changed = None
    mismatch = []
    photo = []
    saved = 0
    control = kind == "watch"
    for i in range(base["limit"]):
        for j, (b, value) in enumerate(signals):
            if i == b:
                active, slots = j, value
                queue.clear()
        arm = h.observe(obs, prev)
        if waiting and waiting[0] <= i:
            if waiting[1] == active:
                queue.extend(waiting[2])
            waiting = None
        if slots is not None and waiting is None and len(queue) <= 1:
            im = pixels(obs)
            if control:
                if (
                    vis is not None
                    and saved < len(vis)
                    and i == calls[saved, 0]
                    and not np.array_equal(im, vis[saved])
                ):
                    mismatch.append(i)
                    im = vis[saved]
                photo.append(im)
            elif changed is None and saved < len(shadow["photos"]):
                assert shadow["marks"][saved][0] == i
                if not np.array_equal(im, shadow["photos"][saved]):
                    mismatch.append(i)
                    im = shadow["photos"][saved]
            y = net.predict((im, arm, slots))
            assert y.shape == (8, 9) and (y[:, 7:] == y[:1, 7:]).all()
            weight, raw = map(float, y[0, -2:])
            marks.append([i, weight, raw])
            if weight != raw and altered is None:
                altered = i
            if not control and changed is None and saved < len(shadow["marks"]):
                assert raw == shadow["marks"][saved][2]
            k = len(queue)
            waiting = (i + gap.get(i, 1), active, list(y[k : k + base["chunk"], :7]))
            saved += 1
        if queue:
            a = queue.pop(0)
        else:
            a = NEUTRAL.copy()
            a[6] = prev[6]
        reference = old if control else shadow["actions"]
        if changed is None and (
            i >= len(reference) or not np.array_equal(a, reference[i])
        ):
            changed = i
        if not control and altered is None:
            assert changed is None
        prev = a.copy()
        obs, bits = t.step(a)
        checks.append(bits)
        actions.append(prev)
        states.append(t.snapshot())
        if not control and changed is None:
            np.testing.assert_array_equal(states[-1], shadow["states"][i + 1])
        if t.done(own):
            break
    assert len(marks)
    raw = np.asarray(marks)
    np.testing.assert_allclose(raw[:, 1], rolling(raw[:, 2], kind), atol=3e-6)
    if not control and changed is not None:
        assert altered is not None and changed > altered
    r = outcome(t, own)
    r.update(
        initial=base["initial"],
        start=base["start"],
        layout=base["layout"],
        case=base["case"],
        mode=base["mode"],
        pair=base["pair"],
        label=base["label"],
        begin=0,
        progress=kind,
        altered=altered,
        changed=changed,
        mismatch=mismatch,
        prefix=frozen(
            np.asarray(states[: len(states) if changed is None else changed + 1])
        )[:16],
        alpha=[[i, round(y, 6), round(p, 6)] for i, y, p in marks],
    )
    z = {
        "init": init,
        "actions": actions,
        "states": states,
        "checks": checks,
        "marks": marks,
    }
    if control:
        shadow.update(actions=actions, states=states, photos=photo, marks=marks)
    return r, z


def run(a):
    nets = [
        (key, Infer(a.weights, progress=key))
        for key in ["watch"] + a.variants.split(",")
    ]
    scene = Basket()
    try:
        files = sorted(a.source.glob("*/*.json"))
        assert files
        for j, f in enumerate(files):
            if not a.lo <= int(f.parent.name) < a.hi or j % a.workers != a.rank:
                continue
            sub = Path(f.parent.name) / f.stem
            if all((a.dest / m / sub).with_suffix(".json").exists() for m, _ in nets):
                continue
            base = read(f)
            assert base["mode"] in ("target", "run")
            signals = stream(base, f)
            with np.load(f.with_suffix(".npz")) as z:
                src = z["init"], z["actions"], z.get("motor_rgb"), z["calls"]
            shadow = {}
            for key, net in nets:
                out = a.dest / key / sub
                r, d = simulate(scene, net, base, signals, key, src, shadow)
                if out.with_suffix(".json").exists():
                    assert read(out) == r
                else:
                    store(out, r, d)
                print(
                    j,
                    key,
                    r["label"],
                    r["success"],
                    r["steps"],
                    r["altered"],
                    r["changed"],
                    flush=True,
                )
    finally:
        scene.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--variants", default="carry,leak")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--lo", type=int, default=24000)
    p.add_argument("--hi", type=int, default=24048)
    run(p.parse_args())
