"""Can a policy prepare before it knows which of two items it will have to move?

The arm sees images, current wrist state and the same information for either
future. No goal is available to an unresolved action. Measure both branches.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from pose import varying
from scene import NEUTRAL, Table, frozen
from student import GAIN, known, prep

OPTIONS = ("idle", "bowl", "bottle", "soft", "mean", "common", "guarded")
INVEST = 6
INSERT = (24, 48, 76)


def combine(a, b, kind):
    """First-order minimax compromise. Only ever move with the fingers open.

    Write a,b for two directions in standard motor units. Minimize
    .5*||v||^2 + max(-a.v,-b.v). By convex duality this is the point on
    [a,b] closest to zero. A hazard is represented by a positive finger
    command, which the caller refuses, starting at that slot.
    """
    assert a.shape == b.shape == (8, 7)
    p = np.stack((a[:, :6], b[:, :6])).astype("d") / GAIN
    u, w = p[:, :4].reshape(2, -1)
    d = w - u
    alpha = 0.5 if d @ d <= 1e-12 else float(np.clip(-(u @ d) / (d @ d), 0.0, 1.0))
    z = (1 - alpha) * u + alpha * w
    e = z @ z
    assert min(z @ u, z @ w) >= e - 1e-6
    share = 2 * e / max(u @ u + w @ w, 1e-9)
    assert -1e-8 <= share <= 1.0000001
    if kind == "mean":
        alpha = 0.5
    if kind == "bowl":
        alpha = 0.0
    if kind == "bottle":
        alpha = 1.0
    result = np.empty_like(a)
    result[:, :6] = (1 - alpha) * a[:, :6] + alpha * b[:, :6]
    result[:, 6] = (
        a[:, 6]
        if kind == "bowl"
        else b[:, 6]
        if kind == "bottle"
        else np.maximum(a[:, 6], b[:, 6])
    )
    if kind == "guarded" and share < 0.25:
        # The action is withheld, no pressure change or forced grasp.
        return None, alpha, float(share)
    return result, alpha, float(share)


def uncertain(model, packet, kind):
    image, state, _ = packet
    if kind == "soft":
        return model.predict((image, state, (prep(0) + prep(1)) * 0.5)), None, None
    return combine(*(model.predict((image, state, prep(j))) for j in (0, 1)), kind)


def trial(t, net, init, goal, kind, arrive, limit=240, common=None):
    obs = t.reset(init)
    previous = NEUTRAL.copy()
    queue = []
    pending = None
    past = None
    actions = []
    flags = []
    states = [t.snapshot()]
    stage = 0
    fixed = None
    stopped = None
    req = []
    estimates = []
    if common is not None:
        base, actions0 = common
        assert (
            base["kind"] == kind
            and base["arrive"] == arrive
            and base["init"] == frozen(init)
        )
        stopped = base["stopped"]
        req = [r for r in base["calls"] if r[0] < arrive]
    for i in range(limit):
        if i == INVEST and kind != "idle" and common is None:
            stage = 1
        if i == arrive:
            stage = 2
            fixed = known(goal)
            pending = None
            queue = []
        if pending is not None:
            queue += pending
            pending = None
        packet, past = form(
            obs, past, previous, fixed if stage == 2 else np.zeros(7, "f")
        )
        if stage and len(queue) <= 1:
            if stage == 2:
                out = net.predict(packet)
                weight = share = None
            else:
                out, weight, share = uncertain(net, packet, kind)
            req.append([i, stage, len(queue), weight, share])
            if out is None:
                stopped = (i, "divergence")
                stage = 0
                queue = []
            else:
                offset = len(queue)
                pending = list(out[offset : offset + 4])
        if stage == 1 and queue and queue[0][6] > 0:
            stopped = (i, "closing")
            stage = 0
            pending = None
            queue = []
        if common is not None and i < arrive:
            act = actions0[i].copy()
        elif queue:
            act = queue.pop(0)
        else:
            act = NEUTRAL.copy()
            act[-1] = previous[-1]
        assert i >= arrive or act[6] < 0
        obs, f = t.step(act)
        actions.append(act)
        flags.append(f)
        states.append(t.snapshot())
        estimates.append(past)
        previous = act
        if i >= arrive and t.end[goal] > 0:
            break
    assert len(actions) > arrive and np.array_equal(actions[arrive][:6], NEUTRAL[:6])
    z = {
        "states": states,
        "actions": actions,
        "initial": init,
        "checks": flags,
        "hand": estimates,
    }
    r = dict(
        **t.outcome(),
        goal=goal,
        arrive=arrive,
        kind=kind,
        limit=limit,
        stopped=stopped,
        calls=req,
        success=bool(t.end[goal] > 0),
        start=frozen(states[0]),
        init=frozen(init),
        prefix=frozen(states[: arrive + 1])[:16],
    )
    return r, z


def run(a):
    net = Infer(a.weights)
    t = Table()
    try:
        for i in range(a.count):
            layout = a.start + i
            init = varying(t.train_start(layout, 0.015), layout, 0.020, 64298)
            for j, arrive in enumerate(a.arrive):
                for h, kind in enumerate(a.kinds):
                    if (
                        (i * len(a.arrive) + j) * len(a.kinds) + h
                    ) % a.workers != a.rank:
                        continue
                    anchor = a.out / kind / str(arrive) / f"{layout:05d}" / "0"
                    for y in range(5):
                        path = a.out / kind / str(arrive) / f"{layout:05d}" / str(y)
                        if path.with_suffix(".json").exists():
                            continue
                        prefix = None
                        if y > 0:
                            base = json.loads(anchor.with_suffix(".json").read_text())
                            with np.load(anchor.with_suffix(".npz")) as data:
                                prefix = (base, data["actions"][:arrive])
                        r, z = trial(t, net, init, y, kind, arrive, common=prefix)
                        r["fixed_prefix"] = prefix is not None
                        if prefix is not None:
                            assert r["prefix"] == prefix[0]["prefix"]
                        r.update(layout=layout, case=i)
                        store(path, r, z)
                        print(
                            layout,
                            arrive,
                            kind,
                            y,
                            r["success"],
                            r["steps"],
                            r["stopped"],
                            flush=True,
                        )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--start", type=int, default=38200)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--arrive", type=int, nargs="+", default=INSERT)
    p.add_argument("--kinds", choices=OPTIONS, nargs="+", default=OPTIONS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
