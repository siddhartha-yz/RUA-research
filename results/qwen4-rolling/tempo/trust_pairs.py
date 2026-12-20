"""Teach the value of a single extra query using a pair of closed-loop outcomes.

Sample candidate points in advance. Every fork sees the same perturbation,
uses the same frozen motor and the same regular query clock. It changes
only whether the pending plan is interrupted at a particular observation.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from act import Infer
from bag_model import INDEX, intent
from demos import store
from scene import frozen
from slip_world import Slip, initial
from trust_policy import play

TRAIN_ITEMS = (0, 2, 4, 6)
LEARN = range(21500, 21628)
TUNE = range(21628, 21644)


def cases(layout, target):
    # The camera clock is independent of the time of the perturbation.
    # Sample near the approach, vary phase, and include irrelevant moves.
    r = random.Random(6231 + layout * 97 + target)
    for k in range(7):
        moved = target
        if k == 4:
            moved = r.choice([j for j in INDEX if j != target])
        lag = r.choice(range(5, 10))
        when = lag + r.randint(16, 33)
        direction = r.choice([1, 3, 5, 7]) if k < 5 else -1
        mm = r.choice([25, 36])
        grid = [i for i in range(lag + 1, 76) if (i - lag) % 7]
        k1 = next(i for i in grid if i >= when + 1)
        k2 = r.choice([i for i in grid if k1 < i <= k1 + 7])
        if k == 5:
            k1 = r.choice([i for i in grid if i <= when])
            k2 = r.choice([i for i in grid if when < i < 65])
        elif k == 6:
            k1 = r.choice(grid[:15])
            k2 = r.choice([i for i in grid if i >= 50])
        yield k, (moved, when, direction, mm), lag, (k1, k2)


def paired(t, model, layout, target, setting, lag, points):
    h = intent([target])
    state = initial(t, layout)
    t.choose(*setting)
    rec, z, obs = play(t, model, state, [target], h, lag=lag, record=points)
    event = t.entry
    assert event and set(obs) == set(points)
    X, V = zip(*(obs[k] for k in points), strict=True)
    info = {
        "layout": layout,
        "target": target,
        "event": event,
        "lag": lag,
        "points": points,
        "source": frozen(state)[:16],
        "start": rec["start"][:16],
        "held_out": layout in TUNE,
    }
    summary = []

    def log(r, z, at):
        result = {
            k: r[k]
            for k in ("success", "extra_lift", "steps", "queries", "lift", "wrong")
        }
        result.update(at=at, control=frozen(np.asarray(z["actions"]))[:16])
        summary.append(result)

    log(rec, z, None)
    actions = [z["actions"]]
    for i in points:
        t.choose(*setting)
        q, w, _ = play(t, model, state, [target], h, lag=lag, forced=[i])
        assert q["extras"] == [i] and q["start"] == rec["start"]
        for key in ("checks", "actions", "states"):
            through = i + 1 + int(key == "states")
            np.testing.assert_array_equal(w[key][:through], z[key][:through])
        assert t.entry == event or i < event["tick"]
        log(q, w, i)
        actions.append(w["actions"])
    # Independent replay can verify the terminal utility from just the
    # initial state and exact action arrays. No need to save camera movies.
    info["branches"] = summary
    return info, dict(
        init=state,
        images=np.stack(X),
        vectors=np.stack(V),
        **{f"actions{i}": g for i, g in enumerate(actions)},
    )


def verify(t, path):
    r = json.loads(path.with_suffix(".json").read_bytes())
    j, target = r["layout"], r["target"]
    code, setting, lag, pts = list(cases(j, target))[r["case"]]
    assert (code, lag, pts) == (r["case"], r["lag"], tuple(r["points"]))
    m, when, d, mm = setting
    assert r["held_out"] == (j in TUNE)
    assert [q["at"] for q in r["branches"]] == [None, *pts]
    with np.load(path.with_suffix(".npz")) as z:
        init = z["init"]
        assert frozen(init)[:16] == r["source"]
        assert (
            z["images"].shape == (2, 3, 2, 32, 32, 3) and z["images"].dtype == np.uint8
        )
        assert z["vectors"].shape == (2, 149) and np.isfinite(z["vectors"]).all()
        u = z["actions0"]
        for i, rec in enumerate(r["branches"]):
            a = z[f"actions{i}"]
            assert frozen(a)[:16] == rec["control"] and len(a) == rec["steps"] <= 200
            if i:
                cut = pts[i - 1] + 1
                np.testing.assert_array_equal(a[:cut], u[:cut])
            t.choose(m, when, d, mm)
            t.reset(init)
            assert frozen(t.snapshot())[:16] == r["start"]
            for cmd in a:
                assert not t.done([target])
                t.step(cmd)
            assert (
                t.done([target]) == rec["success"] and t.lifted.tolist() == rec["lift"]
            )
            if not i:
                assert t.entry == r["event"]
    return {
        "verified": True,
        "tag": r["tag"],
        "actions": [p["control"] for p in r["branches"]],
    }


def run(a):
    t = Slip(not a.audit)
    try:
        if not a.audit:
            net = Infer(a.weights)
        tag = hashlib.sha256(a.weights.read_bytes()).hexdigest()[:16]
        i = -1
        for j in range(a.start, a.start + a.count):
            assert j in LEARN or j in TUNE
            for target in TRAIN_ITEMS:
                for k, setting, lag, pts in cases(j, target):
                    i += 1
                    if i % a.workers != a.rank:
                        continue
                    path = a.dest / str(j) / f"{target}-{k}"
                    p = a.audit / path if a.audit else path
                    if p.with_suffix(".json").is_file():
                        continue
                    if a.audit:
                        row = verify(t, path)
                        assert row["tag"] == tag
                        store(p, row, None)
                        print(i, path, True, flush=True)
                    else:
                        row, z = paired(t, net, j, target, setting, lag, pts)
                        row.update(case=k, tag=tag)
                        store(p, row, z)
                        print(
                            i,
                            path,
                            [(int(r["success"]), r["steps"]) for r in row["branches"]],
                            flush=True,
                        )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--weights", type=Path, default=Path("mixAR/read/3600.pt"))
    p.add_argument("--audit", type=Path)
    p.add_argument("--start", type=int, default=21500)
    p.add_argument("--count", type=int, default=144)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
