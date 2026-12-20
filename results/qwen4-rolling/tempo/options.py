"""Before the order resolves, which motion leaves both objects reachable?

This is a motor-only branching experiment with a known (simulated) revelation
time. The actor is not told the true item or final goal until it is revealed.
"""

import argparse
from pathlib import Path

import numpy as np
from act import Infer, form
from demos import store
from pose import varying
from scene import NEUTRAL, Table, frozen
from student import known, prep

OPTIONS = ("wait", "bowl", "wine", "mix", "mean")


def prefix(model, x, mode):
    if mode in ("bowl", "wine", "mix"):
        v = 0.5 * (prep(0) + prep(1)) if mode == "mix" else prep(int(mode == "wine"))
        return model.predict((*x[:2], v))
    if mode == "wait":
        return np.tile(NEUTRAL, (8, 1))
    assert mode == "mean"
    a, b = (model.predict((*x[:2], prep(j))) for j in (0, 1))
    result = 0.5 * (a + b)
    result[:, 6] = np.minimum(a[:, 6], b[:, 6])
    return result


def branch(
    t,
    model,
    case,
    y,
    reveal,
    mode,
    cap=240,
    chunk=4,
    pre=None,
    repeat=None,
    site_delay=0,
):
    assert 0 <= site_delay < cap - reveal
    if repeat is not None:
        assert len(repeat) == reveal
    obs = t.reset(case)
    prev = NEUTRAL.copy()
    hand = None
    queue = []
    logs = {"states": [t.snapshot()], "checks": [], "actions": [], "initial": case}
    for i in range(cap):
        if i < reveal:
            v = np.zeros(7, "f")
        elif i < reveal + site_delay:
            v = prep(int(y >= 3))
        else:
            v = known(y)
        x, hand = form(obs, hand, prev, v)
        if not queue or i in (reveal, reveal + site_delay):
            if i >= reveal:
                plan = model.predict(x)
            elif repeat is not None:
                plan = repeat[i : i + chunk]
            elif pre is not None:
                plan = pre.predict(x)
            else:
                plan = prefix(model, x, mode)
            queue = list(plan[:chunk])
        prev = queue.pop(0)
        obs, bits = t.step(prev)
        logs["states"].append(t.snapshot())
        logs["actions"].append(prev)
        logs["checks"].append(bits)
        assert i >= reveal or not np.any(t.end >= 0)
        if i >= reveal and t.end[y] > 0:
            break
    return logs


def main(a):
    net = Infer(a.weights)
    t = Table()
    prologue = Infer(a.pre) if a.pre else None
    try:
        for k in range(a.start, a.start + a.count):
            case = varying(t.train_start(k, a.spread), k, a.sigma, a.salt)
            for j, mode in enumerate(a.modes.split(",")):
                if (k * len(a.modes.split(",")) + j) % a.workers != a.rank:
                    continue
                for tick in map(int, a.arrive.split(",")):
                    common = None
                    repeat = None
                    if a.follow:
                        original = a.follow / mode / f"t{tick}" / str(k) / "0.npz"
                        with np.load(original) as z:
                            np.testing.assert_array_equal(case, z["initial"])
                            repeat = z["actions"][:tick]
                            common = frozen(z["states"][: tick + 1])
                            assert len(repeat) == tick
                    for y in range(5):
                        path = a.out / mode / f"t{tick}" / str(k) / str(y)
                        if path.with_suffix(".json").exists():
                            import json

                            old = json.loads(path.with_suffix(".json").read_bytes())
                            assert old.get("site_delay", 0) == a.site_delay
                            with np.load(path.with_suffix(".npz")) as f:
                                np.testing.assert_array_equal(case, f["initial"])
                                u = f["actions"][:tick]
                                sig = frozen(f["states"][: tick + 1])
                                if common is None:
                                    common, repeat = sig, u
                                assert sig == common
                                np.testing.assert_array_equal(u, repeat)
                            continue
                        data = branch(
                            t,
                            net,
                            case,
                            y,
                            tick,
                            mode,
                            pre=prologue,
                            repeat=repeat,
                            site_delay=a.site_delay,
                        )
                        sig = frozen(np.asarray(data["states"][: tick + 1]))
                        if common is None:
                            common = sig
                            repeat = np.asarray(data["actions"][:tick])
                        assert sig == common
                        np.testing.assert_array_equal(data["actions"][:tick], repeat)
                        row = dict(
                            **t.outcome(),
                            at=tick,
                            case=k,
                            y=y,
                            mode=mode,
                            prefix_hash=sig[:16],
                            success=bool(t.end[y] > 0),
                        )
                        if a.site_delay:
                            row["site_delay"] = a.site_delay
                        store(path, row, data)
                        print(
                            mode,
                            k,
                            tick,
                            y,
                            int(row["success"]),
                            row["steps"],
                            flush=True,
                        )
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--start", type=int, default=11400)
    p.add_argument("--sigma", type=float, default=0.020)
    p.add_argument("--salt", type=int, default=982005)
    p.add_argument("--arrive", default="16,32,48")
    p.add_argument("--site-delay", type=int, default=0)
    p.add_argument("--labels", default="01234")
    p.add_argument("--modes", default=",".join(OPTIONS))
    p.add_argument("--pre", type=Path)
    p.add_argument("--follow", type=Path)
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    a = p.parse_args()
    assert a.labels == "01234"
    assert not a.pre or a.modes == "learned"
    assert not a.follow or (not a.pre and a.follow.resolve() != a.out.resolve())
    main(a)
