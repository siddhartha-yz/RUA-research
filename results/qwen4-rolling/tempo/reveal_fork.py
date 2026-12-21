"""Change only the early words produced by the LM, never the observed event.

Each live "carry" trajectory supplies the physical start, motor timing, two
pictures and initial pickup. Each task has four new LM readouts, all delivered
at the same tick (or withheld when missing). All four traces must match until
delivery, even if the live trace diverged from them earlier. No oracle repair.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from act import Infer
from demos import store
from motor_map import Latent
from pulse_live import digest
from pulse_swap import execute, load
from pulse_task import Display
from scene import frozen

MODES = ("same", "other", "shuffle", "counter")


def group(base, i, modes=MODES):
    path = base / f"{i:03d}.json.gz"
    data = json.loads(gzip.decompress(path.read_bytes()))
    items = {(x["pair"], x["mode"]): x for x in data}
    assert len(items) == len(data) == 8 * len(modes)
    if modes == MODES:
        assert len({x["common"] for x in data}) == 1
    else:
        for bit in (0, 2):
            assert len({x["common"] for x in data if x["pair"] & 2 == bit}) == 1
    with np.load(base / f"{i:03d}.npz") as blob:
        assert set(blob.files) == {
            f"{m}_{k}" for (k, m), x in items.items() if x["pred"] is not None
        }
        features = {key: blob[key] for key in blob.files}
    return items, features


def target(head, f, x):
    h = f.get(f"{x['mode']}_{x['pair']}")
    assert (h is None) == (x["pred"] is None) == (x["state"] is None)
    if h is None:
        return None
    assert frozen(h)[:16] == x["state"]
    v, score = head("dest", h)
    assert int(np.argmax(v[2:])) == x["pred"] and abs(score - x["margin"]) < 1e-5
    return v


def run(a, modes=MODES):
    assert (
        digest(a.weights) == "896f035a2affad73" and digest(a.head) == "9d550e9ea045f58b"
    )
    assert 40 < a.at < 240
    head = Latent(a.head, factor=True)
    net = Infer(a.weights)
    table = Display()
    try:
        for i in range(a.start, a.start + a.count):
            d, features = group(a.probe, i, modes)
            for k in range(8):
                if (8 * i + k) % a.workers != a.rank:
                    continue
                ref = d[k, "same"]
                alt = d[k ^ 2, "same"]
                assert not ref["pilot"] and ref["prefix_changes"] == 0
                src = a.live / ref["family"] / f"{i:03d}" / str(k)
                r, ev = load(src, head)
                assert (
                    r["views"] == ref["photos"] and r["fixed"] and r["kind"] == "carry"
                )
                assert {r["goal"], alt["goal"]} == {ref["goal"], alt["goal"]} and r[
                    "goal"
                ] != alt["goal"]
                assert r["weights"] == digest(a.weights) and r["readout"] == digest(
                    a.head
                )
                assert (
                    r["case"] == i and r["pair"] == k and r["layout"] == ref["layout"]
                )
                assert r["budget"] == ref["budget"] and r["max_final"] == ref["limit"]
                assert r["effort"] == ref["effort"] == "high" and r["mtp"]
                assert set(ev) <= {"pick", "dest"}
                used = {}
                if "pick" in ev:
                    # A stalled server can deliver the initial pickup after
                    # the second view. Keep its measured time in all arms.
                    assert 0 <= ev["pick"][0] < r["steps"]
                    used[ev["pick"][0]] = ev["pick"][2]
                actual = ev["dest"][0] if "dest" in ev else r["steps"]
                assert actual >= 40
                for mode in ("identical", *modes):
                    f = a.out / ref["family"] / f"{i:03d}" / str(k) / mode
                    if f.with_suffix(".json").exists():
                        continue
                    plan = used.copy()
                    same = end = r["steps"]
                    sent = state = None
                    if mode == "identical":
                        if "dest" in ev:
                            sent = ev["dest"][2]
                            plan[actual] = sent
                        cut = same
                        y = r
                    else:
                        x = d[k, mode]
                        assert all(
                            x[key] == ref[key]
                            for key in (
                                "goal",
                                "photos",
                                "prompt",
                                "common",
                                "begin",
                                "retained",
                                "layout",
                            )
                        )
                        sent = target(head, features, x)
                        state = x["state"]
                        if sent is not None:
                            # A complete goal supersedes a late pickup, just
                            # as it supersedes an already active pickup.
                            plan = {t: v for t, v in plan.items() if t < a.at}
                            plan[a.at] = sent
                        cut = a.at
                        same = min(actual, cut)
                        end = 240
                        y = alt
                    m, z = execute(
                        table, net, src, r, y, mode, plan, sent, cut, same, end
                    )
                    if mode == "identical":
                        with np.load(src.with_suffix(".npz")) as orig:
                            for key in ("actions", "states"):
                                np.testing.assert_array_equal(orig[key], z[key])
                    else:
                        assert m["steps"] > cut
                    m.update(message=state, at=a.at)
                    store(f, m, z)
                    print(
                        i, k, mode, m["success"], m["opposite"], m["steps"], flush=True
                    )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("live", "probe", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--at", type=int, default=80)
    p.add_argument("--head", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--amount", action="store_true")
    args = p.parse_args()
    if args.amount:
        from amount_tasks import TREATMENTS

        run(args, TREATMENTS)
    else:
        run(args)
