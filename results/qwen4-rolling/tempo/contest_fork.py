"""Keep the recipient's two camera events and delivery timestamps.

Replace a first pickup, suppress it, or replace the final readout. After
the fork the physical hand remains in closed loop. The LM does not see
changes in that hand in this diagnostic. Only the timing from the original
session is used, and a donor is never selected by performance.
"""

import argparse
from pathlib import Path

import numpy as np
from act import Infer
from contest_live import Head, digest
from demos import store
from pulse_swap import execute, load
from pulse_task import Display

MODES = ("identical", "wait", "early_swap", "flip_text", "flip_color", "swap_roles")


def neighbor(k, mode):
    delta = {
        "identical": 0,
        "wait": 0,
        "early_swap": 1 if k >= 4 else 2,
        "flip_text": 2,
        "flip_color": 1,
        "swap_roles": 4,
    }
    return k ^ delta[mode]


def run_pair(t, net, head, base, recipient, other, mode):
    r, events = recipient
    s, alt = other
    assert all(
        r[k] == s[k]
        for k in (
            "init",
            "start",
            "layout",
            "seed",
            "case",
            "family",
            "kind",
            "split",
            "weights",
            "readout",
            "gate_tag",
            "windows",
            "tint",
        )
    )
    assert r["kind"] == "early" and s["pair"] == neighbor(r["pair"], mode)
    if mode == "early_swap":
        if not ("latent" in events and "latent" in alt):
            return None, None
        assert (r["goal"] < 3) != (s["goal"] < 3)
    if mode in ("flip_text", "flip_color", "swap_roles") and not (
        "dest" in events and "dest" in alt
    ):
        return None, None
    given = {}
    proposal = final = None
    at = r["steps"]
    if "latent" in events:
        at = events["latent"][0]
        if mode != "wait":
            donor = alt if mode == "early_swap" else events
            proposal, _ = head("latent", donor["latent"][1])
            np.testing.assert_array_equal(proposal, donor["latent"][2])
            given[at] = proposal
    last = r["steps"]
    if "dest" in events:
        last = events["dest"][0]
        final, _ = head(
            "dest",
            alt["dest"][1] if mode not in ("early_swap", "wait") else events["dest"][1],
        )
        owner = alt if mode not in ("early_swap", "wait") else events
        np.testing.assert_allclose(final, owner["dest"][2], rtol=0, atol=1e-6)
        # Two deliveries on the same tick supersede before a new motor request.
        assert not given or last >= at
        given[last] = final
    same = (
        r["steps"]
        if mode == "identical"
        else (at if mode in ("wait", "early_swap") else last)
    )
    limit = r["steps"] if mode == "identical" else 240
    if mode == "wait" and "latent" not in events:
        limit = r["steps"]
    # The success criterion stays with the recipient. For the swap of only
    # an early item, do not terminate early at a wrong location; let the
    # recipient's own later command try to rescue the attempt.
    target = r if mode == "early_swap" else s
    meta, z = execute(t, net, base, r, target, mode, given, final, same, same, limit)
    meta.update(
        origin=s["pair"],
        pickup=int(np.argmax(proposal[:2])) if proposal is not None else None,
        pickup_tick=at if proposal is not None else None,
        original_dest_tick=last if final is not None else None,
    )
    return meta, z


def run(a):
    head = Head(a.readout, a.gate)
    net = Infer(a.weights)
    weights, readout, tag = map(digest, [a.weights, a.readout, a.gate])
    table = Display()
    try:
        for i in range(a.start, a.start + a.count):
            path = a.source / ("fee" if i % 2 == 0 else "race") / f"{i:03d}"
            keys = [
                k for k in range(8) if ((i - a.start) * 8 + k) % a.workers == a.rank
            ]
            if not keys:
                continue
            batch = {k: load(path / str(k), head) for k in range(8)}
            for k in keys:
                rec = batch[k][0]
                assert (rec["weights"], rec["readout"], rec["gate_tag"]) == (
                    weights,
                    readout,
                    tag,
                )
                assert (rec["case"], rec["pair"]) == (i, k)
                for mode in a.methods:
                    name = a.out / mode / f"{i:03d}" / str(k)
                    if name.with_suffix(".json").exists():
                        continue
                    row, z = run_pair(
                        table,
                        net,
                        head,
                        path / str(k),
                        batch[k],
                        batch[neighbor(k, mode)],
                        mode,
                    )
                    if row is not None:
                        store(name, row, z)
                        print(
                            i,
                            k,
                            mode,
                            row["success"],
                            row["steps"],
                            row["changed"],
                            flush=True,
                        )
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--gate", type=Path, default=Path("hazardNet/0.15-82723.npz"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--methods", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
