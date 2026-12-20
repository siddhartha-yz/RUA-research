"""Exploratory follow-up. Keep the first 240 commands, allow the hand eight more seconds.

We require both final language signals to have been available within the live
budget. No new message is sent. Every terminal success is absorbing as before.
"""

import argparse
from pathlib import Path

import numpy as np
from act import Infer
from amend_swap import play
from demos import store
from intervene import read
from motor_map import Latent
from scene import Table, frozen


def run(a):
    t = Table()
    model = Infer(a.weights)
    signals = Latent(a.readout, factor=True)
    j = -1
    try:
        for name, other in (
            ("change_short", "change_brief"),
            ("change_brief", "change_short"),
        ):
            paths = sorted((a.source / name / "exchange").glob("*/*/*/*.json"))
            assert 0 < len(paths) <= 144
            for f in paths:
                rel = f.relative_to(a.source / name / "exchange").with_suffix("")
                for m in ("identical", "exchange"):
                    before = a.source / name / m / rel
                    row = read(before)
                    if row["success"]:
                        continue
                    j += 1
                    out = a.dest / name / m / rel
                    if j % a.workers != a.rank or out.with_suffix(".json").exists():
                        continue
                    assert row["steps"] == 240 and row["cut"] < 240
                    r, z = play(
                        t,
                        model,
                        signals,
                        Path(name) / rel,
                        m,
                        clock_source=Path(other) / rel,
                        extend=160,
                    )
                    assert r["cut"] == row["cut"] and 240 < r["steps"] <= 400
                    with np.load(before.with_suffix(".npz")) as base:
                        assert frozen(z["initial"]) == frozen(base["initial"])
                        for k, n in (
                            ("actions", 240),
                            ("states", 241),
                            ("checks", 240),
                        ):
                            np.testing.assert_array_equal(z[k][:n], base[k])
                        r["original_commands"] = frozen(base["actions"])[:16]
                    store(out, r, z)
                    print(j, name, m, r["steps"], r["success"], flush=True)
        print("Timeouts across both clocks", j + 1, flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--source", type=Path, default=Path("briefClocks"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--readout", type=Path, default=Path("depth/smooth.npz"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
