"""Keep this run's pictures and all its language decisions, borrow only an arrival time.

At the factual cutoff, planned but unused actions are discarded. The counterfactual
is causal for the simulator given a recorded message schedule. No online speed claim.
"""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
from act import Infer
from demos import store
from motor_map import Latent
from pulse_swap import execute, load
from pulse_task import Display

from extract import read


def interventions(ev, r, partner):
    yield "identical", None
    if "dest" in ev:
        if "dest" in partner:
            yield "borrow", partner["dest"][0]
        yield "immediate", 40


def run(a):
    head = Latent(a.readout, factor=True)
    net = Infer(a.weights)
    digests = [
        hashlib.sha256(x.read_bytes()).hexdigest()[:16] for x in (a.weights, a.readout)
    ]
    assert digests == ["896f035a2affad73", "9d550e9ea045f58b"]
    paths = {"stream": a.ordinary, "mtp": a.fast}
    table = Display()
    try:
        for i, k in itertools.product(range(24), (0, 1, 2, 3, 5, 6, 7, 8)):
            if (i * 8 + k - k // 5) % a.workers != a.rank:
                continue
            src = {s: base / "till" / f"{i:03d}" / str(k) for s, base in paths.items()}
            info = {s: load(f, head) for s, f in src.items()}
            for s, other in (("stream", "mtp"), ("mtp", "stream")):
                r, ev = info[s]
                donor, partner = info[other]
                assert all(
                    r[u] == donor[u]
                    for u in (
                        "goal",
                        "layout",
                        "seed",
                        "windows",
                        "colors",
                        "tint",
                        "start",
                        "init",
                        "case",
                        "pair",
                        "kind",
                        "split",
                        "readout",
                        "weights",
                    )
                )
                assert [r["weights"], r["readout"]] == digests
                assert r["case"] == i and r["pair"] == k and r["layout"] == 30800 + i
                assert r["views"][0] == donor["views"][0]
                assert "pick" not in ev or ev["pick"][0] < 40
                for method, at in interventions(ev, r, partner):
                    f = a.out / s / "till" / f"{i:03d}" / str(k) / method
                    if f.with_suffix(".json").is_file():
                        assert read(f.with_suffix(".json"))["method"] == method
                        continue
                    used = {}
                    if "pick" in ev:
                        used[ev["pick"][0]] = ev["pick"][2]
                    factual = ev["dest"][0] if "dest" in ev else None
                    sent = None
                    if factual is not None:
                        assert factual >= 40
                        sent = ev["dest"][2]
                        used[factual if at is None else at] = sent
                    n = r["steps"]
                    if method == "identical":
                        same = end = n
                    else:
                        assert 40 <= at < 240
                        same = min(at, factual)
                        end = 240
                    m, z = execute(
                        table, net, src[s], r, r, method, used, sent, same, same, end
                    )
                    if method == "identical":
                        with np.load(src[s].with_suffix(".npz")) as v:
                            np.testing.assert_array_equal(z["states"], v["states"])
                            np.testing.assert_array_equal(z["actions"], v["actions"])
                    m.update(replay=s, delivery=factual, alternative=at)
                    store(f, m, z)
                    print(i, k, s, method, m["success"], m["steps"], flush=True)
    finally:
        table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--ordinary", type=Path, default=Path("pulseA/stream"))
    p.add_argument("--fast", type=Path, default=Path("pulseX/stream"))
    p.add_argument("--weights", type=Path, default=Path("join_partial_1/5200.pt"))
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
