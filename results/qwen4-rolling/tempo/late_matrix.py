"""A fixed 32-tick reach, then five possible deliveries. No information about
a destination may affect a delayed branch before the second update."""

import argparse
import json
from pathlib import Path

import numpy as np
from act import Infer
from demos import store
from options import branch
from pose import varying
from rebranch import proposal
from scene import Table, frozen


def weights(seed, first):
    assert seed in (1, 2, 3)
    return [
        ((f"rep_new_{seed}" if seed > 1 else "recover_all"), 0),
        (f"{first}_new_{seed}", 0),
        (f"rep_partial_{seed}", 32),
        (f"{first}_partial_{seed}", 32),
    ]


def group(a, t, case, mode, seq, poses, net, init, delay, model):
    start = len(seq)
    stem = a.out / model / mode / f"t{start}" / str(case)
    digest = frozen(poses)[:16]
    visible = {}
    for y in range(5):
        dest = stem / str(y)
        if dest.with_suffix(".json").exists():
            meta = json.loads(dest.with_suffix(".json").read_bytes())
            assert meta["prefix_hash"] == digest and meta["site_delay"] == delay
            with np.load(dest.with_suffix(".npz")) as z:
                state, u = z["states"], z["actions"]
        else:
            z = branch(t, net, init, y, start, mode, repeat=seq, site_delay=delay)
            state, u = np.asarray(z["states"]), np.asarray(z["actions"])
            meta = dict(
                **t.outcome(),
                case=case,
                y=y,
                at=start,
                mode=mode,
                site_delay=delay,
                prefix_hash=digest,
                success=bool(t.end[y] > 0),
            )
            store(dest, meta, z)
        np.testing.assert_array_equal(poses, state[: start + 1])
        np.testing.assert_array_equal(seq, u[:start])
        k = start + delay
        assert len(u) > k
        key = int(y >= 3)
        pair = (frozen(state[: k + 1]), frozen(u[:k]))
        assert visible.setdefault(key, pair) == pair
        print(case, mode, model, y, int(meta["success"]), meta["steps"], flush=True)


def run(a):
    prior = Infer(Path("combined/20000.pt"))
    models = [(k, d, Infer(Path(k) / "5200.pt")) for k, d in weights(a.seed, a.name)]
    t = Table()
    try:
        for j in range(a.start, a.start + a.count):
            for i, mode in enumerate(("wine", "bowl")):
                if (j * 2 + i) % a.workers != a.rank:
                    continue
                init = varying(t.train_start(j, 0.015), j, 0.020, 195551)
                plan, poses = proposal(t, prior, init, mode, 32)
                for tag, delay, net in models:
                    group(a, t, j, mode, plan, poses, net, init, delay, tag)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=(1, 2, 3))
    p.add_argument("--name", default="join")
    p.add_argument("--start", type=int, default=18200)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
