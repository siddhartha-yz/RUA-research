"""Exchange only the transport network, using the original pickup and frozen LM."""

import argparse
from pathlib import Path

from compose_actor import Deliver, Grab
from demos import store
from pro_live import CARDS, ENC, Axis
from pro_world import Pro, records
from reach_replay import outcomes

EXTRA = {
    "aligned2": "88cde4cfcb0fdcb3",
    "factored2": "dbebf0c28cc973ae",
    "translated2": "46baa3834e5405e0",
}


def verify(mode, card):
    assert card["digest"] == (CARDS | EXTRA)[mode]
    assert card["variant"] == mode.removesuffix("2")
    assert card["encoder"] == ENC and card["seed"] == (4276 if mode in EXTRA else 3107)


def run(a):
    head = Axis(Path("depth/temporal.npz"))
    grab = Grab(Path("join_partial_1/5200.pt"))
    nets = {}
    for k in CARDS | EXTRA:
        seed = 4276 if k in EXTRA else 3107
        nets[k] = Deliver(
            Path("motionA") / (k.removesuffix("2") + "-" + str(seed)), grab
        )
        verify(k, nets[k].card)
    family = "task/8"
    t = Pro(records()[family])
    try:
        for n in range(a.rank, 50, a.workers):
            src = a.source / family / f"{n:03d}"
            for k, m in nets.items():
                target = a.out / k / family / f"{n:03d}"
                if target.with_suffix(".json").exists():
                    continue
                r, z = outcomes(t, m, head, src, k, experiment="compose")
                store(target, r, z)
                print(n, k, r["steps"], r["transport"], r["success"], flush=True)
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=Path("proQ/aligned"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
