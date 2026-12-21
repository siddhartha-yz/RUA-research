"""Prospective second block of official starts. The controller gets exactly the original LM API."""

import argparse
import os
import sys
from pathlib import Path

from pro_live import CARDS, cases, run
from wire import Remote


def tasks(group):
    assert group == "swap"
    return [(key, 10, 20) for key, _, _ in cases(group)]


def check(mode, card):
    assert mode in ("tracked", "original")
    assert card["method"] == "site" and card["variant"] == mode
    assert (
        card["camera"] == "bae1f65942d55680" and card["encoder"] == "6b92ffdf6ddfadcc"
    )
    assert (
        card["frame"] == "aligned"
        and card["digest"] == CARDS["aligned"]
        and card["threshold"] == 0.0
    )
    assert card["seed_pick"] == 1935 and card["seed"] == 3107
    assert card["encoder_params"] == 128650 + 462393 and card["params"] == 461048


def mount(choices):
    server = Remote(
        "site_live.py",
        ["--modes", ",".join(choices)],
        sys.executable,
        os.environ["PYTHONPATH"],
    )
    for key, d in server.meta["catalog"].items():
        check(key, d)
    return server


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--modes", default="tracked")
    p.add_argument("--who", choices=["qwen", "ora", "pi"], default="qwen")
    p.add_argument("--readout", type=Path)
    p.add_argument("--sock", type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--locked", action="store_true")
    a = p.parse_args()
    if a.sock is not None:
        from compose_actor import serve
        from site_actor import policies

        catalog = policies(a.modes.split(","))
        for key, policy in catalog.items():
            check(key, policy.card)
        serve(a, catalog)
    else:
        assert a.out is not None and a.locked
        assert (
            a.modes == {"qwen": "tracked,original", "pi": "pi", "ora": "tracked"}[a.who]
        )
        a.groups = "swap"
        run(a, extra=mount, source=tasks)
