"""A drop-in motor interface for the same LIBERO-PRO trials and LM readouts."""

import argparse
import os
import sys
from pathlib import Path

from compose_actor import serve
from pro_live import CARDS, run
from reach_actor import policies
from wire import Remote

EXPECTED = {
    "moved": "6b92ffdf6ddfadcc",
    "local": "0061c8f13bf84192",
    "world_moved": "7d2a8171bd55362a",
    "world": "cf436fa03fd9f05c",
}


def check(mode, d):
    assert d["method"] == "reach" and d["variant"] == mode
    assert d["camera"] == "01a5356759a1b9ef" and d["encoder"] == EXPECTED[mode]
    assert d["digest"] == CARDS["aligned"] and d["threshold"] == 0.0
    assert d["seed_pick"] == 1935 and d["seed"] == 3107
    assert d["encoder_params"] == 128209 + 462393 and d["params"] == 461048


def mount(choices):
    assert set(choices) <= set(EXPECTED)
    server = Remote(
        "reach_link.py",
        ["--modes", ",".join(choices)],
        sys.executable,
        os.getenv("PYTHONPATH", ""),
    )
    for key, d in server.meta["catalog"].items():
        check(key, d)
    return server


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--groups", default="pilot")
    p.add_argument("--modes", default="moved")
    p.add_argument("--who", choices=["qwen", "ora"], default="qwen")
    p.add_argument("--readout", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--sock", type=int)
    p.add_argument("--locked", action="store_true")
    a = p.parse_args()
    if a.sock is not None:
        catalog = policies(a.modes.split(","))
        for key, policy in catalog.items():
            check(key, policy.card)
        serve(a, catalog)
    else:
        assert a.out is not None
        run(a, extra=mount)
