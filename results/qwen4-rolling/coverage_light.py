"""Only change the texture convention or how often vision refreshes after the fork."""

import argparse
import random
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch

from coverage_cases import read
from coverage_change import model
from coverage_run import FIRST_SEED, assignment, get_model
from grip_live import run
from replay_action import Captured


def launch(interpreter):
    a, b = socket.socketpair()
    proc = subprocess.Popen(
        [
            interpreter,
            "-u",
            str(Path(__file__).with_name("coverage_colors.py")),
            "--world",
            str(b.fileno()),
        ],
        pass_fds=(b.fileno(),),
    )
    b.close()
    return Connection(a.detach()), proc


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    plans = read(a.inp / "pairs.json")
    owners = assignment(plans)
    assert len(owners) == 32
    audit = {
        r["i"]: r["digest"]
        for r in read(a.root / "colors/audit.json")["rows"]
        if r["mode"] == "linear"
    }
    assert len(audit) == 32
    if a.focus:
        from coverage_focus import get_focus

        assert a.slow
        tags = ["s8", "only2", "only8"]
        nets = {
            k: Captured((get_model if k == "s8" else get_focus)(a.fit, k, FIRST_SEED))
            for k in tags
        }
    else:
        tags = ["s2", "repair"] + ([] if a.slow else ["w8"])
        nets = {
            k: Captured((model if k == "repair" else get_model)(a.fit, k, FIRST_SEED))
            for k in tags
        }
    suffix = "slow" if a.slow else "fast"
    rng = random.Random(16812 + 100 * a.worker + int(a.slow))
    conn, proc = launch(a.simulator)
    try:
        for r in sorted(plans, key=lambda r: (r["task"], r["i"])):
            i = r["i"]
            if owners[i] != a.worker:
                continue
            a.dest = a.root / ("focus" if a.focus else "light") / f"{i:03d}"
            a.dest.mkdir(parents=True, exist_ok=True)
            jobs = [(k, w) for k in tags for w in ("go", "stay")]
            rng.shuffle(jobs)
            for tag, arm in jobs:
                name = tag + suffix + arm
                a.names = [name]
                if (a.dest / name / "complete.json").exists():
                    continue
                change = arm == "go"
                run(
                    a,
                    conn,
                    {**r, "original": None},
                    nets[tag],
                    {name: r["new"] if change else ""},
                    series_steps=140 if change else 60,
                    linear_png=True,
                    image_every=10 if a.slow else 1,
                )
                with np.load(a.dest / name / "policy.npz", allow_pickle=False) as q:
                    assert q["digests"][0] == audit[i]
                    if a.focus:
                        with np.load(
                            a.root
                            / "light"
                            / f"{i:03d}"
                            / ("s2slow" + arm)
                            / "policy.npz",
                            allow_pickle=False,
                        ) as base:
                            for k in ("states", "digests", "last"):
                                assert np.array_equal(base[k][0], q[k][0])
                        assert np.array_equal(
                            q["last"], q["last"][::10].repeat(10, axis=0)
                        )
                    elif a.slow:
                        with np.load(
                            a.dest / (tag + "fast" + arm) / "policy.npz",
                            allow_pickle=False,
                        ) as fast:
                            for k in ("states", "last", "actions", "digests"):
                                assert np.array_equal(fast[k][0], q[k][0])
                        assert np.array_equal(
                            q["last"], q["last"][::10].repeat(10, axis=0)
                        )
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "fit", "model", "inp", "capture", "simulator"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--worker", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--slow", action="store_true")
    p.add_argument("--focus", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
