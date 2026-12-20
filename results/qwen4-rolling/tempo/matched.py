"""Run the original task files and initialization indices used in a public Astra collection.

The evaluator reads only task parameters to set up the environment. It sends the
ordinary initial camera, request, and (for the motor) new images and gripper state.
No reference demonstrations, successes, or actions are loaded by either model.
"""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from act import open_actor
from clockwork import Baseline, destination, printrow, timed
from demos import store
from joint import Readout, Shared, Stream
from scene import SUITE_IDS, Table
from wire import pi


def verify(suite, task_id, x, initial):
    task = Path(suite.get_task_bddl_file_path(task_id))
    init = task.parents[2] / "init_files" / "libero_goal" / (task.stem + ".pruned_init")
    assert task_id == x["task"]
    for k, p in [("task_digest", task), ("init_digest", init)]:
        assert hashlib.sha256(p.read_bytes()).hexdigest()[:24] == x[k]
    np.testing.assert_allclose(initial[1:8], x["arm"], atol=0.00000051, rtol=0)


def run(a):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    entries = json.loads(a.public.read_bytes())["rows"]
    rng = random.Random(365502)
    tasks = list(SUITE_IDS)
    rng.shuffle(tasks)
    lang = a.weights is not None
    modes = a.modes.split(",") if lang else ["direct"]
    assert not lang or set(modes) <= {"short", "parallel"}
    if lang:
        read = Readout(a.readout)
        worker = Stream(read.cut)
    else:
        worker = pi(10, 10)
    motor = None
    try:
        if lang:
            motor = open_actor(a.weights)
        for task in tasks:
            label = SUITE_IDS.index(task)
            jobs = [(x, m) for x in entries if x["task"] == task for m in modes]
            rng.shuffle(jobs)
            t = Table(origin=task)
            assert len(jobs) == 10 * len(modes)
            try:
                for x, m in jobs:
                    j = x["case"]
                    if not a.start <= j < a.start + a.count:
                        continue
                    first = t.original[j].copy()
                    verify(suite, task, x, first)
                    q = {
                        "case": j,
                        "pair": 0,
                        "family": f"task{task}",
                        "goal": label,
                        "split": "collect",
                    }
                    path = destination(a.out, m, q)
                    if path.with_suffix(".json").exists():
                        continue
                    if lang:
                        worker.clear()
                        actor = Shared(worker, motor, read, m, 4, True, 1536)
                    else:
                        actor = Baseline(worker, "skip", 5)
                    row, z = timed(
                        t,
                        actor,
                        q,
                        first,
                        638111 + task * 31 + j,
                        x["language"],
                        x["budget"],
                    )
                    row.update(kind=m, origin=task)
                    if lang:
                        row.update(
                            flush=True,
                            base="ora" if os.getenv("TEMPO_ORA") == "1" else "qwen4",
                            prompt=os.getenv("TEMPO_QUESTION", "base"),
                            tokens=1536,
                        )
                    else:
                        row.update(ode=10, execute=5, device=worker.meta)
                    store(path, row, z)
                    printrow(m, row)
            finally:
                t.close()
    finally:
        if motor:
            motor.close()
        worker.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--public", type=Path, default=Path(__file__).with_name("astra_public.json")
    )
    p.add_argument("--weights", type=Path)
    p.add_argument("--readout", type=Path, default=Path("read1.npz"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--modes", default="short,parallel")
    run(p.parse_args())
