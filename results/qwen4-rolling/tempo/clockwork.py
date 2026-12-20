"""A paced LIBERO loop. No blocking model calls between the start signal and the last step."""

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
from demos import store
from orders import make
from scene import HZ, NEUTRAL, STOCK, Table, camera, frozen
from wire import pi

NOW = time.perf_counter_ns
TICK = 1_000_000_000 // HZ
LIMIT = 240


def sleep_until(ns):
    # Do not release a future camera frame before its physics period elapses.
    gap = ns - NOW()
    if gap > 0:
        time.sleep(gap * 1.0e-9)


def cap(ns):
    return round(float(ns) * 1.0e-6, 4)


def imagehash(obs):
    return frozen(np.stack((obs["agentview_image"], obs["robot0_eye_in_hand_image"])))


def spec(a):
    if a.script:
        return json.loads(a.script.read_text())
    pool = []
    for name in a.families.split(","):
        rows = make(a.split, name, 20 if a.split == "test" else 15)
        for q in rows:
            if a.start <= q["case"] < a.start + a.count:
                pool.append(q)
    return pool


def initial(table, q, spread=0.0):
    if "world" in q:
        assert not spread
        k = int(q["layout"])
        if q["world"] == "libero1":
            from libero.libero import benchmark
            from scene import native_starts

            assert 10 <= k < 50
            if not hasattr(table, "additional_starts"):
                table.additional_starts = native_starts(
                    benchmark.get_benchmark_dict()["libero_goal"](), 1
                )
            return table.additional_starts[k].copy(), 7623341 + k * 313
        assert q["world"] == "reset" and 10000 <= k < 10040
        return table.train_start(k), 7623341 + k * 313
    j = q["case"]
    if q["split"] == "test":
        assert 0 <= j < 20 and not spread
        i = j + (0 if q["family"] == "roster" else 20)
        return table.original[i].copy(), 901217 + i * 313
    i = 4000 + j + (0 if q["family"] == "roster" else 100)
    return table.train_start(i, spread), 901217 + i * 313


def destination(folder, kind, q):
    return folder / kind / q["family"] / f"{q['case']:03d}" / str(q["pair"])


def pack(q):
    return {k: q[k] for k in ("case", "pair", "family", "goal", "split")}


class Baseline:
    def __init__(self, server, manager, chunk=5):
        self.server = server
        self.manager = manager
        self.chunk = chunk
        self.look = {
            "wait": 0,
            "ahead": 2,
            "skip": 2,
            "short": 1,
            "skip3": 3,
            "early": 3,
        }[manager]

    def before(self, seed):
        self.seed = seed
        self.queue = deque()
        self.events = []
        self.plans = []
        self.available = 0
        self.inflight = None
        assert not self.server.busy

    def receive(self, tick):
        plan, t = self.server.get()
        assert len(plan) == 1
        plan = plan[0]
        frame, remaining = self.inflight
        self.inflight = None
        skip = remaining if self.manager.startswith("skip") else 0
        use = plan[skip : skip + self.chunk]
        assert len(use) == self.chunk
        self.queue.extend((len(self.plans), j + skip, u) for j, u in enumerate(use))
        self.plans.append(plan)
        self.events.append([frame, tick, remaining, skip, *map(int, t)])

    def action(self, t, obs, question, previous, clock):
        if self.server.ready():
            self.receive(t)
        if not self.server.busy and len(self.queue) <= self.look:
            self.inflight = (t, len(self.queue))
            self.server.send(
                [camera(obs, question)], self.seed if not self.events else None
            )
        if self.queue:
            key, step, cmd = self.queue.popleft()
            return cmd.copy(), key, step
        return None, -1, -1

    def finish(self, t, ts):
        if self.server.busy:
            self.receive(t)
        assert bool(self.events)
        calls = np.array(self.events, dtype=np.int64)
        calls[:, 4:] -= ts
        return {
            "calls": len(calls),
            "model_ms": [cap(y - x) for x, y in calls[:, 5:7]],
        }, {"calls": calls, "plans": np.array(self.plans)}


def timed(table, actor, q, case, seed, question, limit=LIMIT):
    obs = table.reset(case)
    actor.before(seed)
    cmds = []
    raw = [table.snapshot()]
    frames = []
    audit = []
    trace = []
    previous = NEUTRAL.copy()
    first_img = imagehash(obs)
    start = NOW()
    goal = q["goal"]
    for i in range(limit):
        arrival = NOW()
        if arrival - start >= limit * TICK:
            break
        v, call, slot = actor.action(i, obs, question, previous, start)
        if v is None:
            v = NEUTRAL.copy()
            v[-1] = previous[-1]
            assert call < 0
        due = NOW()
        previous = v.copy()
        frames.append(imagehash(obs))
        obs, bits = table.step(v)
        cmds.append(v)
        audit.append(bits)
        raw.append(table.snapshot())
        physical = NOW()
        sleep_until(start + (i + 1) * TICK)
        now = NOW()
        trace.append(
            [call, slot, arrival - start, due - start, physical - start, now - start]
        )
        if table.end[goal] > 0 or now - start >= limit * TICK:
            break
    stop = NOW()
    n = len(cmds)
    info, fields = actor.finish(n, start)
    a = np.asarray(trace, dtype=np.int64)
    command = np.asarray(cmds)
    acted = np.flatnonzero(a[:, 0] >= 0)
    movement = np.flatnonzero(np.any(np.abs(command[:, :6]) > 1.0e-5, axis=1))
    t = table.outcome()
    ends = t["stable"]
    finished = ends[goal] > 0
    assert not finished or ends[goal] == n
    stable_time = stop - start if finished else None
    # Wall overrun counts as failure. A timeout is charged the full deadline in summaries.
    status = bool(finished and stable_time <= limit * TICK)
    cfg = dict(
        **pack(q),
        **t,
        success=status,
        done_ms=cap(stable_time) if finished else None,
        first_ms=cap(a[acted[0], 3]) if len(acted) else None,
        movement_ms=cap(a[movement[0], 3]) if len(movement) else None,
        elapsed_ms=cap(stop - start),
        first_predicate_ms=cap(a[t["first"][goal] - 1, 5])
        if t["first"][goal] > 0
        else None,
        idle=int(np.sum(a[:, 0] < 0)),
        after_start=int(np.sum(a[acted[0] :, 0] < 0)) if len(acted) else n,
        overruns=int(np.sum(a[:, 4] > np.arange(1, n + 1) * TICK)),
        max_late_ms=cap((a[:, 3] - np.arange(n) * TICK).max()),
        seed=int(seed),
        limit=limit,
        init=frozen(case),
        start=frozen(raw[0]),
        image=first_img,
        **info,
    )
    return cfg, dict(
        **fields,
        initial=case,
        states=raw,
        images=frames,
        checks=audit,
        actions=command,
        trace=a,
    )


def printrow(kind, row):
    print(
        kind,
        row["family"],
        row["case"],
        row["pair"],
        row["goal"],
        int(row["success"]),
        row["elapsed_ms"],
        row["movement_ms"],
        row["idle"],
        row["overruns"],
        flush=True,
    )


def baseline(a):
    tasks = spec(a)
    jobs = []
    for method in a.methods.split(","):
        for prompt in a.prompts.split(","):
            assert prompt in ("direct", "raw", "options")
            for row in tasks:
                jobs.append((method, prompt, row))
    random.Random(18741).shuffle(jobs)
    server = pi(a.steps, 10)
    table = None
    try:
        print(server.meta, flush=True)
        table = Table()
        for j, (method, prompt, q) in enumerate(jobs):
            if j % a.workers != a.rank:
                continue
            kind = f"{prompt}-{method}"
            path = destination(a.out, kind, q)
            if path.with_suffix(".json").exists():
                continue
            first, seed = initial(table, q, a.spread)
            msg = STOCK[q["goal"]] if prompt == "direct" else q["question"]
            if prompt == "options":
                msg += (
                    " Choose and perform one possible action. " + ". ".join(STOCK) + "."
                )
            actor = Baseline(server, method, a.chunk)
            row, data = timed(table, actor, q, first, seed, msg, a.limit)
            row.update(kind=kind, ode=a.steps, execute=a.chunk, device=server.meta)
            store(path, row, data)
            printrow(kind, row)
    finally:
        if table:
            table.close()
        server.close()


def common(p):
    p.add_argument("out", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--families", default="roster,transfer")
    p.add_argument("--script", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--spread", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--limit", type=int, default=LIMIT)
    return p


if __name__ == "__main__":
    p = common(argparse.ArgumentParser())
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--methods", default="wait,ahead,skip")
    p.add_argument("--prompts", default="direct")
    baseline(p.parse_args())
