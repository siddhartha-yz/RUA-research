"""Run the interruption schedule on new closed-loop trials. No wall-time deadline."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from act import Infer
from bag_model import intent
from demos import store
from slip_world import Slip, initial
from trust_conditions import DEV, GROUPS, ITEMS, NAMES, TEST, N, P, conditions
from trust_gate import Gate
from trust_policy import play


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def run(a):
    if a.locked:
        assert a.start == TEST and a.count == N
        assert len(a.hash) == 16 and a.hash == digest(a.head)
    else:
        assert DEV <= a.start and a.start + a.count <= DEV + 12
    world = Slip()
    try:
        motor = Infer(a.weights)
        tags = {"motor": digest(a.weights), "head": digest(a.head)}
        assert not a.locked or tags["motor"] == "98356b1e3284efdd"
        gates = {k: Gate(a.head, k) for k in ("value", "blind", "gap")}
        for index in range(a.count * len(ITEMS)):
            if index % a.workers != a.rank:
                continue
            layout, target = a.start + index // len(ITEMS), ITEMS[index % len(ITEMS)]
            lag, tasks, donors = conditions(layout, target)
            v = initial(world, layout)
            plan = intent([target])
            base = a.out / str(layout) / str(target)
            todo = [
                (j, name)
                for j in range(len(GROUPS))
                for name in NAMES
                if name != "yoke"
            ]
            random.Random(712921 + layout * 13 + target).shuffle(todo)
            todo.extend((j, "yoke") for j in range(len(GROUPS)))
            for j, name in todo:
                f = base / GROUPS[j] / name
                if f.with_suffix(".json").is_file():
                    info = json.loads(f.with_suffix(".json").read_bytes())
                    assert all(info[k] == v for k, v in tags.items())
                    continue
                forced = []
                if name == "yoke":
                    other = base / GROUPS[donors[j]] / "value.json"
                    forced = json.loads(other.read_bytes())["extras"]
                world.choose(*tasks[j])
                r, z, _ = play(
                    world,
                    motor,
                    v,
                    [target],
                    plan,
                    period=P.get(name, 7),
                    lag=lag,
                    gate=gates.get(name),
                    forced=forced,
                )
                assert world.entry and not r["changed_pixels"]
                r.update(
                    layout=layout,
                    target=target,
                    group=GROUPS[j],
                    mode=name,
                    event=world.entry,
                    cut=gates[name].threshold if name in gates else None,
                    donor=GROUPS[donors[j]] if name == "yoke" else None,
                    **tags,
                )
                store(f, r, z)
                print(
                    index,
                    j,
                    name,
                    r["success"],
                    r["steps"],
                    r["queries"],
                    r["extras"],
                    flush=True,
                )
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--weights", type=Path, default=Path("mixAR/read/3600.pt"))
    p.add_argument("--head", type=Path, default=Path("trustNet/probe.npz"))
    p.add_argument("--hash")
    p.add_argument("--start", type=int, default=DEV)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--locked", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    run(p.parse_args())
