"""Replay with a fresh physics state. Native goal and released-then-stable goal are separate."""

import argparse
import json
from pathlib import Path

import numpy as np
from demos import store
from pro_world import OBJECT_ID, TARGETS, Pro, records
from replay import play
from scene import NEUTRAL, frozen


def check(table, f, frames=None, size=720):
    r = json.loads(f.with_suffix(".json").read_bytes())
    g = r["goal"]
    if r["split"] not in ("pilot", "cross", "crossdev"):
        assert g == table.origin and r["question"] == table.instruction
        assert r["init"] == frozen(table.original[r["case"]])
    score = play(
        table, f, 0, frames, size, record_pixels=frames is not None, overview=True
    )
    held = []
    distances = []
    if r["success"]:
        u = NEUTRAL.copy()
        with np.load(f.with_suffix(".npz")) as z:
            u[-1] = z["actions"][-1, -1]
        start = table.xyz()[OBJECT_ID[g]]
        for _ in range(50):
            _, status = table.step(u)
            held.append(int(status[4 + len(TARGETS) + g]))
            distances.append(np.linalg.norm(start - table.xyz()[OBJECT_ID[g]]))
    score.update(
        more=len(held),
        still=sum(held),
        last=held[-1] if held else None,
        max_drift_mm=round(max(distances) * 1000, 3) if held else None,
    )
    return score


def run(a):
    root = records()
    tables = {}
    rows = {}
    for src in a.sources:
        paths = (
            sorted(src.rglob("*.json")) if src.is_dir() else [src.with_suffix(".json")]
        )
        for f in paths:
            assert not f.is_absolute() and ".." not in f.parts
            r = json.loads(f.read_bytes())
            k = r.get("world", r["family"])
            assert k in root
            rows.setdefault(k, []).append(f.with_suffix(""))
    assert rows
    try:
        for k, group in rows.items():
            table = None
            for j, f in enumerate(group):
                if j % a.workers != a.rank:
                    continue
                out = a.out / f
                if out.with_suffix(".json").is_file():
                    continue
                if table is None:
                    table = Pro(root[k], render=a.movie)
                    tables[k] = table
                s = check(table, f, out if a.movie else None, a.size)
                store(out, s, None)
                print(f, s["steps"], s["success"], s["still"], flush=True)
            if table:
                tables.pop(k).close()
    finally:
        for table in tables.values():
            table.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--movie", action="store_true")
    p.add_argument("--size", type=int, default=720)
    run(p.parse_args())
