"""Blocked item transfer with matched regular-only training for each item subset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from bag_fit import train
from slip_fit import intervals

GROUPS = {"A": "0624", "B": "0615"}


def hash_of(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def make(a):
    by_item = {}
    kept = {}
    keys = {}
    for s in "012456":
        a.source = a.butter if s == "6" else a.other
        a.mode = "shift"
        examples, summary = intervals(a, int(s), limit=a.layouts)
        assert 1 <= len(examples) == summary["counts_extra"]["kept"]
        kept[s] = len(examples)
        keys[s] = summary
        by_item[s] = [
            {
                "path": str(f),
                "layout": int(f.parent.name),
                "item": label[0],
                "steps": n,
                "cut": cut,
                "span": span,
            }
            for f, _, label, n, cut, span in examples
        ]
    each = min(a.each, min(kept.values()))
    selected = {}
    for s, rows in by_item.items():
        order = np.random.default_rng(81123 + int(s)).permutation(len(rows))[:each]
        selected[s] = [rows[int(j)] for j in sorted(order)]
        assert all(z["item"] == int(s) and z["span"] == 32 for z in selected[s])
    return {
        "kept": kept,
        "used_per_item": each,
        "info": keys,
        "selection": selected,
        "digest": hash_of(selected),
    }


def select(a, bank):
    group = GROUPS[a.group]
    amount = bank["used_per_item"]
    chosen = bank["selection"]
    assert bank["digest"] == hash_of(chosen)
    selected = [chosen[s][j] for j in range(amount) for s in group]
    result = []
    for v in selected:
        item = v["item"]
        assert (
            str(item) in group
            and v["span"] == 32
            and 21500 <= v["layout"] < 21500 + a.layouts
        )
        source = Path(v["path"])
        assert source.is_relative_to(a.butter if item == 6 else a.other)
        assert source.stem == str(item) and int(source.parent.name) == v["layout"]
        base = a.root / "one" / source.parent.name / source.stem
        spec = json.loads(source.read_bytes())
        known = json.loads(base.with_suffix(".json").read_bytes())
        assert (
            spec["success"]
            and not spec["event"]["overlap"]
            and not spec["event"]["contact"]
        )
        assert known["success"] and known["initial"] == spec["initial"]
        assert spec["cut"] == v["cut"] and spec["steps"] == v["steps"]
        if a.mode == "control":
            path, n = base, known["steps"]
        else:
            path, n = source, v["steps"]
        result.append((path, "one", [item], n, v["cut"], a.span))
    assert len(result) == amount * len(group)
    return result, {
        "group": a.group,
        "trained_items": group,
        "mode_extra": a.mode,
        "count_each": amount,
        "schedule": hash_of(selected),
        "all_schedules": bank["digest"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--dest", type=Path)
    p.add_argument("--group", choices=list(GROUPS))
    p.add_argument("--mode", choices=("control", "shift"))
    p.add_argument("--butter", type=Path, default=Path("sFull"))
    p.add_argument("--other", type=Path, default=Path("sOther"))
    p.add_argument("--initial", type=Path, default=Path("bagfit3"))
    p.add_argument("--root", type=Path, default=Path("room-flat"))
    p.add_argument("--earlier", type=Path, default=Path("bag-singles"))
    p.add_argument("--seed", type=int, default=771382)
    p.add_argument("--each", type=int, default=224)
    p.add_argument("--layouts", type=int, default=64)
    p.add_argument("--check", action="store_true")
    p.set_defaults(
        start=21500,
        count=144,
        span=32,
        steps=3600,
        extra_per_batch=16,
        lr=0.000065,
        modes="read",
        init_step=18000,
        width=512,
        blocks=5,
        max_frames=410000,
        batch=128,
        xyz=1.0,
    )
    a = p.parse_args()
    if a.prepare:
        meta = make(a)
        print(meta["kept"], meta["used_per_item"], meta["digest"])
        a.manifest.write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")
    else:
        assert a.mode and a.group
        data, info = select(a, json.loads(a.manifest.read_bytes()))
        print(info)
        if not a.check:
            assert a.dest is not None
            train(a, data, info)
