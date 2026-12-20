"""Merge a predeclared set of log directories with their matching readouts.

Both the timing checks in extract and an independent replay of the physics are
required. The public export contains no RGB, model outputs, text or tensors.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scene import frozen

from extract import export, labels, save

CROSS = tuple(
    root + str(p) + str(s)
    for root in ("cross", "shiftcross")
    for p in range(2)
    for s in range(2)
)
STUDIES = {
    "development": [
        ("read1.npz", ("live2", "live2ab", "natdev", *CROSS)),
        ("orabase1.npz", ("ora1",)),
    ],
    "main": [
        ("read1.npz", ("holdq", "holdp", "holdr")),
        ("orabase1.npz", ("holdo",)),
        ("oread1.npz", ("holdob",)),
    ],
}
SIZE = {
    "live2": 60,
    "live2ab": 40,
    "natdev": 40,
    "ora1": 40,
    "holdq": 320,
    "holdo": 160,
    "holdob": 80,
    "holdp": 240,
    "holdr": 160,
}


def cross_check(root, bag):
    links = {}
    seq = {}
    for key in CROSS:
        rows = bag[key]
        shifted = key.startswith("shift")
        ix = range(1300, 1316) if shifted else range(1200, 1224)
        ticks = ([0] if key[-1] == key[-2] else []) + (
            [24, 65] if shifted else [4, 24, 48, 65]
        )
        assert sorted((r["case"], r["at"], r["goal"]) for r in rows) == [
            (i, k, y) for i in ix for k in ticks for y in (3, 4)
        ]
        for row in rows:
            i, k, y = row["case"], row["at"], row["goal"]
            f = root / row.get("rerun", key) / f"t{k}" / f"{i:03d}" / f"{y}.npz"
            with np.load(f) as z:
                assert k < row["steps"] and frozen(z["initial"])[:16] == row["init"]
                assert (z["language"][:k, 2:] == 0).all() and (
                    z["language"][k:, 2 + y] == 1
                ).all()
                assert (z["language"][:, 1] == 1).all()
                for point in ticks:
                    if point > k:
                        continue
                    act = frozen(z["actions"][:point])
                    hand = frozen(z["hand"][:point])
                    states = frozen(z["states"][: point + 1])
                    index = i, key[-2] if point else "*", point
                    sig = (act, hand, states)
                    assert links.setdefault(index, sig) == sig
                assert states[:16] == row["prefix"]
                row["command_prefix"] = act[:16]
                row["lifted_early"] = bool((z["checks"][:k, 3] > 0).any())
                row["prefix_hand"] = hand[:16]
                assert seq.setdefault(i, row["reset"]) == row["reset"]
    assert len(seq) == len(set(seq.values())) == 40


def recheck(root, book, check):
    # Preserve all four original runs at the only discordant prefix in the
    # study. Re-measure both alternatives for each suffix with the same prefix.
    original = {}
    for suffix in ("0", "1"):
        name = "cross1" + suffix
        group = "recheck1" + suffix
        path = root / group
        if not path.exists():
            continue
        saved = [r for r in book[name] if (r["case"], r["at"]) == (1210, 48)]
        assert len(saved) == 2
        original[name] = saved
        fresh = export(root, [group], require_audit=check)[group]
        assert len(fresh) == 2
        for row in fresh:
            row["rerun"] = group
        book[name] = [r for r in book[name] if r not in saved] + fresh
    if original:
        assert len({r["prefix"] for v in original.values() for r in v}) == 2
    return original


def lasting(root, book, names, tick=None):
    for key in names:
        for r in book[key]:
            if not r["ok"] or (tick is not None and r.get("at") != tick):
                continue
            if "at" in r:
                sub = Path(f"t{r['at']}") / str(r["case"]) / f"{r['goal']}.json"
            else:
                sub = (
                    Path(r["kind"])
                    / r["family"]
                    / f"{r['case']:03d}"
                    / f"{r['pair']}.json"
                )
            x = json.loads((root / "durable" / key / sub).read_bytes())
            assert r["goal"] == x["goal"] and r["held"] == x["passing"]
            assert r["after"] == x["final"] and r["drift"] == x["peak_mm"]
            r["postcheck"] = x


def series(root, kind, check=True):
    book = {}
    for head, paths in STUDIES[kind]:
        group = export(root, paths, head, check, check_twins=kind != "development")
        for name, rows in group.items():
            if name in SIZE:
                assert len(rows) == SIZE[name]
                assert all(
                    row["split"] == ("test" if kind == "main" else "dev")
                    for row in rows
                )
                if kind == "main":
                    assert all(r.get("clear", True) for r in rows)
        book.update(group)
    out = {"runs": book}
    if kind == "main" and check:
        lasting(root, book, book)
    if kind == "development":
        out["original"] = recheck(root, book, check)
        cross_check(root, book)
        if check:
            lasting(root, book, CROSS, 65)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("series", choices=STUDIES)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = series(a.root, a.series)
    train = labels(a.root)
    hashes = {x[-1] for x in train["demonstrations"]}
    assert all(x["init"] not in hashes for vals in out["runs"].values() for x in vals)
    save(a.output, out)
