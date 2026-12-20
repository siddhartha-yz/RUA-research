"""Export verified fixed-activation delivery experiments. Match the two logs by condition."""

import argparse
from pathlib import Path

import numpy as np
from pulse_stats import indexed, primary, verify
from report import get
from scene import frozen

from extract import checked, read, save


def one(src, base, r, other):
    f = src / "till" / f"{r['case']:03d}" / str(r["pair"])
    live = read(f.with_suffix(".json"))
    with np.load(f.with_suffix(".npz")) as z:
        u, s = z["actions"], z["states"]
    assert frozen(u)[:16] == r["actions"] and r["steps"] == len(u)
    assert all(
        r[k] == other[k]
        for k in (
            "goal",
            "layout",
            "pair",
            "case",
            "init",
            "reset",
            "question",
            "windows",
            "tint",
        )
    )
    assert live["windows"] == r["windows"] and live["pair"] == r["pair"]
    candidates = [
        e["value"] for e in live["signals"] if e["stage"] == "dest" and e["active"]
    ]
    (message,) = candidates or [None]
    assert (message is not None) == ("choice" in r)
    if message is not None:
        assert int(np.argmax(message[2:])) == r["choice"]
    expected = {}
    tick = r.get("choice_at")
    if tick is not None:
        assert 40 <= tick < len(u)
        if "choice" in other:
            expected["borrow"] = other["choice_at"]
        expected["immediate"] = 40
    expected["identical"] = None
    folder = base / "till" / f"{r['case']:03d}" / str(r["pair"])
    assert {f.stem for f in folder.glob("*.json")} == set(expected)
    for label, at in expected.items():
        file = folder / label
        path = file.with_suffix(".json")
        y = read(path)
        audit = read(Path("audit") / path)
        assert audit["verified"] and all(
            audit[k] == y[k]
            for k in ("steps", "success", "colors", "tint", "windows", "goal")
        )
        assert all(
            y[k] == live[k]
            for k in (
                "layout",
                "pair",
                "case",
                "start",
                "init",
                "goal",
                "windows",
                "tint",
                "colors",
            )
        )
        assert y["method"] == label and y["input"] == message
        assert y["delivery"] == tick and y["alternative"] == at
        n = len(u) if at is None else min(tick, at)
        assert y["cut"] == y["common"] == n and n >= 40
        z, d = checked(file, y)
        with z:
            alt = z["actions"]
            np.testing.assert_array_equal(s[: n + 1], z["states"][: n + 1])
            np.testing.assert_array_equal(u[:n], alt[:n])
            assert y["prefix"] == frozen(s[: n + 1])[:16]
            assert y["success"] == (y["stable"][r["goal"]] > 0)
            if label == "identical":
                assert len(u) == len(alt) and y["changed"] is None
                assert audit["still"] == r["held"] or (
                    not r["ok"] and r["steps"] == 240
                )
                assert r["actions"] == d["actions"]
            else:
                overlap = min(len(u), len(alt))
                diff = np.flatnonzero((u[:overlap] != alt[:overlap]).any(1))
                changed = (
                    int(diff[0])
                    if len(diff)
                    else (overlap if len(alt) != len(u) else None)
                )
                assert changed == y["changed"] and (changed is None or changed >= n)
            yield {
                "case": r["case"],
                "pair": r["pair"],
                "layout": r["layout"],
                "goal": y["goal"],
                "choice": r.get("choice"),
                "source": base.name,
                "kind": label,
                "live": r["ok"],
                "normal": tick,
                "other": other.get("choice_at"),
                "delivered": at,
                "unchanged": n,
                "steps": y["steps"],
                "success": y["success"],
                "held": audit["still"],
                "first": y["changed"],
                "prefix": y["prefix"],
                "restored": y["restored"],
                "actions": d["actions"],
            }


def run(a):
    trials = {k: get(p)["runs"][k] for p, k in ((a.real, "stream"), (a.mtp, "mtp"))}
    for rows in trials.values():
        verify(rows, 10)
    index = {k: indexed(v) for k, v in trials.items()}
    out = []
    for src, key, other in ((a.a, "stream", "mtp"), (a.b, "mtp", "stream")):
        for r in primary(trials[key]):
            match = index[other][r["layout"]][r["pair"]]
            out.extend(one(src, a.base / key, r, match))
            if not len(out) % 100:
                print(key, len(out), flush=True)
    assert len(out) == len(list(a.base.rglob("*.json")))
    save(a.out, out)
    print(len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("pulseClock"))
    p.add_argument("--real", type=Path, default=Path("pulse-A.gz"))
    p.add_argument("--mtp", type=Path, default=Path("pulse-X.gz"))
    p.add_argument("--a", type=Path, default=Path("pulseA/stream"))
    p.add_argument("--b", type=Path, default=Path("pulseX/stream"))
    run(p.parse_args())
