"""Numerical checks for matched intervention on hidden states, after simulator replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pulse_stats import indexed, primary, verify
from report import get, q
from scene import frozen

from extract import checked, read, save


def mates(k, test):
    yield "identical", k
    if k % 5 == 4:
        return
    base, i = divmod(k, 5)
    for name, new in (
        ("first_light", [2, 3, 0, 1]),
        ("second_light", [1, 0, 3, 2]),
        ("both_lights", [3, 2, 1, 0]),
    ):
        yield name, 5 * base + new[i]
    if test:
        yield "numbers", 5 * (1 - base) + i
    yield "drop", k


def path(root, r):
    return root / "till" / f"{r['case']:03d}" / str(r["pair"])


def gather(root, data, source, folder):
    rows = data["runs"]["stream"]
    test = data["split"] == "test"
    verify(rows, 10 if test else 5)
    groups = indexed(rows)
    out = defaultdict(list)
    for x in rows:
        f = path(root / source, x)
        live = read(f.with_suffix(".json"))
        with np.load(f.with_suffix(".npz")) as z:
            actions, states = z["actions"], z["states"]
            assert frozen(actions)[:16] == x["actions"]
        for method, other in mates(x["pair"], test):
            member = groups[x["layout"]][other]
            dst = Path(folder) / method / f"{x['case']:03d}" / str(x["pair"])
            meta = (root / dst).with_suffix(".json")
            if method != "identical" and not ("choice" in x and "choice" in member):
                assert not meta.exists()
                continue
            a = read(meta)
            assert (a["method"], a["other"], a["alternate"]) == (
                method,
                other,
                member["goal"],
            )
            assert all(
                a[k] == live[k]
                for k in (
                    "case",
                    "layout",
                    "pair",
                    "windows",
                    "colors",
                    "tint",
                    "goal",
                    "init",
                    "start",
                )
            )
            cut = x.get("choice_at", len(actions))
            n = x["steps"] if method == "identical" else cut
            assert a["cut"] == cut and a["common"] == n
            audit = read((root / "audit" / dst).with_suffix(".json"))
            assert (
                audit["verified"]
                and audit["steps"] == a["steps"]
                and audit["success"] == a["success"]
            )
            assert all(audit[k] == a[k] for k in ("windows", "colors", "goal", "tint"))
            buf, d = checked(root / dst, a)
            with buf:
                u, s = buf["actions"], buf["states"]
                assert d["init"] == x["init"] and d["reset"] == x["reset"]
                assert frozen(s[: n + 1])[:16] == a["prefix"] and d["steps"] <= 240
                np.testing.assert_array_equal(s[: n + 1], states[: n + 1])
                np.testing.assert_array_equal(u[:n], actions[:n])
                h = min(len(u), len(actions))
                diff = np.flatnonzero((u[:h] != actions[:h]).any(1))
                new = (
                    int(diff[0])
                    if len(diff)
                    else (h if len(u) != len(actions) else None)
                )
                assert new == a["changed"] and (new is None or new >= n)
                if method == "identical":
                    assert len(u) == n and new is None and d["actions"] == x["actions"]
                assert a["opposite"] == bool(a["stable"][member["goal"]] > 0)
            message = a["input"]
            if method == "drop" or "choice" not in member:
                assert message is None
            else:
                ref = read(path(root / source, member).with_suffix(".json"))
                (signal,) = [
                    z for z in ref["signals"] if z["stage"] == "dest" and z["active"]
                ]
                assert (
                    message == signal["value"]
                    and np.argmax(message[2:]) == member["choice"]
                )
            out[method].append(
                dict(
                    d,
                    layout=x["layout"],
                    pair=x["pair"],
                    cut=cut,
                    common=n,
                    prefix=a["prefix"],
                    first_change=new,
                    restored=len(a["restored"]),
                    other=other,
                    alternate=member["goal"],
                    new_goal=a["opposite"],
                    here=x.get("choice"),
                    there=member.get("choice"),
                    live=x["ok"],
                    original_cut=x.get("choice_at"),
                )
            )
    return {"test": test, "runs": out}


def group_ci(rows, fn):
    groups = defaultdict(list)
    for r in rows:
        groups[r["layout"]].append(float(fn(r)))
    if not groups:
        return None
    size = np.array([len(v) for v in groups.values()])
    total = np.array([sum(v) for v in groups.values()])
    ix = np.random.default_rng(720706).integers(len(size), size=(10000, len(size)))
    y = total[ix].sum(1) / size[ix].sum(1)
    return [
        round(float(total.sum() / size.sum()), 5),
        *np.round(np.quantile(y, [0.025, 0.975]), 5).tolist(),
    ]


def describe(rows):
    return {
        "n": len(rows),
        "layouts": len({z["layout"] for z in rows}),
        "original_done": sum(z["before"] for z in rows),
        "original_after": sum(z["ok"] for z in rows),
        "other_done": sum(z["otherwise"] for z in rows),
        "other_after": sum(z["new_goal"] for z in rows),
        "switches": sum(z["switch"] for z in rows),
        "commands_changed": sum(z["first_change"] is not None for z in rows),
        "hidden_argmax_changed": sum(z["here"] != z["there"] for z in rows),
        "source_effect": group_ci(rows, lambda x: int(x["ok"]) - int(x["before"])),
        "other_effect": group_ci(
            rows, lambda x: int(x["new_goal"]) - int(x["otherwise"])
        ),
        "treated": group_ci(rows, lambda x: x["switch"]),
        "lag_to_first_change": q(
            z["first_change"] - z["cut"] for z in rows if z["first_change"] is not None
        ),
    }


def report(blob):
    samples = blob["runs"]["identical"]
    first = indexed(samples)
    stats = {
        "original": {
            "n": len(samples),
            "live": sum(z["live"] for z in samples),
            "ticks_only": sum(z["ok"] for z in samples),
            "core": len(primary(samples)),
            "replaced_rgb": sum(z["restored"] for z in samples),
            "scenes": sum(z["restored"] > 0 for z in samples),
        }
    }
    expected = defaultdict(set)
    for x in samples:
        for key, m in mates(x["pair"], blob["test"]):
            if key == "identical":
                continue
            if x["here"] is not None and first[x["layout"]][m]["here"] is not None:
                expected[key].add((x["layout"], x["pair"]))
    assert set(expected) == set(blob["runs"]) - {"identical"}
    for name, edges in expected.items():
        used = set()
        records = []
        same = name in ("both_lights", "drop")
        for v in blob["runs"][name]:
            x = first[v["layout"]][v["pair"]]
            other = first[v["layout"]][v["other"]]
            assert v["other"] == dict(mates(v["pair"], blob["test"]))[name]
            assert v["goal"] == x["goal"] and v["alternate"] == other["goal"]
            assert v["cut"] == x["original_cut"] and v["common"] == v["cut"]
            assert v["there"] == other["here"] and v["here"] == x["here"]
            assert (v["goal"] == v["alternate"]) == same
            if same:
                assert v["new_goal"] == v["ok"]
            if name == "numbers":
                assert v["pair"] % 5 == v["other"] % 5
            actual = (v["layout"], v["pair"])
            assert actual not in used
            used.add(actual)
            old_other = x["ok"] if same else v["alternate"] in x["wrong"]
            records.append(
                dict(
                    v,
                    before=x["ok"],
                    otherwise=old_other,
                    both_correct=x["goal"] == x["here"]
                    and other["goal"] == other["here"],
                    switch=not same
                    and x["ok"]
                    and not v["ok"]
                    and v["new_goal"]
                    and not old_other,
                )
            )
        assert used == edges
        stats[name] = {
            "all": describe(records),
            "both_decisions_correct": describe(
                [z for z in records if z["both_correct"]]
            ),
            "rescans": sum(z["restored"] for z in records),
        }
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--live", type=Path)
    p.add_argument("--source", type=Path, default=Path("pulseA/stream"))
    p.add_argument("--folder", type=Path, default=Path("pulseFlip"))
    a = p.parse_args()
    if a.root:
        result = gather(a.root, get(a.live), a.source, a.folder)
        report(result)
        save(a.file, result)
    else:
        print(
            json.dumps(report(get(a.file)), sort_keys=True, indent=1, allow_nan=False)
        )
