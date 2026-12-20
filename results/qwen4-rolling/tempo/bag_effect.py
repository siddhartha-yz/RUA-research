"""Did exchanging only the second hidden vector change which order the arm completed?"""

import argparse
import json
from pathlib import Path

import numpy as np
from bag_records import history
from bag_stats import CLEAN, correct
from report import get, q
from scene import frozen

from extract import read, save

MODES = ("identical", "flip", "mute")


def collect(root, trials, source="bagm/run", replay="bagmx"):
    rows = trials["rows"]["qwen"]
    paired = {(x["layout"], x["pair"]): x for x in rows}
    assert len(paired) == len(rows) == 96
    result = {k: [] for k in MODES}
    for x in rows:
        layout, pair = x["layout"], x["pair"]
        other = paired[layout, 1 - pair]
        assert x["state"] == other["state"] and x["reset"] == other["reset"]
        assert x["code"][0] == other["code"][0] and x["code"][1] != other["code"][1]
        cut = x.get("cut", x["ticks"])
        tail = Path(str(layout)) / str(pair)
        with np.load((root / source / tail).with_suffix(".npz")) as z:
            u, s = z["actions"], z["states"]
            assert frozen(u)[:16] == x["commands"]
        for mode in MODES:
            rel = Path(replay) / mode / tail
            if (mode != "identical" and "cut" not in x) or (
                mode == "flip" and "cut" not in other
            ):
                assert not (root / rel).with_suffix(".json").exists()
                continue
            rec = read((root / rel).with_suffix(".json"))
            assert (rec["layout"], rec["pair"], rec["mode"], rec["cut"]) == (
                layout,
                pair,
                mode,
                cut,
            )
            assert (rec["own_terminal"], rec["donor_terminal"]) == (
                "cut" in x,
                "cut" in other,
            )
            assert rec["previously"] == x["ok"]
            assert rec["own"] == list(map(int, x["code"])) and rec[
                "alternative"
            ] == list(map(int, other["code"]))
            assert rec["compared"] == (mode == "identical" or rec["steps"] > cut)
            with np.load((root / rel).with_suffix(".npz")) as z:
                v, t = z["actions"], z["states"]
                d = history(root, rel, z, rec)
                stop = min(len(v), cut)
                np.testing.assert_array_equal(t[: stop + 1], s[: stop + 1])
                np.testing.assert_array_equal(v[:stop], u[:stop])
                assert frozen(t[: stop + 1])[:16] == rec["prefix"]
                if mode == "identical":
                    np.testing.assert_array_equal(v, u)
                    np.testing.assert_array_equal(t, s)
                    # At the horizon, a failed trial can leave the alternative pair in the basket.
                    assert x["stable"] == rec["own_ok"]
                n = min(len(u), len(v))
                diff = np.flatnonzero((u[:n] != v[:n]).any(1))
                first = int(diff[0]) if len(diff) else (n if len(u) < len(v) else None)
                assert first == rec["changed_at"]
                sets = []
                for tag, items in (("own", rec["own"]), ("flip", rec["alternative"])):
                    inside = z["checks"][-1, 14:21].astype(bool)
                    final = z["checks"][-1, 21:].astype(bool)
                    ok = final[items].all() and inside.sum() == 2
                    a, b = items
                    order = 0 < d["entry"][a] < d["entry"][b]
                    assert (ok, order) == (rec[tag + "_ok"], rec[tag + "_order"])
                    sets.append(bool(ok and order))
            assert d["reset"] == x["reset"] and d["state"] == x["state"]
            result[mode].append(
                dict(
                    layout=layout,
                    pair=pair,
                    code=x["code"],
                    alt=other["code"],
                    cut=cut,
                    actor=correct(x),
                    donor=correct(other),
                    own=sets[0],
                    other=sets[1],
                    compared=rec["compared"],
                    pixels=len(rec["changed_pixels"]),
                    change=first,
                    **d,
                )
            )
    return result


def score(rows):
    return {
        "n": len(rows),
        "own": sum(x["own"] for x in rows),
        "other": sum(x["other"] for x in rows),
        "own_50": sum(x["own"] and x["still"] == 50 for x in rows),
        "other_50": sum(x["other"] and x["still"] == 50 for x in rows),
        "unseen": sum(x["code"] in CLEAN and x["alt"] in CLEAN for x in rows),
        "moves": sum(x["change"] is not None for x in rows),
        "untested": sum(not x["compared"] for x in rows),
        "pixels": sum(x["pixels"] for x in rows),
        "delay_steps": q(
            x["change"] - x["cut"] for x in rows if x["change"] is not None
        ),
    }


def report(d):
    by = {m: {(x["layout"], x["pair"]): x for x in d[m]} for m in MODES}
    assert len(by["identical"]) == len(d["identical"]) == 96
    eligible = sorted(set.intersection(*(set(k) for k in by.values())))
    assert set(eligible) == set(by["flip"])
    assert all((layout, 1 - i) in by["flip"] for layout, i in eligible)
    out = {"all": {k: score(v) for k, v in d.items()}}
    for title, sel in [
        ("matched", lambda x: True),
        ("exposed", lambda x: x["compared"]),
        ("correct_pair", lambda x: x["actor"] and x["donor"]),
        ("clean_pair", lambda x: x["code"] in CLEAN and x["alt"] in CLEAN),
    ]:
        ids = [i for i in eligible if sel(by["flip"][i])]
        if not ids:
            continue
        v = {k: score([z[i] for i in ids]) for k, z in by.items()}
        switched = {
            i: by["identical"][i]["own"]
            and by["flip"][i]["other"]
            and by["flip"][i]["compared"]
            for i in ids
        }
        v.update(
            same_start_switched=sum(switched.values()),
            pairs_both_switched=sum(
                i == 0 and ok and switched.get((layout, 1), False)
                for (layout, i), ok in switched.items()
            ),
            unchanged_success=sum(
                by["identical"][i]["own"] and by["flip"][i]["own"] for i in ids
            ),
        )
        out[title] = v
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--live", type=Path)
    a = p.parse_args()
    if a.root is not None:
        save(a.file, collect(a.root, get(a.live)))
    else:
        print(
            json.dumps(report(get(a.file)), sort_keys=True, indent=1, allow_nan=False)
        )
