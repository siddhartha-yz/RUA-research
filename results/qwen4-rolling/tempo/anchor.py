"""Compare direct placements on the same task files and start indices.

No variable computed from the external records, except the initial world,
instruction and step budget, ever enters the local simulations.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from astra_source import TASKS, check
from report import get
from scene import STOCK, SUITE_IDS

from extract import export, read, save


def tag(r):
    return int(r["family"][4:]), r["case"]


def load_local(root, source, extra):
    book = {}
    groups = ["matq", "matp", "mato"] + (["matv"] if extra else [])
    index = {(v["task"], v["case"]): v for v in source["rows"]}
    assert len(index) == 50
    init = {}
    for sub in groups:
        head = "orabase1.npz" if sub == "mato" else "read1.npz"
        rows = export(root, [sub], head, True)[sub]
        for r in rows:
            k = tag(r)
            q = index[k]
            name = sub + "/" + r["kind"]
            # The collection uses "drawer" for two cabinet-top requests.
            # Every local actor is also given the public wording verbatim.
            expected = STOCK[r["goal"]].replace(
                "on top of the cabinet", "on the top of the drawer"
            )
            assert q["language"] == expected
            assert SUITE_IDS[r["goal"]] == k[0] and r["deadline"] == 50 * q["budget"]
            assert (
                r["pair"] == 0
                and r["split"] == "collect"
                and r["family"] == f"task{k[0]}"
            )
            assert init.setdefault(k, (r["init"], r["reset"], r["initial_view"])) == (
                r["init"],
                r["reset"],
                r["initial_view"],
            )
            path = root / name / r["family"] / f"{r['case']:03d}" / "0.json"
            assert read(path)["origin"] == k[0]
            if "base" in r:
                assert r["clear"]
            with np.load(path.with_suffix(".npz")) as z:
                np.testing.assert_allclose(
                    z["initial"][1:8], q["arm"], atol=0.00000051, rtol=0
                )
                if r["first"] > 0:
                    assert (
                        abs(
                            z["trace"][r["first"] - 1, 5] / 1e6
                            - r["first_predicate_ms"]
                        )
                        < 0.0001
                    )
                else:
                    assert r["first_predicate_ms"] is None
            book.setdefault(name, []).append(r)
    assert len(init) == len(set(init.values())) == 50
    assert len(book) == (7 if extra else 5)
    return book


def local(rows, index):
    hit = [r for r in rows if r["first"] > 0]
    ok = [r for r in rows if r["ok"]]
    matched = [r for r in hit if index[tag(r)]["ok"]]

    def mid(vals):
        a = list(vals)
        return round(float(median(a)), 6) if a else None

    out = {
        "n": len(rows),
        "native": len(hit),
        "first240": sum(r["first"] <= 240 for r in hit),
        "first300": sum(r["first"] <= 300 for r in hit),
        "under12": sum(r["first_predicate_ms"] <= 12000 for r in hit),
        "strict": len(ok),
        "strict12": sum(r["elapsed_ms"] <= 12000 for r in ok),
        "last": sum(r["after"] == 1 for r in ok),
        "native_s": mid(r["first_predicate_ms"] / 1e3 for r in hit),
        "native_motion_s": mid(r["first"] / 20 for r in hit),
        "stable_s": mid(r["elapsed_ms"] / 1e3 for r in ok),
        "all_wall_until_stop_s": mid(r["elapsed_ms"] / 1e3 for r in rows),
        "wall_until_stop_total_s": round(sum(r["elapsed_ms"] for r in rows) / 1000, 6),
        "mean_capped12_s": round(
            sum(min(r["elapsed_ms"], 12000) if r["ok"] else 12000 for r in rows)
            / (1000 * len(rows)),
            6,
        ),
        "only_local_reached": len(hit) - len(matched),
        "only_external_reached": sum(index[tag(r)]["ok"] for r in rows) - len(matched),
        "paired": {
            "n": len(matched),
            "native_s": mid(r["first_predicate_ms"] / 1e3 for r in matched),
            "astra_wall_s": mid(index[tag(r)]["wall_s"] for r in matched),
            "astra_motion_s": mid(index[tag(r)]["steps"] / 20 for r in matched),
        },
        "over": sum(r["late"] for r in rows),
        "steps": sum(r["steps"] for r in rows),
    }
    if "base" in rows[0]:
        out.update(
            correct=sum(
                r["goal"] == r.get("choice") and r["choice_live"] for r in rows
            ),
            started_before=sum(
                (r["motion_ms"] or 1e9) < r.get("answer_ms", -1) for r in rows
            ),
        )
    return out


def measure(source, data):
    out = {"external": check(source), "measured": {}}
    index = {(v["task"], v["case"]): v for v in source["rows"]}
    direct = {tag(r): r for r in data["matp/direct"]}
    for label, rows in data.items():
        assert len(rows) == 50 and set(map(tag, rows)) == set(index)
        for v in rows:
            q = index[tag(v)]
            assert v["goal"] == SUITE_IDS.index(q["task"]) and v["steps"] <= q["budget"]
            assert v["replay"]
        out["measured"][label] = {
            str(k): local([v for v in rows if k == "all" or tag(v)[0] == k], index)
            for k in (*TASKS, "all")
        }
        joint = [r for r in rows if r["ok"] and direct[tag(r)]["ok"]]
        out["measured"][label]["all"]["same_as_pi"] = {
            "n": len(joint),
            "median_stable_ratio": round(
                median(r["elapsed_ms"] / direct[tag(r)]["elapsed_ms"] for r in joint), 6
            ),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path(__file__).with_name("astra_public.json")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--extra", action="store_true")
    a = p.parse_args()
    meta = read(a.source)
    check(meta)
    if a.root:
        rows = load_local(a.root, meta, a.extra)
        measure(meta, rows)
        save(a.path, rows)
    else:
        print(
            json.dumps(
                measure(meta, get(a.path)), indent=2, sort_keys=True, allow_nan=False
            )
        )
