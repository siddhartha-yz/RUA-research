"""Build the standalone, local, camera-free drill-down from the public records."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from coverage_stats import STAGES, TAGS
from coverage_stats import main as verify

VARIANTS = (*TAGS, "s2fast", "w8fast", "repairfast", "s2slow", "repairslow")
EXTRA = (
    [("roll", tag) for tag in ("only2", "s8", "only8")]
    + [
        (mode, tag)
        for mode in ("first", "block")
        for tag in ("s2", "only2", "s8", "only8")
    ]
    + [("refresh", tag) for tag in ("samepic", "rendered")]
    + [("route", "fullview")]
)
REACH = ("drop", "xyz", "other", "reach")
CARRY = (
    "s2",
    "onset",
    "repair",
    "later",
    "s2target",
    "s2old",
    "repairtarget",
    "repairold",
)
MODELS = ("s2", "w8", "repair")
PARTS = ("all", "arm", "xyz", "rot", "grip")


def trial(r):
    x = r["go"]
    return [
        x["first"]["outcome"],
        x["contact_ms"][0],
        x["contact_off_floor_ms"][0],
        int(x["success"]),
        int(r["stay"]["success"]),
        round(r["mm"], 1),
        round(x["wall_seconds"], 1),
        int(x["held_last_ms"]),
        x["switches"],
        round(x["closest_mm"], 1),
        x["gap_mm"],
        x["height_mm"],
    ]


def slim(d):
    data = []
    for r, light, carry, trace, focus, plans, reach, fresh, route in zip(
        d["cases"],
        d["lighting"]["rows"],
        d["carry"],
        d["trace"],
        d["focus"]["cases"],
        d["replan"],
        d["reach"],
        d["refresh"]["cases"],
        d["route"]["cases"],
        strict=True,
    ):
        assert light["i"] == r["i"] == carry["i"] == trace["i"]
        assert focus["i"] == r["i"] == plans["i"] == reach["i"] == fresh["i"]
        assert route["i"] == fresh["i"]
        row = {k: r[k] for k in ("i", "split", "pair")}
        row["demo"] = round(r["demo_mm"], 1)
        row["original"] = r["replay"][1]["gap_mm"]
        row["at_change"] = r["at_change_mm"]
        row["trials"] = [
            trial(r["treatment"][k] if k in TAGS else light[k]) for k in VARIANTS
        ] + [
            trial(
                focus[tag]
                if mode == "roll"
                else fresh[tag]
                if mode == "refresh"
                else route[tag]
                if mode == "route"
                else plans[tag][mode]
            )
            for mode, tag in EXTRA
        ]
        row["reach"] = []
        for part in REACH:
            obs = reach[part] if part in ("xyz", "other") else r["assisted"]["s2"][part]
            row["reach"].append(
                [
                    int(obs["contact_ms"][0] > 0),
                    int(obs["contact_off_floor_ms"][0] > 0),
                    int(obs["success"]),
                    reach["gap"][part],
                ]
            )
        row["assisted"] = []
        for k in ("s2", "repair"):
            help = []
            for stage in STAGES:
                v = r["assisted"][k][stage]
                h = v["handoff"]
                help.append(
                    [
                        v["forced"],
                        h["second_held"],
                        h["second_floor"],
                        v["success"],
                        h["self_contact"],
                        h["self_lift"],
                    ]
                )
            row["assisted"].append(help)
        row["finish"] = [
            int(
                (r["assisted"][k]["carry"] if k in r["assisted"] else carry[k])[
                    "success"
                ]
            )
            for k in CARRY
        ]
        row["replayed"] = [
            [
                [
                    int(trace[k]["hit"]),
                    int(trace[k]["raised"]),
                    int(trace[k]["success"]),
                    trace[k]["at_close_mm"],
                ]
                for k in ["label_go", *(m + "_" + part for part in PARTS)]
            ]
            for m in MODELS
        ]
        data.append(row)
    for row, grid, hints, batch in zip(
        data, d["cross"]["rows"], d["feedback"], d["batch_action"], strict=True
    ):
        assert row["i"] == grid["i"] == hints["i"] == batch["i"]
        row["batches"] = [batch["go"], batch["stay"]]
        row["grid"] = [grid["go"], grid["stay"]]
        row["one"] = [
            [hints["only8"][mode]["at_1s_mm"], int(hints["only8"][mode]["success"])]
            for mode in ("past", "pastserial", "prefix")
        ]
    for row, anc, demo in zip(
        data, d["anchor"]["rows"], d["route"]["cases"], strict=True
    ):
        assert row["i"] == anc["i"] == demo["i"]
        row["clock"] = []
        for k in ("fullview", "stop", "fixed", "seconds", "ticked"):
            q = anc[k]["go"]
            row["clock"].append(
                [
                    int(q["first"]["outcome"] == "out" and q["gap_mm"] <= 50),
                    int(q["contact_ms"][0] > 0),
                    int(q["success"]),
                    int(anc[k]["stay"]["success"]),
                    q["at_close_mm"],
                    q["hand_errors_mm"][:11],
                ]
            )
        if row["split"] == "train":
            row["assist_line"] = demo["diagnostic"]["fullview"]["path"][
                "distance_each_second_mm"
            ][:11]
    return data


def survey(d):
    lang = {(r["i"], r["variant"], r["seed"]): r for r in d["watch"]}
    rows = []
    for r in d["relocate"]:
        w = r["alternative"]
        alt = r["ask_other"]
        i = r["i"]
        s = r["seed"]
        arm = r["arm"]
        q = lang[i, w if alt else 0, s if alt else 0]
        result = [
            [v["touch_ms"], v["in"], v["first"] == "out", v["site_gap_mm"]]
            for v in (r["original"], r["swapped"], r["replayed"])
        ]
        rows.append(
            {
                "i": i,
                "w": w,
                "s": s,
                "k": int(arm == "seconds"),
                "a": int(alt),
                "r": result,
                "ask": q["asked"],
            }
        )
    assert len(rows) == 144
    keys = ("fullview", "fixed", "ticked", "seconds")
    per = []
    lookup = {
        (r["i"], r["arm"], r["seed"]): r
        for r in d["confirm"]
        if not r["variant"] and r["branch"] == "go"
    }
    for row in d["anchor"]["rows"]:
        i = row["i"]
        per.append(
            [
                i,
                [
                    [
                        int(v["success"] and v["gap_mm"] <= 50)
                        for v in (row[k]["go"], lookup[i, k, 1], lookup[i, k, 2])
                    ]
                    for k in keys
                ],
            ]
        )
    history = []
    for z in d["history"]:
        i, w, s = z["i"], z["alternative"], z["seed"]
        ref = next(
            r
            for r in d["relocate"]
            if r["i"] == i
            and r["seed"] == s
            and r["alternative"] == w
            and r["arm"] == "ticked"
            and not r["ask_other"]
        )
        cases = [ref["original"], z["return"], ref["swapped"], z["keep"]]
        history.append(
            {
                "i": i,
                "w": w,
                "s": s,
                "r": [[r["touch_ms"], r["in"], r["at_demo_close_mm"]] for r in cases],
                "sec": ref["close_ms"] / 1000,
            }
        )
    return {"runs": rows, "seeds": per, "history": history}


def main(a):
    d = json.loads(gzip.decompress(a.rows.read_bytes()))
    report = verify(d)
    assert report == json.loads(a.report.read_text())
    data = slim(d)
    for train, group in [(True, "train"), (False, "test")]:
        xs = [q for q in data if (q["split"] == "train") == train]
        for j, k in enumerate(CARRY):
            assert (
                sum(r["finish"][j] for r in xs) == report["carry"][group][k]["success"]
            )
        for i, m in enumerate(MODELS):
            for j, key in enumerate(["label_go", *(m + "_" + part for part in PARTS)]):
                ref = report["open_loop"][group][key]
                for pos, col in enumerate(("hit", "raised", "success")):
                    assert sum(r["replayed"][i][j][pos] for r in xs) == ref[col]
        for ix, part in enumerate(REACH):
            for pos, field in enumerate(("touch", "lift", "success")):
                assert (
                    sum(q["reach"][ix][pos] for q in xs)
                    == report["reach"][group][part][field]
                )
        for j, k in enumerate((*VARIANTS, *EXTRA)):
            if isinstance(k, tuple):
                mode, tag = k
                ref = (
                    report[mode][group][tag]
                    if mode in ("refresh", "route")
                    else report["replan"][group][tag][mode]
                )
                distances = ref["floor_within_20_50_100mm"]
            else:
                ref = report["online" if k in TAGS else "lighting"][group][k]
                distances = report["return"][group][k]["on_floor_within_20_50_100mm"]
            for ix, name in enumerate(
                ("first_out", "second_touch", "second_lift", "success", "maintain")
            ):
                n = sum(
                    int(
                        q["trials"][j][ix] == "out"
                        if ix == 0
                        else bool(q["trials"][j][ix])
                    )
                    for q in xs
                )
                assert n == ref[name]
            assert [
                sum(
                    q["trials"][j][0] == "out" and q["trials"][j][10] <= limit
                    for q in xs
                )
                for limit in (20, 50, 100)
            ] == distances
    value = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    assert "<" not in value and len(data) == 32
    tpl = Path(__file__).with_name("coverage_view.html.in").read_text()
    assert tpl.count("__ROWS__") == 1
    view = []
    for r, new in zip(d["swap"], d["balance"]["rows"], strict=True):
        assert (r["i"], r["slot"]) == (new["i"], new["slot"])
        v = np.vstack(
            (
                np.array(r["along_mm"]).mean((1, 2))[:, :2],
                np.array(new["along_mm"]).mean((1, 2)),
            )
        )
        ans = np.array(r["answer"])[:, 0].reshape(2, 4)
        view.append(
            {
                "i": r["i"],
                "m": r["slot"],
                "pair": r["pair"],
                "tr": r["train"],
                "used": new["used"],
                "mm": v[:, :2].round(6).tolist(),
                "gap": r["separation_mm"],
                "demo": r["expert_mm"],
                "pixels": int(np.min(r["pixels"])),
                "l": (ans > 0).sum(1).tolist(),
                "both": int((ans > 0).all(0).sum()),
            }
        )
    z = json.dumps(view, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    assert "<" not in z and tpl.count("__TURNS__") == 1
    challenge = json.dumps(
        survey(d), ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    assert "<" not in challenge and tpl.count("__CHANGE__") == 1
    a.out.write_text(
        tpl.replace("__ROWS__", value)
        .replace("__TURNS__", z)
        .replace("__CHANGE__", challenge)
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=Path, default=Path("coverage_rows.json.gz"))
    p.add_argument("--report", type=Path, default=Path("coverage_results.json"))
    p.add_argument("--out", type=Path, default=Path("coverage_view.html"))
    main(p.parse_args())
