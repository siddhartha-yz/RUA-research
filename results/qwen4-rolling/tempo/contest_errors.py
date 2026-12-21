"""What actually goes wrong when a pickup is issued before the whole instruction is resolved?

All counts come from the original 192 paired runs. This is an exploratory
conditional analysis. Conditioning on an incorrect pickup filters on outputs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from contest_stats import item, verify
from pulse_stats import paid, right, site
from report import get, q


def counts(rows):
    actual = [x for x in rows if x.get("started") is not None]
    bad = [x for x in actual if item(x) != x["pick"]]
    recovered = [x for x in bad if right(x)]
    after = [x for x in bad if x["pick_phase"] == 1]
    all_after = [x for x in actual if x["pick_phase"] == 1]
    sure = [x for x in all_after if x["probes"][-1][1] >= 16]
    wrong = [x for x in sure if item(x) != x["pick"]]
    return {
        "n": len(rows),
        "early_used": len(actual),
        "wrong": len(bad),
        "any_wrong_lift": sum(x["wrong_lift"] for x in rows),
        "wrong_then_wrong_lift": sum(x["wrong_lift"] for x in bad),
        "wrong_then_success": sum(x["ok"] for x in bad),
        "correct_then_success": sum(x["ok"] for x in actual if item(x) == x["pick"]),
        "wrong_after": len(after),
        "after": len(all_after),
        "after_only": len(sure),
        "wrong_after_only": len(wrong),
        "wrong_wait_token": q(x["probes"][-1][1] for x in after),
        "wrong_wait_ms": q(x["proposal_time"] - x["samples"][1] for x in after),
        "wrong_then_correct": len(recovered),
        "rescued": sum(x["ok"] for x in recovered),
        "wrong_then_correct_and_wrong_lift": sum(x["wrong_lift"] for x in recovered),
        "corrected_s": q((x["received"] - x["started"]) * 0.001 for x in recovered),
        "spoken_4": sum(r["opening"] == site(r["goal"]) for r in rows),
        "recognized_4": sum(r["opening"] != -1 for r in rows),
    }


def delay(rows):
    c = {}
    for a, b in ((0, 16), (16, 64), (64, 128), (128, 256), (256, 10**6)):
        sub = [
            x
            for x in rows
            if x.get("started") is not None
            and x["pick_phase"] == 1
            and a <= x["probes"][-1][1] < b
        ]
        c[f"{a}-{b}"] = counts(sub)
    return c


def compare(rows, other):
    assert all(
        (x["init"], x["question"], x["pair"]) == (z["init"], z["question"], z["pair"])
        for x, z in zip(rows, other, strict=True)
    )
    rng = np.random.default_rng(710389)

    def paired(mask):
        keep = [
            i for i, (x, z) in enumerate(zip(rows, other, strict=True)) if mask(x, z)
        ]
        g = sorted({rows[i]["layout"] for i in keep})
        r = np.zeros((len(g), 2, 5))
        for i in keep:
            for j, v in enumerate([rows[i], other[i]]):
                r[g.index(v["layout"]), j] += np.array(
                    [
                        1,
                        v["ok"],
                        v["ok"] and v["elapsed"] <= 10000,
                        v["wrong_lift"],
                        paid(v),
                    ]
                )
        z = r[rng.integers(len(g), size=(10000, len(g)))].sum(1)
        out = {}
        for k, key in enumerate(["complete", "by_10s", "wrong_lift", "paid"], 1):
            sample = (z[:, 0, k] - z[:, 1, k]) / z[:, 0, 0]
            out[key] = {
                "totals": np.round(r[:, :, k].sum(0), 4).tolist(),
                "ci": np.percentile(sample, [2.5, 97.5]).round(5).tolist(),
            }
        return dict(n=len(keep), **out)

    return {
        "all": paired(lambda a, b: True),
        "exclude_stalls": paired(
            lambda a, b: (
                max(
                    a["worst"],
                    b["worst"],
                    a["elapsed"] - 50 * a["steps"],
                    b["elapsed"] - 50 * b["steps"],
                    a["turns"][0]["first"],
                    b["turns"][0]["first"],
                )
                <= 1000
            )
        ),
    }


def analyze(data):
    rows = data["early"]
    for name in ("early", "wait", "locked"):
        verify(data[name])
    for x in rows:
        if x.get("started") is not None:
            j, p, stamp, *_ = x["probes"][-1]
            assert (j, stamp) == (x["pick_phase"], x["proposal_time"])
            assert p > 0 and x["turns"][j]["first"] <= stamp <= x["started"]
            if j == 1:
                assert x["samples"][1] < stamp
    return {
        "groups": {
            key: counts([x for x in rows if cut(x)])
            for key, cut in (
                ("all", lambda x: True),
                ("image_pick", lambda x: x["pair"] >= 4),
                ("text_pick", lambda x: x["pair"] < 4),
            )
        },
        "second_view_tokens": delay(rows),
        "paired": compare(rows, data["wait"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    print(
        json.dumps(
            analyze(get(p.parse_args().file)), sort_keys=True, indent=1, allow_nan=False
        )
    )
