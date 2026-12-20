"""Subsequent decoding, repeated early readings and no-thinking controls.

Never reselect the preregistered primary run. Composition with the archive
for the earlier study is by matching physical starts, not by row numbers.
"""

import argparse
import json
from pathlib import Path

from bill_suite import detail
from bills import make
from carry_stats import by_kind, pack, semantic
from mixed import motor_traces
from report import get, key, metrics, q, resample
from series import lasting

from extract import save

HEADS = {
    "test": {
        "billmtp": "depth/smooth",
        "billroller": "depth/gate7",
        "billroll": "depth/gate7",
        "offq2": "offq/off",
        "offora2": "offora/off",
    },
    "dev": {"mtpsmooth": "depth/smooth", "rollplay": "depth/gate7"},
}
EXISTING = {"test": ("billhigh", "billlow", "billpi", "billora"), "dev": ("hsmooth",)}
PAIRS = [
    ("billmtp/parallel", "billhigh/parallel"),
    ("billmtp/wait", "billhigh/wait"),
    ("billmtp/parallel", "billmtp/wait"),
    ("billroll/parallel", "billhigh/parallel"),
    ("billroller/parallel", "billmtp/parallel"),
    ("billroller/parallel", "billpi/direct-skip"),
    ("billroller/parallel", "billhigh/parallel"),
    ("offq2/off", "billlow/off"),
    ("offq2/short", "billlow/short"),
    ("offora2/off", "billora/off"),
    ("billhigh/wait", "offq2/off"),
    ("billmtp/wait", "offq2/off"),
    ("billora/parallel", "offora2/off"),
    ("rollplay/parallel", "hsmooth/parallel"),
    ("mtpsmooth/parallel", "hsmooth/parallel"),
]


def collect(root, split, skip):
    spec = {
        k: v for k, v in HEADS[split].items() if not skip or not k.startswith("off")
    }
    d = pack(root, split, spec, {})
    for name, rows in d["runs"].items():
        mode = (
            {"off", "short"}
            if name.startswith("off")
            else {"wait", "parallel"}
            if name == "billmtp"
            else {"parallel"}
        )
        assert {r["kind"] for r in rows} == mode
        for r in rows:
            assert (
                r["factor"]
                and r["template"] == "verify"
                and r["clear"]
                and not r["raw"]
            )
            assert r["deadline"] == 12000 and r["base"] == (
                "ora" if name == "offora2" else "qwen4"
            )
            assert r["effort"] == ("off" if name.startswith("off") else "high")
            assert r["history"] == (1 if name.startswith("off") else 16)
            gate = spec[name].endswith("gate7")
            assert r["minimum"] == (0 if gate else 0.5)
            if gate:
                assert (
                    r["released_at"] == 16
                    or r["released_at"] < 0
                    or r["released_at"] >= 40
                )
        motor_traces(root / name, rows)
        lasting(root, d["runs"], [name])
    return d


def check_rows(rows):
    assert len(rows) == 8
    for r in rows:
        assert sum(r["block_lengths"]) == r["packets"]
        assert sum(i * k for i, k in enumerate(r["block_lengths"])) == r["n"]
        assert 0 < r["answer_slot"] <= r["n"]
    return {
        "total": sum(r["n"] for r in rows),
        "same": sum(r["same_max"] for r in rows),
        "near": sum(r["within_point25"] for r in rows),
        "worst": max(r["worst_logit_gap"] for r in rows),
        "first": q(r["first_ms"] for r in rows),
        "rate": q(r["rate"] for r in rows),
        "choices": sum(r["at_answer"] == 0 for r in rows),
    }


def measure(d, folder):
    result = {}
    for split in ("dev", "test"):
        new = d[split]
        old = get(
            folder
            / ("bill_dev_runs.json.gz" if split == "dev" else "bill_runs.json.gz")
        )
        assert new["training"]["combined"] == old["training"]["combined"]
        runs = {**{k: old["runs"][k] for k in EXISTING[split]}, **new["runs"]}
        groups = by_kind({"runs": runs}, split)
        ref = {
            key(v): v
            for v in groups[
                "hsmooth/parallel" if split == "dev" else "billpi/direct-skip"
            ]
        }
        qs = {key(r): r for r in make(split)}
        res = {"metrics": {}, "interval": {}}
        result[split] = res
        for kind in ["all", "quote", "dispatch"]:
            part = {
                name: [r for r in g if kind == "all" or r["family"] == kind]
                for name, g in groups.items()
            }
            for name, r in part.items():
                if name.split("/")[0] not in new["runs"]:
                    continue
                b = metrics(r, ref)
                s = semantic(r)
                recent = [
                    a
                    for a in r
                    if a.get("released_at", -1) > 16 and a.get("picked_live")
                ]
                if split == "test":
                    extra = detail(r, qs)
                    b["all50"] = extra["all50"]
                    b["stages"] = extra["stages"]
                    b["right_lift"] = extra["right_lift"]
                b["sampled_after_start"] = {
                    "n": len(recent),
                    "correct": sum(v["pick"] == (v["goal"] >= 3) for v in recent),
                    "passed": sum(v["ok"] for v in recent),
                    "lead_ms": q(
                        v["answer_ms"] - v["pick_ms"]
                        for v in recent
                        if v.get("choice_live")
                    ),
                }
                b["semantic"] = s
                res["metrics"][f"{name}/{kind}"] = b
            for a, b in PAIRS:
                if a in part and b in part:
                    res["interval"][f"{a},{b}/{kind}"] = resample(part[a], part[b])
    result["alignment"] = {k: check_rows(v) for k, v in d["alignment"].items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--skip-off", action="store_true")
    p.add_argument("--earlier", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    if a.root:
        d = {k: collect(a.root, k, a.skip_off) for k in ("dev", "test")}
        d["alignment"] = {k: get(a.root / f"{k}rows.json") for k in ("serial", "mtp")}
        save(a.archive, d)
    else:
        print(
            json.dumps(
                measure(get(a.archive), a.earlier),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
