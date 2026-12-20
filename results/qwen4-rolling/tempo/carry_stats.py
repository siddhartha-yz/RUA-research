"""Audit the timing, semantic predictions, and counterfactuals for the delivery tasks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import counter
import numpy as np
from bills import make
from report import get, key, q, resample, summarize

from extract import export, read, save, summary

DEV = {
    "v16play": "no_menu/v16",
    "devraw16": "no_menu/v16",
    "deepplay": "depth/deep16",
    "hsmooth": "depth/smooth",
    "lsmooth": "no_menu/smooth",
}
FX = {"v16play": "v16fx", "devraw16": "rawcheck", "hsmooth": "hfxsmooth"}


def replay_set(root, src, folder):
    bag = counter.extract(root / folder)
    validate = any(r["method"] == "identical" for r in bag)
    if validate:
        counter.validate(bag)
    else:
        assert all(v["method"] == "replace" for v in bag)
    for r in bag:
        tail = Path(r["family"]) / f"{r['case']:03d}" / str(r["pair"])
        f = Path(folder) / r["method"] / tail
        a = read(root / "audit" / f.with_suffix(".json"))
        r["replay"] = a["verified"]
        r["after"] = a["last"]
        assert (
            r["replay"]
            and a["steps"] == r["steps"]
            and a["success"] == r["success"]
            and a["goal"] == r["request"]
        )
        if r["method"] == "identical":
            with (
                np.load(root / f.with_suffix(".npz")) as z,
                np.load(root / src / "parallel" / tail.with_suffix(".npz")) as orig,
            ):
                for name in ("actions", "states", "checks"):
                    np.testing.assert_array_equal(z[name], orig[name])
    return bag


def source(root, spec):
    group = {}
    meta = {}
    for name, head in spec.items():
        f = head + ".npz" if head else "read1.npz"
        group.update(export(root, [name], f, True))
        if not head:
            continue
        with np.load(root / f) as z:
            meta[name] = {k: z[k].item() for k in z.files if not z[k].ndim}
        for r in group[name]:
            assert r["replay"] and r["project"] == "hidden" and r["clear"]
            path = (
                root
                / name
                / r["kind"]
                / r["family"]
                / f"{r['case']:03d}"
                / str(r["pair"])
            )
            raw = read(path.with_suffix(".json"))
            assert raw["read_at"] == 16
            if "pick" in r:
                gap = abs(r["pick_margin"])
                if abs(gap - r["minimum"]) > 0.000001 and r["pick_tick"] < r["steps"]:
                    assert r["picked_live"] == (
                        r["kind"] == "parallel" and gap >= r["minimum"]
                    )
            if "choice" in r:
                with np.load(path.with_suffix(".npz")) as z:
                    h = z["activations"]
                    w = 2048 if r["base"] == "qwen4" else 4096
                    assert h.shape == (
                        len(raw["signals"]),
                        w * (1 + (r["history"] > 1)),
                    )
                    if r["history"] > 1 and "pick" in r and "released_at" not in r:
                        np.testing.assert_array_equal(h[0, :w], h[0, w:])
                    if r["choice_live"]:
                        j = next(
                            i
                            for i, v in enumerate(raw["signals"])
                            if v["stage"] == "dest"
                        )
                        t = z["trace"][:, 0]
                        k = np.flatnonzero(
                            (np.arange(len(t)) >= r["answer_tick"]) & (t >= 0)
                        )
                        if len(k):
                            assert (z["calls"][t[k], 2] == j).all()
                            r["remapped_in"] = int(k[0] - r["answer_tick"])
    return group, meta


def semantic(rows):
    sent = [v for v in rows if v.get("picked_live")]
    ready = [v for v in rows if v.get("choice_live")]
    stable = [v for v in rows if v["ok"]]
    return {
        "n": len(rows),
        "picked": len(sent),
        "right_early": sum(v["pick"] == int(v["goal"] >= 3) for v in sent),
        "decided": len(ready),
        "decided_right": sum(v["choice"] == v["goal"] for v in ready),
        "finished_right": sum(
            v.get("choice_live") and v["choice"] == v["goal"] or False for v in stable
        ),
        "place_named": sum(
            v["place_monitor"] == (2 if v["goal"] == 4 else v["goal"]) for v in rows
        ),
        "accepted_ms": q(v["accepted_ms"] for v in ready),
        "accepted_p95_ms": q((v["accepted_ms"] for v in ready), 0.95),
        "right_when_still": sum(
            not v.get("picked_live") and v["choice"] == v["goal"] for v in ready
        ),
        "early_ms": q(v["pick_ms"] for v in sent),
        "right_early_wrong_end": sum(
            v.get("picked_live", False)
            and v["pick"] == int(v["goal"] >= 3)
            and v["choice"] != v["goal"]
            for v in ready
        ),
        "end_overrides_early": sum(
            v.get("picked_live", False) and v["pick"] != int(v["choice"] >= 3)
            for v in ready
        ),
        "rescued": sum(
            v.get("picked_live", False)
            and v["pick"] != int(v["goal"] >= 3)
            and v["choice"] == v["goal"]
            and v["ok"]
            for v in ready
        ),
        "first_after_one_tick": sum(v.get("remapped_in") == 1 for v in ready),
        "no_later_motor": sum("remapped_in" not in v for v in ready),
        "brief": sum(v["thinking"] < 16 for v in rows),
    }


def by_kind(data, split):
    cues = {key(a): a for a in make(split)}
    same = {}
    table = defaultdict(list)
    for name, rows in data["runs"].items():
        for row in rows:
            target = cues[key(row)]
            assert (
                row["goal"] == target["goal"]
                and row["split"] == split
                and row["replay"]
            )
            item = (row["reset"], row["init"], row["initial_view"])
            assert same.setdefault(key(row)[:2], item) == item
            table[name + "/" + row["kind"]].append(row)
    assert len(set(same.values())) == 40
    for rows in table.values():
        assert len(rows) == 80 and {key(v) for v in rows} == set(cues)
    return table


def pack(root, split="dev", spec=None, fx=None):
    assert spec or split == "dev"
    spec = spec or DEV
    trials, info = source(root, spec)
    act = {"combined": summary(root / "combined/fit.json")}
    if set(spec) & {"devraw16", "billraw"}:
        cfg = read(root / "verifiedraw/fit.json")
        act["verifiedraw"] = {
            **summary(root / "verifiedraw/fit.json"),
            **{
                k: cfg[k]
                for k in ("language_width", "language_rows", "style", "pickup")
            },
        }
    actions = {
        s: replay_set(root, s, f) for s, f in (fx if fx is not None else FX).items()
    }
    controls = {}
    if "v16play" in spec:
        controls["toRaw"] = replay_set(root, "v16play", "toRaw")
    result = {
        "split": split,
        "runs": trials,
        "linear": info,
        "training": act,
        "interventions": actions,
        "extra": controls,
    }
    by_kind(result, split)
    return result


def controlled(rows, original, partial=False):
    if not partial:
        counter.validate(rows)
    orig = {key(r): r for r in original}
    stats = {}
    for r in rows:
        assert r["replay"]
        x = orig[key(r)]
        assert r["request"] == x["goal"]
        assert r["choice"] == (x["choice"] if x.get("choice_live") else -1)
        assert r["arrival"] == (x["answer_tick"] if x.get("choice_live") else 240)
        if r["method"] == "identical":
            assert r["steps"] == x["steps"] and r["success"] == x["ok"]
        if r["method"] in ("flip", "mute"):
            assert r["arrival"] == r["same_steps"]
    for fam in ["all", "quote", "dispatch"]:
        bag = [r for r in rows if fam == "all" or r["family"] == fam]
        stats[fam] = {}
        for name, sub in counter.summarize(bag).items():
            chosen = [r for r in bag if r["method"] == name]
            del sub["steps_on_success"]

            def pseudo(r):
                return {
                    "family": r["family"],
                    "case": r["case"],
                    "pair": r["pair"],
                    "ok": r["success"],
                    "elapsed_ms": r["steps"] * 50,
                    "deadline": 12000,
                }

            sub["next_tick"] = sum(v["changed"] == v["arrival"] + 1 for v in chosen)
            sub["seconds_simulated"] = q(
                v["steps"] / 20 for v in chosen if v["success"]
            )
            if name in ("identical", "force", "defer", "replace"):
                listed = [pseudo(v) for v in chosen]
                cmp = [
                    dict(orig[key(r)], elapsed_ms=orig[key(r)]["steps"] * 50)
                    for r in chosen
                ]
                sub["charged_simulated"] = round(
                    sum(r["steps"] if r["success"] else 240 for r in chosen)
                    / (20 * len(chosen)),
                    4,
                )
                sub["pairs_both"] = sum(
                    a["ok"] and b["ok"]
                    for a, b in zip(listed[::2], listed[1::2], strict=True)
                )
                if name != "identical":
                    sub["versus_recorded"] = resample(listed, cmp)
            stats[fam][name] = sub
    return stats


def score(data, baseline, primary):
    table = by_kind(data, data["split"])
    result = summarize(
        data,
        baseline,
        [primary + "," + name for name in sorted(table) if name != primary],
    )
    result["meaning"] = {}
    result["paired"] = {}
    for name, rows in table.items():
        for fam in ("all", "quote", "dispatch"):
            vals = [v for v in rows if fam == "all" or v["family"] == fam]
            tag = name + ("" if fam == "all" else "/" + fam)
            if "project" in vals[0]:
                result["meaning"][tag] = semantic(vals)
            if name != primary and fam != "all":
                result["paired"][tag] = resample(
                    [v for v in table[primary] if v["family"] == fam], vals
                )
    result["interventions"] = {
        s: controlled(rows, table[s + "/parallel"])
        for s, rows in data["interventions"].items()
    }
    for n, rows in data["extra"].items():
        result["interventions"][n] = controlled(rows, table["v16play/parallel"], True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--small", action="store_true")
    a = p.parse_args()
    if a.root:
        d = pack(
            a.root,
            spec={"v16play": DEV["v16play"]} if a.small else None,
            fx={"v16play": "v16fx"} if a.small else None,
        )
        save(a.path, d)
    else:
        print(
            json.dumps(
                score(get(a.path), "v16play/parallel", "v16play/parallel"),
                allow_nan=False,
                sort_keys=True,
                indent=2,
            )
        )
