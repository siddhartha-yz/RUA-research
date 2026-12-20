"""Paired replay experiments for in-flight updates. All comparisons here use ticks."""

import argparse
import json
from pathlib import Path

import numpy as np
from amend_records import keys
from amend_stats import choice, cluster_series, interval, key, matched
from report import get, q
from scene import frozen

from extract import checked, read, save

MODES = ("identical", "flip", "coast", "defer", "instant", "correct", "wait")


def collect(root, source, folder, rows, modes=None, *, log_mode="role", clocks=None):
    if modes is None:
        modes = (*MODES, "mean") if (root / folder / "mean").is_dir() else MODES
    output = {m: [] for m in modes}
    if "mean" in modes:
        from motor_map import Latent

        avg = Latent(root / "depth/temporal.npz", factor=True)
        assert avg.temporal_site
    for x in rows:
        f = keys(x, log_mode)
        with np.load((root / source / f).with_suffix(".npz")) as live:
            state, u = live["states"], live["actions"]
            assert frozen(u)[:16] == x["actions"]
        for mode in modes:
            file = Path(folder) / mode / f
            other = next(
                b for b in rows if key(x)[:-1] == key(b)[:-1] and x["pair"] != b["pair"]
            )
            if mode == "flip" and ("choice" not in x or "choice" not in other):
                assert not (root / file).with_suffix(".json").exists()
                continue
            if mode == "exchange" and (
                "choice" not in x or "choice" not in clocks[key(x)]
            ):
                assert not (root / file).with_suffix(".json").exists()
                continue
            r = read((root / file).with_suffix(".json"))
            assert r["method"] == mode and r["other"] == other["goal"]
            original = x.get("choice_at", 240)
            if mode in ("exchange", "delay"):
                assigned = (
                    clocks[key(x)]["choice_at"]
                    if mode == "exchange"
                    else min(240, original + 20)
                )
                assert (
                    r["original_cut"] == original
                    and r["assigned_cut"] == r["cut"] == assigned
                )
            else:
                assert r["cut"] == original
            assert all(
                r[k] == x[k]
                for k in (
                    "goal",
                    "layout",
                    "case",
                    "family",
                    "was",
                    "pair",
                    "when",
                    "change",
                )
            )
            sa = read((root / "audit" / file).with_suffix(".json"))
            assert (
                sa["verified"]
                and sa["steps"] == r["steps"]
                and sa["goal"] == r["goal"]
                and sa["success"] == r["success"]
            )
            z, d = checked(root / file, r)
            assert (d["init"], d["reset"]) == (x["init"], x["reset"])
            end = {
                "wait": 0,
                "flip": r["cut"],
                "correct": min(x["steps"], r["cut"]),
                "mean": min(x["steps"], r["cut"]),
                "identical": x["steps"],
            }.get(mode, x["when"])
            if mode in ("exchange", "delay"):
                end = min(x["steps"], original, r["cut"])
            with z:
                new = z["actions"]
                s = z["states"]
                b = z["checks"]
                assert (
                    r["common"] == end and frozen(state[: end + 1])[:16] == r["prefix"]
                )
                np.testing.assert_array_equal(state[: end + 1], s[: end + 1])
                np.testing.assert_array_equal(u[:end], new[:end])
                n = min(len(u), len(new))
                where = np.flatnonzero(np.any(u[:n] != new[:n], axis=1))
                change = int(where[0]) if where.size else (n if len(new) > n else None)
                assert change == r["changed"]
                if mode == "identical":
                    assert change is None and len(new) == len(u)
                assert (r["other"] in d["wrong"]) == r["opposite"]
                d.update(
                    {
                        k: r[k]
                        for k in (
                            "when",
                            "layout",
                            "change",
                            "pair",
                            "family",
                            "was",
                            "other",
                            "opposite",
                            "cut",
                            "common",
                            "changed",
                            "prefix",
                            "view_changes",
                        )
                    }
                )
                d.update(
                    old=x["old"],
                    image=x["image"],
                    held=sa["still"],
                    final=sa["last"],
                    wrong_lift=bool(b[:, 2 + int(d["goal"] < 3)].any()),
                    direct=x["ok"],
                    had_final="choice" in x,
                    read_right=choice(x),
                    both_read=choice(x) and choice(other),
                    donor=other.get("choice"),
                    readout=x.get("choice"),
                    sent_early="item" in x,
                )
                if mode in ("exchange", "delay"):
                    d["original_cut"] = original
            if mode == "mean":
                if "choice" in x:
                    stem = root / source / f
                    signals = read(stem.with_suffix(".json"))["signals"]
                    j = next(
                        i
                        for i, v in enumerate(signals)
                        if v["active"] and v["stage"] == "dest"
                    )
                    with np.load(stem.with_suffix(".npz")) as data:
                        v, _ = avg("dest", data["activations"][j])
                    np.testing.assert_allclose(
                        v, r["mean_value"], atol=0.0002, rtol=0.0002
                    )
                    d["changed_choice"] = int(np.argmax(v[2:]))
                else:
                    assert r["mean_value"] is None and r["changed"] is None
            output[mode].append(d)
    return output


def summary(rows):
    pairs = matched(rows)
    return {
        "n": len(rows),
        "pairs": len(pairs),
        "both": sum(a["ok"] and b["ok"] for a, b in pairs),
        "passes": sum(x["ok"] for x in rows),
        "other": sum(x["opposite"] for x in rows),
        "both_other": sum(a["opposite"] and b["opposite"] for a, b in pairs),
        "wrong_lift": sum(x["wrong_lift"] for x in rows),
        "command_change": sum(x["changed"] is not None for x in rows),
        "views_replaced": sum(len(x["view_changes"]) for x in rows),
        "trials_replaced": sum(bool(x["view_changes"]) for x in rows),
        "wrong_released": sum(bool(x["wrong"]) for x in rows),
        "still": sum(x["ok"] and x["held"] == 50 for x in rows),
        "success_s": q(x["steps"] / 20 for x in rows if x["ok"]),
        "charged_s": round(
            sum(x["steps"] if x["ok"] else 240 for x in rows) / 20 / len(rows), 5
        ),
        "read_right": sum(x["read_right"] for x in rows),
        "live_matches": sum(x["direct"] == x["ok"] for x in rows),
    }


def stats(data):
    xs = data["replays"]
    ref = {key(x): x for x in xs["identical"]}
    out = {}
    assert set(xs) in (set(MODES), set(MODES) | {"mean"})
    for mode, v in xs.items():
        assert len(set(map(key, v))) == len(v)
        if mode == "flip":
            assert set(map(key, v)) == {
                key(x)
                for a, b in matched(xs["identical"])
                if a["had_final"] and b["had_final"]
                for x in (a, b)
            }
        else:
            assert set(map(key, v)) == set(ref)
        if not v:
            out[mode] = {"all": {"n": 0}}
            continue
        for x in v:
            orig = ref[key(x)]
            for k in (
                "goal",
                "init",
                "other",
                "cut",
                "old",
                "was",
                "change",
                "both_read",
                "readout",
                "donor",
            ):
                assert x[k] == orig[k]
            if mode == "identical":
                assert x["changed"] is None
            if mode in ("flip", "correct", "mean") and x["changed"] is not None:
                assert x["changed"] >= min(x["cut"], orig["steps"])
        summaries = {}
        groups = {
            "all": v,
            "switch": [x for x in v if x["change"]],
            "keep": [x for x in v if not x["change"]],
            "early": [x for x in v if x["sent_early"]],
            "right": [x for x in v if x["read_right"]],
            "both_read": [x for x in v if x["both_read"]],
            "choice_diff": [x for x in v if x["donor"] != x["readout"]],
        }
        for g in ("simple", "reuse", "decide"):
            groups[g] = [x for x in v if x["family"] == g]
            groups[g + "_read"] = [x for x in groups[g] if x["both_read"]]
        for label, rows in groups.items():
            if not rows:
                continue
            orig = [ref[key(x)] for x in rows]
            s = summary(rows)
            if mode == "mean":
                s["new_choices"] = sum(
                    x.get("changed_choice") == x["goal"] for x in rows
                )
            s.update(
                ref_pass=sum(x["ok"] for x in orig),
                ref_other=sum(x["opposite"] for x in orig),
                rescued=sum(
                    x["ok"] and not o["ok"] for x, o in zip(rows, orig, strict=True)
                ),
                lost=sum(
                    not x["ok"] and o["ok"] for x, o in zip(rows, orig, strict=True)
                ),
                paired_n=sum(
                    x["ok"] and o["ok"] for x, o in zip(rows, orig, strict=True)
                ),
                seconds=q(
                    (x["steps"] - o["steps"]) / 20
                    for x, o in zip(rows, orig, strict=True)
                    if x["ok"] and o["ok"]
                ),
            )
            if label in ("all", "switch", "keep") and len(v) == len(ref):
                for name, fn in (
                    ("delta", lambda x: x["ok"]),
                    ("cost", lambda x: x["steps"] / 20 if x["ok"] else 12.0),
                    ("wrong", lambda x: x["wrong_lift"]),
                ):
                    s[name] = interval(
                        cluster_series(rows, fn) - cluster_series(orig, fn)
                    )
            summaries[label] = s
        out[mode] = summaries
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--records", type=Path)
    a = p.parse_args()
    if a.root is not None:
        h = get(a.records)
        source, folder = (
            ("upj1", "jX1") if h["split"] == "dev" else ("change_role", "roleX")
        )
        replay = collect(a.root, source, folder, h["runs"]["role"])
        data = {"split": h["split"], "replays": replay}
        stats(data)
        save(a.output, data)
    else:
        print(
            json.dumps(stats(get(a.output)), indent=1, sort_keys=True, allow_nan=False)
        )
