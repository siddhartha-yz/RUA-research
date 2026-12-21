"""Export same-picture interventions. Summarize the fixed-time simulations separately."""

import argparse
import json
from pathlib import Path

import numpy as np
from pulse_stats import indexed, site
from report import get
from scene import frozen

from extract import checked, read, save

LEVELS = ("same", "other", "shuffle", "counter")


def collect(folder, src, physical, probes, tick, levels=LEVELS):
    rows = get(physical)["carry"]
    by_case = indexed(rows)
    d = {(v["layout"], v["pair"], v["mode"]): v for v in get(probes)}
    assert len(d) == len(levels) * len(rows)
    pack = []
    for r in rows:
        i, k, n = r["case"], r["pair"], r["steps"]
        path = Path(r["family"]) / f"{i:03d}" / str(k)
        base = src / path
        actual = r.get("choice_at", n)
        g = r["goal"]
        w = by_case[r["layout"]][k ^ 2]["goal"]
        assert g != w and min(actual, tick) >= 40
        assert r["views"] == d[r["layout"], k, "same"]["photos"]
        with np.load(base.with_suffix(".npz")) as f:
            u, s = f["actions"], f["states"]
        assert len(u) == n and r["actions"] == frozen(u)[:16]
        physical_cut = None
        for label in ("identical", *levels):
            loc = folder / path / label
            trial = read(loc.with_suffix(".json"))
            audit = read(Path("audit") / loc.with_suffix(".json"))
            assert audit["verified"] and all(
                audit[t] == trial[t]
                for t in ("success", "steps", "goal", "windows", "tint", "colors")
            )
            assert trial["method"] == label and trial["at"] == tick
            assert all(
                trial[t] == r[t] for t in ("layout", "family", "pair", "case", "goal")
            )
            original = label == "identical"
            same = n if original else min(actual, tick)
            assert same == trial["common"]
            z, flags = checked(loc, trial)
            with z:
                a, b = z["actions"], z["states"]
                np.testing.assert_array_equal(a[:same], u[:same])
                np.testing.assert_array_equal(b[: same + 1], s[: same + 1])
                assert trial["prefix"] == frozen(b[: same + 1])[:16]
                assert flags["reset"] == r["reset"] and flags["init"] == r["init"]
                if original:
                    assert (
                        trial["cut"] == n
                        and len(a) == n
                        and audit["still"] == r["held"]
                    )
                    assert flags["actions"] == r["actions"]
                    continue
                assert trial["alternate"] == w and trial["cut"] == tick
                assert trial["opposite"] == (trial["stable"][w] > 0)
                assert len(a) > tick and not (trial["opposite"] and flags["ok"])
                if physical_cut is None:
                    physical_cut = (a[:tick], b[: tick + 1])
                np.testing.assert_array_equal(a[:tick], physical_cut[0])
                np.testing.assert_array_equal(b[: tick + 1], physical_cut[1])
                x = d[r["layout"], k, label]
                assert trial["message"] == x["state"]
                chosen = (
                    None
                    if trial["input"] is None
                    else int(np.argmax(trial["input"][2:]))
                )
                assert x["pred"] == chosen
                assert all(
                    x[t] == r[t] for t in ("layout", "family", "pair", "case", "goal")
                )
                assert x["photos"] == r["views"] and not x["pilot"]
                pack.append(
                    dict(
                        **flags,
                        layout=r["layout"],
                        pair=k,
                        mode=label,
                        original=r["actions"],
                        same=same,
                        at=tick,
                        pre_pose=frozen(b[: tick + 1])[:16],
                        pre_action=frozen(a[:tick])[:16],
                        restored=trial["restored"],
                        correct_other=trial["opposite"],
                        other=w,
                        held=audit["still"],
                        reply=x["first"],
                        pick=r.get("pick"),
                        early=r.get("started"),
                        signal=x["state"],
                        choice=chosen,
                        condition=r["family"],
                        prompt=x["prompt"],
                        retained=x["common"],
                        changes=x["prefix_changes"],
                        site_names=x["source"]["n_sites"],
                    )
                )
    assert len(list(folder.rglob("*.json"))) == len(rows) * 5
    return pack


def evalset(rows):
    z = {m: indexed([x for x in rows if x["mode"] == m]) for m in LEVELS}
    n = len(z["same"])
    assert all(len(h) == n for h in z.values()) and n * 32 == len(rows)
    by = [[z[m][i][j] for i in sorted(z[m]) for j in range(8)] for m in LEVELS]
    for t in zip(*by, strict=True):
        assert all(
            len({x[f] for x in t}) == 1
            for f in (
                "layout",
                "pair",
                "goal",
                "reset",
                "original",
                "other",
                "pre_pose",
                "pre_action",
                "at",
                "retained",
                "prompt",
            )
        )
        assert t[0]["changes"] == 0
        for x in t:
            assert x["other"] == z[x["mode"]][x["layout"]][x["pair"] ^ 2]["goal"]
            assert (
                x["goal"] != x["other"]
                and len({(x["goal"] >= 3), (x["other"] >= 3)}) == 1
            )
    out = {"layouts": n, "n": 8 * n, "at": rows[0]["at"], "modes": {}}
    assert len({x["at"] for x in rows}) == 1
    for m, stage in zip(LEVELS, by, strict=True):
        out["modes"][m] = {
            "answers": sum(x["signal"] is not None for x in stage),
            "ok": sum(x["ok"] for x in stage),
            "held": sum(x["ok"] and x["held"] == 50 for x in stage),
            "other": sum(x["correct_other"] for x in stage),
            "same_prefix": sum(not x["changes"] for x in stage),
            "restored": sum(len(x["restored"]) for x in stage),
            "site_words": sum(x["site_names"] > 0 for x in stage),
        }
    sel = np.random.default_rng(7101644).integers(n, size=(10000, n))

    def impact(a):
        v = np.asarray(a).reshape(n, 8).mean(1) * 100
        return {
            "pp": round(float(v.mean()), 5),
            "ci": np.quantile(v[sel].mean(1), [0.025, 0.975]).round(5).tolist()
            if n >= 4
            else None,
        }

    for name, attr in [
        ("goal", lambda x: x["ok"]),
        ("opposite", lambda x: x["correct_other"]),
        ("right", lambda x: x["choice"] == x["goal"]),
        ("word", lambda x: x["reply"] == site(x["goal"])),
        ("strict", lambda x: x["ok"] and x["held"] == 50),
        ("complete", lambda x: x["signal"] is not None),
    ]:
        s, o, p, c = [np.array([int(attr(x)) for x in a]) for a in by]
        out[name] = {
            "contrast": impact(0.5 * (s - o + p - c)),
            "own": impact(s - o),
            "reordered": impact(p - c),
            "placebo": impact(s - p),
        }
    for j, k in ((0, 1), (2, 3), (0, 2), (1, 3)):
        pairs = list(zip(by[j], by[k], strict=True))
        out[LEVELS[j] + "_" + LEVELS[k]] = {
            "both": sum(
                x["choice"] is not None and y["choice"] is not None for x, y in pairs
            ),
            "new": sum(x["ok"] and not y["ok"] for x, y in pairs),
            "lost": sum(y["ok"] and not x["ok"] for x, y in pairs),
            "switched": sum(x["ok"] and y["correct_other"] for x, y in pairs),
            "back": sum(y["ok"] and x["correct_other"] for x, y in pairs),
            "unchanged_actions": sum(x["actions"] == y["actions"] for x, y in pairs),
            "changed_readout": sum(x["choice"] != y["choice"] for x, y in pairs),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    for key in ("source", "folder", "live", "probe"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--at", type=int, default=80)
    a = p.parse_args()
    if a.folder:
        save(a.out, collect(a.folder, a.source, a.live, a.probe, a.at))
    data = get(a.out)
    out = {"all": evalset(data)}
    for case in ("fee", "race", "bowl", "bottle"):
        v = [
            x
            for x in data
            if x["condition"] == case or ("bowl" if x["goal"] < 3 else "bottle") == case
        ]
        if v:
            out[case] = evalset(v)
    print(json.dumps(out, sort_keys=True, indent=1, allow_nan=False))
