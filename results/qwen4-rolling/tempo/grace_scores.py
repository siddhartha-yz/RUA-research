"""Account for both the original and the longer physical deadline, keeping common support."""

import argparse
import json
from pathlib import Path

import numpy as np
from amend_records import keys
from amend_stats import key
from brief_measured import effect
from report import get
from scene import frozen

from extract import checked, read, save

FOLDERS = {"plain": "change_short", "accelerated": "change_brief"}


def subset(source):
    for k, v in source.items():
        choose = {key(x) for x in v["exchange"]}
        expected = [
            {key(x) for x in records["identical"] if x["had_final"]}
            for records in source.values()
        ]
        assert choose and choose == set.intersection(*expected)
        for method in ("identical", "exchange"):
            base = [x for x in v[method] if key(x) in choose]
            assert len(base) == len(choose)
            for x in base:
                if not x["ok"]:
                    yield k, method, x


def collect(root, original):
    rows = []
    for arm, m, x in subset(original):
        rel = Path(FOLDERS[arm]) / m / keys(x, "brief")
        f = Path("briefGrace") / rel
        r = read((root / f).with_suffix(".json"))
        a = read((root / "audit" / f).with_suffix(".json"))
        assert x["steps"] == 240 and 240 < r["steps"] == a["steps"] <= 400
        assert r["method"] == m and key(r) == key(x)
        assert r["cut"] == x["cut"] < 240 and a["verified"]
        assert r["goal"] == a["goal"] == x["goal"] and a["success"] == r["success"]
        buf, d = checked(root / f, r)
        with (
            buf as z,
            np.load((root / "briefClocks" / rel).with_suffix(".npz")) as prior,
        ):
            for label, n in (("actions", 240), ("states", 241), ("checks", 240)):
                np.testing.assert_array_equal(z[label][:n], prior[label])
            assert (
                x["actions"]
                == r["original_commands"]
                == frozen(z["actions"][:240])[:16]
            )
        assert d["init"] == x["init"] and d["reset"] == x["reset"]
        rows.append(
            dict(
                d,
                arm=arm,
                method=m,
                original=x["actions"],
                layout=x["layout"],
                family=x["family"],
                pair=x["pair"],
                when=x["when"],
                still=a["still"],
            )
        )
    return rows


def score(original, rows):
    long = {(r["arm"], r["method"], key(r)): r for r in rows}
    assert len(long) == len(rows)
    assert set(long) == {(k, m, key(x)) for k, m, x in subset(original)}
    result = {}
    for k, v in original.items():
        chosen = {key(x) for x in v["exchange"]}
        original_rows = {key(x): x for x in v["identical"] if key(x) in chosen}
        by = {}
        summary = {}
        for m in ("identical", "exchange"):
            by[m] = {}
            for x in v[m]:
                if key(x) not in chosen:
                    continue
                z = x if x["ok"] else long[k, m, key(x)]
                if not x["ok"]:
                    assert z["original"] == x["actions"] and z["goal"] == x["goal"]
                by[m][key(x)] = z
            assert len(by[m]) == len(chosen)
            a = by[m].values()
            summary[m] = {
                "n": len(a),
                "by_s": {
                    s: sum(z["ok"] and z["steps"] <= s * 20 for z in a)
                    for s in (8, 10, 12, 13, 14, 15, 16, 18, 20)
                },
                "cost20": round(
                    sum(z["steps"] if z["ok"] else 400 for z in a) / len(a) / 20, 5
                ),
                "held": sum(
                    z["ok"] and (z["held"] if "held" in z else z["still"]) == 50
                    for z in a
                ),
            }
        for name, late in (("gain", False), ("loss", True)):
            changed = [
                x
                for x in v["exchange"]
                if x["ok"] != late and original_rows[key(x)]["ok"] == late
            ]
            before = [x if late else original_rows[key(x)] for x in changed]
            lost = "exchange" if late else "identical"
            summary[name] = {
                "n": len(changed),
                "new_right": sum(x["read_right"] for x in before),
                "early": sum(x["sent_early"] for x in before),
                "lift": sum(x["lift_tick"] > 0 for x in before),
                "wrong_lift": sum(x["wrong_lift"] for x in before),
                "earlier_wins": sum(
                    (z["cut"] - original_rows[key(z)]["cut"]) * (1 if late else -1) > 0
                    for z in changed
                ),
                "lost_ok_later": sum(by[lost][key(x)]["ok"] for x in changed),
            }
        for h in (12, 14, 16, 20):
            # Reuse the paired cluster resampler only for binary completion.
            def flag(m, h=h, by=by, original_rows=original_rows):
                return {
                    uid: {
                        **original_rows[uid],
                        "ok": row["ok"] and row["steps"] <= h * 20,
                    }
                    for uid, row in by[m].items()
                }

            result_at = effect(list(flag("exchange").values()), flag("identical"))
            summary[f"difference{h}"] = {
                q: result_at[q] for q in ("n", "pass", "gain", "loss")
            }
        result[k] = summary
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--original", type=Path, default=Path("brief-times.gz"))
    a = p.parse_args()
    src = get(a.original)
    if a.root:
        rows = collect(a.root, src)
        score(src, rows)
        save(a.file, rows)
    else:
        print(
            json.dumps(
                score(src, get(a.file)), allow_nan=False, indent=1, sort_keys=True
            )
        )
