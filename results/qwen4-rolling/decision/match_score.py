"""Check matched crossovers and recompute pair counts. No raw images in exports."""

import argparse
import gzip
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from closed_score import load, record, score
from orders import orders


def opposite(t):
    if t.startswith("overlap"):
        return "serial" + t[-3:]
    if t.startswith("serial"):
        return "overlap" + t[-3:]
    raise ValueError(t)


def export(root, out):
    rows = []
    for f in sorted((root / "matched").glob("*.json")):
        info = json.loads(f.read_text())
        v = record(f, root / "audit_matched")
        assert [x.get("replayed", False) for x in info["requests"]] == [True, True] + [
            False
        ] * (len(info["requests"]) - 2)
        for r in v["events"][:2]:
            r["replayed"] = True
        key = f"{v['i']:03d}_{opposite(v['label'])}_{v['seed']}"
        p = root / "orders_first" / (key + ".npz")
        with (
            np.load(p, allow_pickle=False) as a,
            np.load(f.with_suffix(".npz"), allow_pickle=False) as b,
        ):
            n = v["events"][1]["required"]
            for fld, stop in [
                ("path", n + 1),
                ("poses", n + 1),
                ("views", n + 1),
                ("cmd", n),
            ]:
                assert np.array_equal(a[fld][:stop], b[fld][:stop]), (key, fld, stop)
            v["prefix_equal_through"] = n
            diff = np.flatnonzero(np.any(a["cmd"] != b["cmd"], axis=1))
            v["first_difference"] = int(diff[0]) if len(diff) else None
        rows.append(v)
    assert len(rows) == 24
    with gzip.open(out / "matched.json.gz", "wt") as dest:
        json.dump(rows, dest, allow_nan=False, separators=(",", ":"))


def summary(rows):
    values = Counter((r["early"], r["late"]) for r in rows)
    return dict(
        n=len(rows),
        both=values[True, True],
        only_early=values[True, False],
        only_late=values[False, True],
        neither=values[False, False],
        early=sum(x["early"] for x in rows),
        late=sum(x["late"] for x in rows),
        median_saved_s=float(np.median([q["saved_ticks"] for q in rows]) / 10),
        any_command_different=sum(q["difference"] is not None for q in rows),
        diverged_at_early_use=sum(q["difference"] == q["early_use"] for q in rows),
        correct_forecasts=sum(q["correct"] for q in rows),
        replay_ticks_late=sum(x["ticks_late"] for x in rows),
    )


def rebuild(folder):
    lookup = {f"{r['num']:02d}{r['branch']}": r for r in orders() if r["sample"]}

    def index(name):
        rows = score(load(folder / (name + ".json.gz")))
        out = {r["label"]: r for r in rows if not r["label"].startswith("short")}
        assert len(out) == 24 and set(out) == {
            g + k for g in ["overlap", "serial"] for k in lookup
        }
        return out

    originals = index("orders_first")
    matched = index("matched")
    pairs = []
    per_question = defaultdict(int)
    for key, a in originals.items():
        k = key[-3:]
        b = matched[opposite(key)]
        assert a["i"] == b["i"] == lookup[k]["scene"]
        assert a["seed"] == b["seed"] and a["goal"] == b["goal"] == lookup[k]["y"]
        assert a["events"][0]["code"] == 10 and a["events"][1]["effort"] == "low"
        assert b["prefix_equal_through"] == a["events"][1]["required"]
        assert (
            b["first_difference"] is None
            or b["first_difference"] >= b["prefix_equal_through"]
        )
        for u in (a, b):
            assert (
                u["clock"]
                and not u["teacher"]
                and u["steps"] == 140
                and u["wall"] >= 13.999
            )
            assert u["audit"]["sim_error"] < 1e-7 and u["audit"]["arm_error"] < 1e-7
            for e in u["events"][2:]:
                assert not e.get("replayed") and not e.get("plan")
        for j in (0, 1):
            s, t = a["events"][j], b["events"][j]
            assert t["replayed"] and not s.get("replayed")
            for field in (
                "code",
                "plan",
                "effort",
                "ms",
                "finished",
                "total",
                "reason_tokens",
                "prompt",
                "required",
            ):
                assert s[field] == t[field], (key, j, field)
            assert s["observed"] - s["at"] == t["observed"] - t["at"]
            assert t["used"] == max(t["observed"], t["required"])
        early, late = (a, b) if key.startswith("overlap") else (b, a)
        u, v = early["events"][1], late["events"][1]
        assert u["at"] == early["events"][0]["used"]
        assert v["at"] == v["required"] and v["used"] >= u["used"]
        pairs.append(
            dict(
                item=k,
                source=key[:-3],
                early=early["success"],
                late=late["success"],
                correct=u["code"] == early["goal"],
                saved_ticks=v["used"] - u["used"],
                early_use=u["used"],
                late_use=v["used"],
                difference=b["first_difference"],
                ticks_late=b["late"],
                extra_calls=len(b["events"]) - 2,
                early_rise_mm=early["rise_mm"],
                late_rise_mm=late["rise_mm"],
                late_end=late["second"],
            )
        )
        per_question[k] += int(early["success"]) - int(late["success"])
    assert len(per_question) == 12
    better = [x for x in pairs if x["early"] and not x["late"]]
    return dict(
        all=summary(pairs),
        from_early=summary([x for x in pairs if x["source"] == "overlap"]),
        from_late=summary([x for x in pairs if x["source"] == "serial"]),
        by_question=dict(Counter(map(str, per_question.values()))),
        live_followups=sum(q["extra_calls"] for q in pairs),
        posthoc_late_rise_mm_when_only_early_passed=sorted(
            round(x["late_rise_mm"], 2) for x in better
        ),
        per_record=pairs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    p.add_argument("--pack", type=Path)
    a = p.parse_args()
    if a.pack:
        export(a.pack, a.folder)
    data = rebuild(a.folder)
    target = a.folder / "matched.json"
    if a.pack:
        target.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    else:
        assert data == json.loads(target.read_bytes())
    print({k: v for k, v in data.items() if k != "per_record"})


if __name__ == "__main__":
    main()
