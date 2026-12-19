"""Summarize language observations at the same 180 frames; keep text and images private."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

NAMES = ("recorded", "direct", "alone_direct")


def derive(folder):
    import numpy as np
    from PIL import Image

    rows = list(
        map(json.loads, (folder / "trace_language.jsonl").read_text().splitlines())
    )
    raw = {
        (r["episode"], r["tick"]): r
        for r in map(
            json.loads, (folder / "word_motion/raw_lm.jsonl").read_text().splitlines()
        )
    }
    result = []
    for name in NAMES:
        with np.load(
            folder / "word_motion" / ("015_" + name + "_policy.npz"), allow_pickle=False
        ) as z:
            checks = z["digests"]
        for r in rows:
            if r["name"] != name:
                continue
            j = r["tick"]
            with Image.open(
                folder / "observer_replay" / name / f"{j:03d}.png"
            ) as image:
                assert hashlib.sha256(image.tobytes()).hexdigest() == checks[j]
            rec = {"name": name, "tick": j, "raw": raw["015_" + name, j]["ids"][0]}
            for col in ("observed", "keep"):
                rec[col] = r[col]["floor_minus_basket_logp"]
                rec[col + "_top"] = r[col]["mention"]
            if "free" in r:
                rec["free"] = {k: r["free"][k] for k in ("eos", "tokens", "mention")}
            result.append(rec)
    return result


def summarize(rows, events):
    assert len(rows) == 180
    d = {r["name"]: r for r in events}
    report = {}
    for name in NAMES:
        data = [r for r in rows if r["name"] == name]
        assert [r["tick"] for r in data] == list(range(60))
        j = d[name]["first_open"]
        assert [r["tick"] for r in data if "free" in r] == [0, j - 1, j]
        assert all(math.isfinite(r[x]) for r in data for x in ("observed", "keep"))
        assert all(r["observed_top"] in ("floor", "basket", "neither") for r in data)
        q = {
            "first_open": j,
            "free": {r["tick"]: r["free"] for r in data if "free" in r},
            "any_floor_top": sum(r["observed_top"] == "floor" for r in data),
            "any_basket_top": sum(r["observed_top"] == "basket" for r in data),
        }
        for label, subset in [("before_and_at_open", data[: j + 1]), ("all", data)]:
            q[label] = {"n": len(subset)}
            for key in ("observed", "keep"):
                v = [r[key] for r in subset]
                q[label][key] = {
                    "min": min(v),
                    "max": max(v),
                    "median": median(v),
                    "prefer_floor": sum(x > 0 for x in v),
                    "prefer_basket": sum(x < 0 for x in v),
                    "ties": sum(x == 0 for x in v),
                }
        report[name] = q
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", type=Path)
    p.add_argument("--rows", type=Path, default=Path("observer_curve.json"))
    p.add_argument("--events", type=Path, default=Path("words_events.json"))
    p.add_argument("--out", type=Path, default=Path("observer_timing.json"))
    a = p.parse_args()
    if a.private:
        a.rows.write_text(
            json.dumps(derive(a.private), allow_nan=False, indent=2) + "\n"
        )
    report = summarize(json.loads(a.rows.read_text()), json.loads(a.events.read_text()))
    a.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Verified 180 pairs of language queries and nine free decodes")
