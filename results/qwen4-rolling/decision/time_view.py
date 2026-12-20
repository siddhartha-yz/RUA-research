"""Build offline deadline and paired height plots for the fixed-clock runs.

Public use: python time_view.py results clock.html
Optional --extract takes the raw directory and the private run directory.
Keep relative height and pairwise differences. No images or absolute poses.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from closed_score import load, score
from commands import NAMES
from match_score import opposite, rebuild as verify_pairs
from orders import orders

NATIVE = ("overlap", "serial", "short")
FILES = ("orders_first", "matched")


def get(folder, name):
    return score(load(folder / (name + ".json.gz")))


def lookup(record, trajectory, z, file):
    event = record["events"][1]
    if event["code"] < 0:
        return None
    step = event["used"]
    action = record["actions"][1]
    view = action["camera_at"]
    assert action["code"] == record["goal"] == event["code"] and step == action["t"]
    hand = trajectory["poses"][:, :3] * 1000
    obj = trajectory["path"][:, z - 2 : z + 1] * 1000
    meta = json.loads(file.read_text())["actions"][1]
    assert meta["location"]["t"] == view and 0 <= view <= step
    jaw = action["jaw"]
    return dict(
        tick=view,
        rgb=trajectory["views"][view].item(),
        target=meta["goal"],
        use=step,
        drift=float(np.linalg.norm(hand[step] - hand[event["required"]])),
        obj_drift=float(np.linalg.norm(obj[step] - obj[view])),
        gap=float(hand[jaw, 2] - obj[jaw, 2]) if jaw is not None else None,
    )


def extract(folder, raw, work):
    loc = json.loads((raw / "locations.json").read_bytes())
    scenes = {
        r["i"]: r["task"] for r in json.loads((raw / "input/pairs.json").read_bytes())
    }
    vals, seen = {}, {}
    for name in FILES:
        vals[name] = {}
        for r in get(folder, name):
            f = work / name / f"{r['i']:03d}_{r['label']}_{r['seed']}.npz"
            with np.load(f, allow_pickle=False) as u:
                z = loc[scenes[r["i"]]][NAMES[r["goal"]] + "_1_joint0"] + 2
                h = u["path"][:, z] * 1000.0
                h -= h[0]
                assert len(h) == 141 and abs(r["rise_mm"] - h.max()) < 1e-7
                vals[name][r["label"]] = h.round(2).tolist()
                if not r["label"].startswith("short"):
                    seen[name, r["label"]] = lookup(r, u, z, f.with_suffix(".json"))
    compare = {}
    for k in vals["orders_first"]:
        if k.startswith("short"):
            continue
        x = seen["orders_first", k]
        y = seen["matched", opposite(k)]
        if x is None or y is None:
            assert x is None and y is None
            continue
        a, b = (x, y) if k.startswith("overlap") else (y, x)
        compare[k] = dict(
            same_view=a["tick"] == b["tick"] and a["rgb"] == b["rgb"],
            same_target=a["target"] == b["target"],
            hand_shift_mm=[round(t["drift"], 4) for t in (a, b)],
            target_movement_mm=[round(t["obj_drift"], 5) for t in (a, b)],
            close_height_diff_mm=round(a["gap"] - b["gap"], 3)
            if a["gap"] is not None and b["gap"] is not None
            else None,
        )
    (folder / "paired_views.json").write_text(
        json.dumps(compare, indent=1, allow_nan=False) + "\n"
    )
    with (
        (folder / "lift_mm.json.gz").open("wb") as s,
        gzip.GzipFile(fileobj=s, mode="wb", mtime=0) as f,
    ):
        f.write(json.dumps(vals, separators=(",", ":"), allow_nan=False).encode())


def quant(xs):
    return np.round(np.percentile(xs, [50, 95, 99, 100]), 3).tolist()


def measure(data):
    stable = [v["audit"]["stable_s"] for v in data if v["success"]]
    first = [r["events"][0] for r in data]
    assert all(r["clock"] and not r["teacher"] for r in data)
    assert all(r["success"] == (r["audit"]["stable_s"] is not None) for r in data)
    assert all(q <= 14 for q in stable)
    return dict(
        n=len(data),
        end=len(stable),
        stable_s=quant(stable) if stable else [],
        by_second={
            str(t): sum(q <= t for q in stable)
            for t in [10, 11, 11.5, 12, 12.5, 13, 13.5, 14]
        },
        first_received_ms=quant([s["ms"] for s in first]),
        first_sent_ms=quant([s["when_sent"] for s in first]),
        dispatch_gap_ms=quant(np.concatenate([np.diff(r["rhythm"]) for r in data])),
        late=sum(r["late"] for r in data),
        calls=sum(len(r["events"]) for r in data),
        sum_call_times_per_run_s=quant(
            [sum(e["ms"] for e in r["events"]) / 1000 for r in data]
        ),
    )


def compute(folder):
    paired = verify_pairs(folder)
    assert paired == json.loads((folder / "matched.json").read_text())
    ordinary = get(folder, "clock_frozen")
    heights = load(folder / "lift_mm.json.gz")
    views = json.loads((folder / "paired_views.json").read_text())
    by = {k: {r["label"]: r for r in get(folder, k)} for k in FILES}
    original, replay = [by[n] for n in FILES]
    data = {
        t: measure([r for key, r in original.items() if key.startswith(t)])
        for t in NATIVE
    }
    for t in ("go", "keep"):
        data[t] = measure([r for r in ordinary if r["label"] == t])
    offline = load(folder / "orders.json.gz")
    data["off_codes"] = dict(
        Counter(
            str(x["code"])
            for x in offline
            if x["effort"] == "off" and x["words"] == "request"
        )
    )
    cases = {f"{r['num']:02d}{r['branch']}": r for r in orders() if r["sample"]}

    def detail(r, name):
        key = r["label"]
        q = cases[key[-3:]]
        assert r["goal"] == q["y"] and r["i"] == q["scene"]
        e = r["events"][1]
        h = heights[name][key]
        assert len(h) == 141 and h[0] == 0 and abs(max(h) - r["rise_mm"]) <= 0.00501
        ref = r["actions"][1].get("camera_at") if len(r["actions"]) >= 2 else None
        return dict(
            t=r["audit"]["stable_s"],
            h=h,
            use=e["used"] / 10.0,
            code=e["code"],
            required=e["required"] / 10.0,
            at=e["at"] / 10.0,
            ms=round(e["ms"]),
            real=name == FILES[0],
            frame=ref,
            age=(e["used"] - ref) / 10 if ref is not None else None,
        )

    live = {t: [] for t in NATIVE}
    for key in sorted(cases):
        for t in NATIVE:
            live[t].append(detail(original[t + key], FILES[0])["t"])
    pairs = []
    for p in paired["per_record"]:
        item = p["item"]
        key = p["source"] + item
        x = detail(original[key], FILES[0])
        y = detail(replay[opposite(key)], FILES[1])
        a, b = (x, y) if p["source"] == "overlap" else (y, x)
        assert (a["t"] is not None) == p["early"] and (b["t"] is not None) == p["late"]
        assert a["ms"] == b["ms"] and a["code"] == b["code"]
        assert a["required"] == b["required"]
        assert a["h"][: p["early_use"] + 1] == b["h"][: p["early_use"] + 1]
        v = views.get(key)
        if a["code"] >= 0:
            assert v and v["same_view"] == (a["frame"] == b["frame"])
        else:
            assert v is None
        pairs.append(
            dict(
                item=item,
                view=v,
                scene=cases[item]["scene"],
                target=cases[item]["y"],
                early=a,
                late=b,
            )
        )
    pairs.sort(key=lambda z: (z["item"], not z["early"]["real"]))
    valid = [r for r in pairs if r["view"]]
    same = [r for r in valid if r["view"]["same_view"] and r["view"]["same_target"]]

    def counts(rows):
        return dict(
            n=len(rows),
            early=sum(q["early"]["t"] is not None for q in rows),
            late=sum(q["late"]["t"] is not None for q in rows),
        )

    data["camera"] = dict(
        valid=counts(valid),
        same=counts(same),
        early_age_s=quant([r["early"]["age"] for r in valid]),
        late_age_s=quant([r["late"]["age"] for r in valid]),
        early_hand_drift_mm=quant([r["view"]["hand_shift_mm"][0] for r in valid]),
        late_hand_drift_mm=quant([r["view"]["hand_shift_mm"][1] for r in valid]),
        max_obj_motion_mm=max(max(r["view"]["target_movement_mm"]) for r in valid),
    )
    data["matched_deadlines"] = {
        k: {
            str(t): sum(r[k]["t"] is not None and r[k]["t"] <= t for r in pairs)
            for t in [10, 11, 11.5, 12, 12.5, 13, 13.5, 14]
        }
        for k in ("early", "late")
    }
    return dict(live=live, pairs=pairs, summary=data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extract", nargs=2, type=Path, metavar=("RAW", "WORK"))
    a = p.parse_args()
    if a.extract:
        extract(a.folder, *a.extract)
    data = compute(a.folder)
    out = a.folder / "timing.json"
    if a.extract:
        out.write_text(json.dumps(data["summary"], indent=1, allow_nan=False) + "\n")
    assert json.loads(out.read_text()) == data["summary"]
    s = Path(__file__).with_name("clock_template.html").read_text()
    a.output.write_text(
        s.replace(
            "/*PAYLOAD*/null",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        )
    )
    for key in NATIVE:
        print(key, data["summary"][key]["by_second"])
    print("paired", data["summary"]["matched_deadlines"])


if __name__ == "__main__":
    main()
