"""Build a self-contained private viewer, or a numeric-only edition for publication."""

import argparse
import base64
import gzip
import json
from pathlib import Path

from grip_extract import items

WORDS = {
    "tomato_sauce": "番茄酱（tomato sauce）",
    "ketchup": "番茄沙司（ketchup）",
    "bbq_sauce": "烧烤酱",
    "cream_cheese": "奶油奶酪",
    "milk": "牛奶",
    "butter": "黄油",
    "chocolate_pudding": "巧克力布丁",
    "alphabet_soup": "字母汤罐头",
    "salad_dressing": "沙拉酱",
}
ARMS = ("keep", "baseline", "read_10_old", "read_10")
PHRASES = ("back", "backthen", "floor", "floorthen")


def url(file):
    mime = {".jpg": "jpeg", ".png": "png"}[file.suffix]
    return (
        "data:image/"
        + mime
        + ";base64,"
        + base64.b64encode(file.read_bytes()).decode("ascii")
    )


def build(a):
    with gzip.open(a.rows, "rt", encoding="utf8") as f:
        rows = json.load(f)["rows"]
    cards = []
    private = a.root is not None
    if private:
        assert a.pack is not None
        desc = json.loads((a.root / "input/pairs.json").read_text())
        replies = {
            q["name"]: q["text"]
            for d in (a.root, a.root / "step", a.root / "direct")
            for q in map(json.loads, (d / "match_rows.jsonl").read_text().splitlines())
            if "text" in q
        }
        assert len(replies) == 176
    for row in rows:
        if not row["basket"]:
            continue
        i = row["i"]
        card = {"id": i, "swap": row["two_objects"], "runs": []}
        if row["two_objects"]:
            card["picture"] = row["picture"]
            card["contact"] = row["second_contact"]
            card["later"] = [
                {
                    "length": r["steps"],
                    "first": r["first"]["outcome"],
                    "second": r["second"]["outcome"],
                    "contact": next(iter(r["contact_ms"]), None),
                    "lift": next(iter(r["contact_off_floor_ms"]), None),
                    "names": r.get("names"),
                    "elapsed": r.get("elapsed_ms"),
                }
                for r in (
                    row["later"][kind] for kind in ("demo", "baseline", "shortthen")
                )
            ]
        if i in (21, 26):
            card["repeat"] = True
        if "response" in row:
            card["motion"] = [
                [round(v, 3) for v in row["response"][key]]
                for key in ("shift_mm", "gap_mm")
            ]
        if "wording" in row:
            card["words"] = [
                [row["wording"][key]["outcome"], row["wording"][key]["first_open"]]
                for key in PHRASES
            ]
        if "uniform" in row:
            card["same"] = [
                [row["uniform"][key]["outcome"], row["uniform"][key]["first_open"]]
                for key in ("inside", "outside", "compact")
            ]
            card["same"].extend(
                [row["variant"][key]["outcome"], row["variant"][key]["first_open"]]
                for key in ("plainfloor", "shortin", "shortthen")
                if key in row["variant"]
            )
        if private:
            q = desc[i]
            assert i == q["i"]
            names = [WORDS[x] for x in items(a.pack, q)]
            assert row["two_objects"] == (len(names) == 2)
            card.update(obj=names[0], target=names[-1], old=q["initial"], new=q["new"])
        for b, name in enumerate(ARMS):
            log = row["world"][name]
            m = row["watch"][b]
            d = {
                "t": m["open"],
                "result": log["outcome"],
                "dist": log["moved_mm"],
                "wall": log["elapsed_ms"],
            }
            if m["open"] is not None:
                d.update(
                    near=m["outcome_1s"],
                    held=m["held"],
                    later=m["last_touch_ms"],
                    scores={
                        k: [
                            round((v[0] - v[1]) * (1 - 2 * j), 6)
                            for j, v in enumerate(m[k])
                        ]
                        for k in ("act", "land", "want", "match")
                        if k in m
                    },
                    ms=[
                        round(sum(m[k + "_ms"]))
                        for k in ("act", "land", "want", "match")
                        if k + "_ms" in m
                    ],
                )
                if "target_name" in m:
                    d["names"] = [m["held_name"], m["target_name"]]
                d["token"] = m["first_token"]
                if b < 2 and row["two_objects"]:
                    d["ranks"] = row["vocab"][b]["release"][1][:2]
                    if b == 1:
                        d["again"] = [v["names"] for v in row["repeat"][:2]]
            if private:
                stem = f"w{i:03d}_{b}"
                d["end"] = url(a.root / "step/final_frames" / (stem + ".jpg"))
                if m["open"] is not None:
                    d["image"] = url(a.root / "step/watch" / (stem + ".png"))
                    d["reply"] = [replies[f"z{stem}_{q}c"] for q in ("held", "target")]
            card["runs"].append(d)
        cards.append(card)
    cards.sort(key=lambda x: (x["id"] != 23, x["id"]))
    assert len(cards) == 23
    payload = json.dumps(
        cards, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    if not private:
        assert all(s not in payload for s in ("image/", "old", "new", "obj", "target"))
    template = Path(__file__).with_name("grip_view.html.in").read_text()
    assert template.count("<!--ROWS-->") == 1
    with a.out.open("x", encoding="utf8") as f:
        f.write(template.replace("<!--ROWS-->", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rows", type=Path, default=Path(__file__).with_name("grip_rows.json.gz")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--out", type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    build(p.parse_args())
