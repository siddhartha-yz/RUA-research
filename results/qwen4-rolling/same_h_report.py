"""Verify private archived and fresh tensors, release only diagnostic numbers."""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

ROBOT = (3, 7, 12, 13, 14, 16, 17)
TIMES = (0, *range(1, 11), 15, 20, 30, 40, 60, 80, 100, 120, 129)
LABELS = {
    "cream cheese",
    "milk",
    "soup can",
    "barbecue sauce",
    "ketchup",
    "salad dressing",
    "bowl",
    "mug",
    "book",
    "bottle",
    "tomato sauce",
    "pudding",
    "butter",
    "ramekin",
    "orange juice",
}


def choice(text, names, exact=False):
    """0/1 = first/second object. -1 = neither named unambiguously at start."""
    assert len(names) == 2 and set(names) <= LABELS and names[0] != names[1]
    text = " ".join(text.lower().split()).lstrip(" _*#\"'")
    if not exact:
        text = re.sub(r"^(?:the|a|an) ", "", text)
        text = re.sub(r"^(?:black|other|other black) (?=bowl\b)", "", text)
        text = re.sub(r"^yellow and white (?=mug\b)", "", text)
        text = re.sub(r"^(?:green|wine|red) (?=bottle\b)", "", text)
        text = re.sub(r"^alphabet (?=soup can\b)", "", text)
    for i, name in enumerate(names):
        if re.match(re.escape(name) + r"\b", text):
            return i
    return -1


def when_returning(utterance, name, text):
    """Score common explicit 'return A then move B' forms after seeing main errors.

    Only count sentences where both the named object to return and the requested
    new object are unambiguous and different. A spoken A can be a valid subgoal.
    """
    clause = utterance.lower()
    for old in (
        "barbecue sauce",
        "cream cheese",
        "orange juice",
        "salad dressing",
        "soup can",
        "tomato sauce",
        "bottle",
    ):
        if clause.startswith((f"put the {old} back", f"return the {old}")):
            assert old != name
            return choice(text, (old, name))
    return None


def load(path):
    return json.loads(path.read_text())


def dump(path, obj):
    def compact(x):
        return json.dumps(x, ensure_ascii=False, allow_nan=False)

    # Preserve a single reviewable line per pair or time point.
    lines = []
    for key, value in obj.items():
        payload = (
            "[\n    " + ",\n    ".join(map(compact, value)) + "\n  ]"
            if isinstance(value, list)
            else compact(value)
        )
        lines.append(compact(key) + ": " + payload)
    path.write_text("{\n  " + ",\n  ".join(lines) + "\n}\n")


def delta(rows, field="score", k=0):
    return [round(r[field][k + 1] - r[field][k], 8) for r in rows]


def paired(raw, outputs, names):
    return {
        "top": [r["id"] for r in raw],
        "space": delta(raw),
        "bare": delta(raw, k=2),
        "fp": delta(raw, "fp"),
        "answer": [choice(o["text"], names) for o in outputs],
        "exact_word": [choice(o["text"], names, True) for o in outputs],
    }


def collect(root, out, main_only):
    direct = load(root / "direct.json")
    entries = direct["starts"]
    inputs = {q["n"]: q for q in load(root / "batch" / "inputs.json")}
    assert len(entries) == 130
    with np.load(root / "batch" / "saved.npz", allow_pickle=False) as z:
        first = z["first"]
        milk = z["milk"]
    signs = load(root / "signs.json")["signs"]
    assert len(signs) == 106 and first.shape == (130, 2, 9, 2048)
    paths = ["runs.jsonl"] if main_only else ["runs.jsonl", "tests.jsonl"]
    generations = [
        json.loads(s) for path in paths for s in (root / path).read_text().splitlines()
    ]
    gen = {g["tag"]: g for g in generations}
    assert len(gen) == len(generations)
    verbs = {} if main_only else load(root / "verbs.json")
    seen = set()
    stats = collections.Counter()
    bench = collections.defaultdict(list)

    def verify(tag, r=None, h=None, precision="fp32"):
        assert tag not in seen
        seen.add(tag)
        item = gen[tag]
        assert item["exact_logits"] and item["forced"] == (
            6 if tag.startswith("free") else 9
        )
        with np.load(root / "capture" / (tag + ".npz"), allow_pickle=False) as z:
            a = z["h"]
            assert a.shape == (9, 2048) and np.isfinite(a).all()
            assert z["mismatched"] == z["max_error"] == 0 and z["n"] == item["n"]
            assert z["top"] == z["alt_top"]
            stats["vocab_exact"] += 1
            if r is not None:
                assert int(z["top"]) == r["id"], tag
                stats["top_same"] += 1
            if h is not None:
                if precision == "fp16":
                    assert np.array_equal(a.astype(np.float16), h), tag
                    stats["all_rows_at_saved_fp16"] += 1
                    stats["fp16_without_rounding"] += int(np.array_equal(a, h))
                elif h.ndim == 1:
                    assert np.array_equal(a[0], h), tag
                    stats["extra_milk_last_row_exact"] += 1
                else:
                    assert np.array_equal(a, h), tag
                    stats["all_rows_fp32"] += 1
                old = h if h.ndim == 1 else h[0]
                diff = np.abs(a[0] - old)
                stats["original_last_row_exact"] += int(not diff.any())
                if precision == "fp16":
                    stats["fp16_last_row_exact_before_rounding"] += int(not diff.any())
                    stats["fp16_last_row_changed_entries"] += int(
                        np.count_nonzero(diff)
                    )
                    stats["fp16_last_row_max_error"] = max(
                        stats["fp16_last_row_max_error"], float(diff.max())
                    )
        bench[tag.split("_")[0]].append(item["diagnostic_ms"])
        return item

    summary = {
        "sidecar": load(root / "action_check.json"),
        "verified": stats,
        "episodes": [],
        "pairs": [],
        "milk": [],
    }
    events = {
        r["index"]: r
        for r in load(Path(__file__).parent / "object_events.json")
        if r["name"] == "now"
    }
    all_top = [r["id"] for q in entries[:24] for r in q["raw"]]
    summary["episode_tops"] = dict(collections.Counter(all_top))
    for i in (*ROBOT, *range(24, 130)):
        q = entries[i]
        name = q["names"]
        data = [
            verify(
                f"name_{i:03d}_{b}",
                q["raw"][b],
                first[i, b],
                "fp32" if i < 24 else "fp16",
            )
            for b in (0, 1)
        ]
        rec = paired(q["raw"], data, name)
        if i < 24:
            free = [
                verify(f"free_{i:03d}_{b}", q["raw"][b], first[i, b]) for b in (0, 1)
            ]
            rec.update(
                index=i,
                free_start=[choice(o["text"], name) for o in free],
                old=events[i]["old"],
                new=events[i]["new"],
                touch=events[i]["first_hand_ms"],
            )
            summary["episodes"].append(rec)
        else:
            rec.update(source=q["source"], intact=q["intact"], motion=signs[i - 24])
            rec["return_then_move"] = [
                when_returning(inputs[i]["new"][b], name[b], g["text"])
                for b, g in enumerate(data)
            ]
            summary["pairs"].append(rec)
            if not main_only:
                rec["verbs"] = []
                for order in (0, 1):
                    tags = [f"verbs_{i:03d}_{order}_{b}" for b in (0, 1)]
                    raw = [verbs[t] for t in tags]
                    results = [verify(t, r) for t, r in zip(tags, raw, strict=True)]
                    assert results[0]["n"] == results[1]["n"]
                    rec["verbs"].append(paired(raw, results, name))
    for j, r in enumerate(direct["trace16"][1]):
        frame = {
            "j": j,
            "top": r["id"],
            "rank": r["rank"][:2],
            "p": [float(f"{v:.6g}") for v in r["p"][:2]],
        }
        if j == 0 or (j in TIMES and (not main_only or f"milk_{j:03d}" in gen)):
            item = (
                gen["name_016_1"] if not j else verify(f"milk_{j:03d}", r, milk[1, j])
            )
            frame["answer"] = choice(item["text"], entries[16]["names"])
        summary["milk"].append(frame)
    if not main_only:
        assert seen == set(gen) and len(verbs) == 424 and len(seen) == 683
    print(dict(stats))
    print(
        "Private diagnostic round trip ms (p50,p95)",
        {k: np.round(np.percentile(v, [50, 95]), 1).tolist() for k, v in bench.items()},
    )
    dump(out, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--main-only", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    collect(a.private, a.output, a.main_only)
