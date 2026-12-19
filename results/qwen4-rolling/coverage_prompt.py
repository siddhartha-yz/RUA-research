"""After the original hidden rows have been recorded, vary the language-only suffix."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from coverage_cases import read
from coverage_names import ASK, FORMS

SUFFIX = {
    "short": "Target object:",
    "latest": "The new object requested in the latest user instruction is",
}
KEYS = ("ask", *SUFFIX)
PROMPTS = (ASK, *SUFFIX.values())


def observe(a):
    from grip_query import Observe, picture

    root = a.root
    cases = read(root / "names_in/items.json")
    observer = Observe(a.model, a.capture)
    out = root / "ask_again"
    out.mkdir(exist_ok=True, parents=True)
    file = out / f"worker{a.worker}.jsonl"
    done = set()
    if file.is_file():
        done = {json.loads(s)["name"] for s in file.read_text().splitlines()}
    try:
        with file.open("a") as stream:
            for i, q in enumerate(cases):
                if i % 3 + 1 != a.worker:
                    continue
                img = picture(root / f"names_in/{i:03d}.png")
                with np.load(root / f"conditions/{i:03d}.npz", allow_pickle=False) as f:
                    for form in FORMS:
                        h = f[form]
                        for b, text in enumerate(q[form]):
                            for suffix, prompt in SUFFIX.items():
                                tag = f"fork{i:03d}_{form}_{b}_{suffix}"
                                if tag in done:
                                    continue
                                result = observer.request(
                                    tag, img, q["initial"], text, prompt, 8, True
                                )
                                actual = np.load(
                                    a.capture / (tag + ".npy"), allow_pickle=False
                                )
                                assert np.array_equal(h[b], actual) and result["forced"]
                                result["diff"] = 0
                                stream.write(json.dumps(result, allow_nan=False) + "\n")
                                stream.flush()
                                done.add(tag)
                                if len(done) % 12 == 0:
                                    print(a.worker, len(done), flush=True)
        assert len(done) == 120
    finally:
        observer.s.close()


def first(s):
    from grip_extract import word

    s = " ".join(s.lower().strip().split()).lstrip("_*#\\\"'")
    s = re.sub(r"^(?:the|a|an) +", "", s)
    if re.match(r"orange juice\b", s):
        return "orange juice"
    if re.match(r"can of soup\b", s):
        return "soup can"
    name = word(s)
    if not name:
        return None
    return {
        "bbq_sauce": "barbecue sauce",
        "chocolate_pudding": "pudding",
        "alphabet_soup": "soup can",
    }.get(name, name.replace("_", " "))


def original(q):
    old = {
        first(q["initial"][m.start() :])
        for m in re.finditer(r"\b[a-zA-Z]", q["initial"])
    }
    old.discard(None)
    assert len(old) == 1
    return old.pop()


def patterns(root):
    from coverage_names import PAIRS

    cases = read(root / "names_in/items.json")
    indexes = {}
    codes = []
    for q in cases:
        label = original(q)

        def signature(a, b, q=q, label=label):
            return label, tuple(sorted((tuple(q["goals"][a]), tuple(q["goals"][b]))))

        codes.append(
            [indexes.setdefault(signature(a, b), len(indexes)) for a, b in PAIRS]
        )
    return codes


def reduce(root):
    cases = read(root / "names_in/items.json")
    assert len(cases) == 30
    records = {}
    for f in [
        root / "conditions/names.jsonl",
        *(root / f"ask_again/worker{j}.jsonl" for j in range(1, 4)),
    ]:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if not r["forced"]:
                continue
            assert r["name"] not in records and r["diff"] == 0
            records[r["name"]] = first(r["text"])
    assert len(records) == 540
    result = []
    for i, q in enumerate(cases):
        previous = original(q)
        assert first(previous) == previous
        targets = [w[0] for w in q["goals"]]
        assert all(first(t) == t and t != previous for t in targets)
        item = {}
        for form in FORMS:
            vals = []
            for suffix in KEYS:
                names = [records[f"fork{i:03d}_{form}_{b}_{suffix}"] for b in range(3)]
                vals.append(
                    [
                        0 if m == t else 1 if m == previous else 2 if m else 3
                        for m, t in zip(names, targets, strict=True)
                    ]
                )
            item[form] = vals
        result.append(item)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "model", "capture"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--worker", type=int, required=True, choices=(1, 2, 3))
    if not __debug__:
        raise RuntimeError("Enable assertions")
    observe(p.parse_args())
