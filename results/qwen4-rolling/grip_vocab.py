"""Apply the original LM head to the archived row used for every action."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from same_h_lm import read, read_head, token_info

ARMS = ("keep", "baseline", "read_10_old", "read_10")


def names(r):
    if not re.search(r"\b(back|return)\b", r["new"], re.IGNORECASE):
        return None

    def mentioned(text):
        return re.findall(
            r"\b(?:butter|cream cheese|ketchup|soup can|tomato sauce|milk|chocolate pudding|salad dressing|barbecue sauce)\b",
            text.lower(),
        )

    first = mentioned(r["initial"])
    assert len(first) == 1
    out = first + [mentioned(r["new"])[-1]]
    assert out[0] != out[1]
    return out


def main(a):
    from transformers import AutoTokenizer

    rows = [
        r
        for r in json.loads((a.inp / "pairs.json").read_text())
        if r["suite"] == "libero_object"
    ]
    assert len(rows) == 23 and sum(names(q) is not None for q in rows) == 13
    tok = AutoTokenizer.from_pretrained(
        a.model, trust_remote_code=True, local_files_only=True
    )
    matrix = read_head(a.model)
    states = []
    specs = []
    for row in rows:
        tag = f"{row['i']:03d}"
        info = token_info(tok, names(row))
        for j, k in enumerate(ARMS):
            d = a.grid / tag / k
            with np.load(d / "policy.npz", allow_pickle=False) as z:
                x = z["last"]
            assert x.shape == (60, 2048) and x.dtype == np.float32
            opened = json.loads((d / "complete.json").read_text())["first_open"]
            if opened is not None:
                saved = a.samples / f"w{tag}_{j}.npy"
                assert np.array_equal(x[opened], np.load(saved, allow_pickle=False)[0])
            states.append(x)
            specs.extend([info] * 60)
    got = read(matrix, np.stack(states), specs)
    assert len(got) == 5520
    ids = sorted({v["id"] for v in got})
    result = {
        "tokens": {i: tok.decode([i], skip_special_tokens=False) for i in ids},
        "rows": [],
    }
    for ix, row in enumerate(rows):
        runs = []
        for j in range(4):
            idx = (ix * 4 + j) * 60
            runs.append(got[idx : idx + 60])
        result["rows"].append({"i": row["i"], "names": names(row), "runs": runs})
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    print(len(got), len(ids), "next-token types")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inp", "grid", "samples", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
