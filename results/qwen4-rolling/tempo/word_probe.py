"""Inspect the original pre-answer vectors without running the model again.

Offline only. Never save free-form generated words. Letter fragments of
different surface forms are collapsed into small descriptive groups.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from motor_map import Latent

from extract import read, save

GROUPS = ("plate", "stove", "cabinet", "rack", "wine", "drawer")
PLACES = (0, 1, 2, 3, 3, 2)
SETS = {
    "train": "depth/verify/train",
    "cards": "depth/verify/cards",
    "dev_role": "upj1",
    "dev_fresh": "upj2",
    "role": "change_role",
    "fresh": "change_fresh",
    "brief": "change_brief",
    "synonym": "noun1",
}
COUNTS = {
    "train": 400,
    "cards": 320,
    "dev_role": 72,
    "dev_fresh": 72,
    "role": 144,
    "fresh": 144,
    "brief": 144,
    "synonym": 144,
}


def data(root, part, head):
    items, features = [], []
    train = part in ("train", "cards")
    files = sorted((root / SETS[part]).rglob("*.json"))
    assert len(files) == COUNTS[part]
    for f in files:
        r = read(f)
        y = r["goal"]
        rec = {
            "case": r["case"],
            "pair": r["pair"],
            "goal": y,
            "family": r["family"],
            "truth": 2 if y == 4 else y,
        }
        if train:
            rec["monitor"] = r["monitor"]
            assert r["site"] == rec["truth"]
            if not r["ready"]:
                continue
            with np.load(f.with_suffix(".npz")) as z:
                h = z["h"].astype("f")
                offset = r["stop"]
                v = np.r_[h[offset], h[max(0, offset - 15) : offset + 1].mean(0)]
        else:
            j = next(
                (
                    i
                    for i, e in enumerate(r["signals"])
                    if e["stage"] == "dest" and e["active"]
                ),
                None,
            )
            if j is None:
                continue
            with np.load(f.with_suffix(".npz")) as z:
                v = z["activations"][j]
            rec.update(
                when=r["when"], monitor=r["language"]["place_monitor"], ok=r["success"]
            )
            np.testing.assert_allclose(
                head("dest", v)[0], r["signals"][j]["value"], rtol=0.0002, atol=0.0002
            )
        x = v[: head.model_width]
        z = head("dest", v)[0]
        pl = head.u @ x + head.bu
        obj = head.i @ v[head.model_width :] + head.bi
        rec.update(
            selected=int(z[2:].argmax()),
            projected=int(pl.argmax()),
            picked=int(obj.argmax()),
        )
        items.append(rec)
        features.append(x)
    return items, features


def groups(tok):
    keys = {}
    for c, s in enumerate(GROUPS):
        for surface in (s, s.title(), " " + s, " " + s.title()):
            a = tok.chars(surface, allow_special=False)[0]
            assert keys.setdefault(a, c) == c
    return keys


def analyze(a):
    import torch
    from safetensors import safe_open

    from encode import Encoder

    torch.set_num_threads(a.threads)
    base = Path(os.environ["Q4"])
    tok = Encoder(base)
    weight = "lm_head.weight"
    fname = read(base / "model.safetensors.index.json")["weight_map"][weight]
    with safe_open(str(base / fname), framework="pt", device="cpu") as reader:
        head = reader.get_tensor(weight)
    assert tuple(head.shape) == (248320, 2048) and head.dtype == torch.bfloat16
    keys = groups(tok)
    fc = Latent(a.root / "depth/smooth.npz", factor=True)
    output = {}
    for part in a.sets:
        rows, x = data(a.root, part, fc)
        v = torch.as_tensor(np.stack(x), dtype=torch.float32)
        # Read all vocabulary rows, in blocks. The deployed choice does not
        # depend on the outcome of this diagnostic.
        best = torch.full((len(rows),), -float("inf"))
        ix = torch.full((len(rows),), -1, dtype=torch.long)
        compact = torch.empty((len(rows), len(keys)))
        ids = list(keys)
        for begin in range(0, len(head), 16384):
            w = head[begin : begin + 16384].float()
            y = v @ w.T
            score, ind = y.max(1)
            ix = torch.where(score > best, ind + begin, ix)
            best = torch.maximum(best, score)
            for j, i in enumerate(ids):
                if begin <= i < begin + len(w):
                    compact[:, j] = y[:, i - begin]
        top = compact.argmax(1)
        for j, r in enumerate(rows):
            i = int(ix[j])
            cat = keys.get(i, -1)
            group = keys[ids[int(top[j])]]
            r.update(
                form=cat,
                prefix=PLACES[cat] if cat >= 0 else -1,
                axis=PLACES[group],
                form_gap=round(float(best[j] - compact[j, top[j]]), 4),
            )
            assert (
                cat < 0
                or cat == group
                or float(compact[j, ids.index(i)] - compact[j, top[j]]) == 0
            )
        output[part] = rows
        wrong = [
            v
            for v in rows
            if v["monitor"] == v["truth"] and v["projected"] != v["truth"]
        ]
        print(
            part,
            len(rows),
            Counter(x["form"] for x in rows),
            "mistakes",
            Counter((v["truth"], v["form"], v["projected"]) for v in wrong),
            flush=True,
        )
    save(a.dest, output)


def stats(all_rows):
    out = {}
    for k, rows in all_rows.items():
        wrong = [
            x
            for x in rows
            if x["monitor"] == x["truth"] and x["projected"] != x["truth"]
        ]
        s = {}
        for c, word in enumerate((*GROUPS, "other")):
            v = [x for x in rows if x["form"] == (c if c < len(GROUPS) else -1)]
            s[word] = [
                len(v),
                sum(x["monitor"] == x["truth"] for x in v),
                sum(x["projected"] == x["truth"] for x in v),
                sum(x in wrong for x in v),
            ]
        out[k] = {
            "covered": len(rows),
            "expected": COUNTS[k],
            "forms": s,
            "missed_text": len(wrong),
            "restored": sum(x["axis"] == x["truth"] for x in wrong),
            "lost": sum(
                x["axis"] != x["truth"] and x["projected"] == x["truth"] for x in rows
            ),
            **{
                name: sum(v[name] == v["truth"] for v in rows)
                for name in ("prefix", "axis", "monitor", "projected")
            },
            "joint": sum(x["goal"] == x["selected"] for x in rows),
            "substitute": sum(
                (4 if x["axis"] == 2 and x["picked"] else x["axis"]) == x["goal"]
                for x in rows
            ),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--sets", nargs="+", default=[k for k in SETS if k != "synonym"])
    p.add_argument("--threads", type=int, default=5)
    a = p.parse_args()
    if a.root is not None:
        analyze(a)
    else:
        from report import get

        print(json.dumps(stats(get(a.dest)), indent=1, allow_nan=False, sort_keys=True))
