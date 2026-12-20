"""A direct linear readout of Qwen4's internal vectors, independent of vocabulary rows.

No token IDs, generated answer strings, or LM projection weights are used for
fitting or prediction. One training set consists of 400 simple lookups only.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read(root):
    out = []
    for f in sorted(root.glob("*.json")):
        row = json.loads(f.read_bytes())
        with np.load(f.with_suffix(".npz")) as z:
            a = z["h"]
            assert (
                a.shape == (row["n"], row.get("width", 2048)) and np.isfinite(a).all()
            )
        row["h"] = a.astype("f")
        out.append(row)
    return out


def pool(t, when):
    # Row 0 is before the first sampled token. If </think> is word
    # m in one-indexing, row m immediately precedes the first content word.
    stop = t["stop"]
    if when == "first":
        return t["h"][0]
    if when.startswith("mean"):
        k = int(when[4:])
        if k >= len(t["h"]) or 0 <= stop <= k:
            return None
        return t["h"][:k].mean(0)
    if when.startswith("time"):
        i = int(when[4:])
        if i >= len(t["h"]):
            return None
        return t["h"][max(0, i - 7) : i + 1].mean(0)
    if not t["ready"]:
        return None
    if when == "answer":
        return t["h"][stop]
    if when.startswith("prior"):
        w = int(when[5:])
        return t["h"][max(0, stop - w) : stop].mean(0) if stop > 0 else None
    if when.startswith("interval"):
        w = int(when[8:])
        return t["h"][max(0, stop - w + 1) : stop + 1].mean(0)
    if when.startswith("after"):
        j = int(when[5:])
        return t["h"][stop + j] if stop + j < t["n"] else None
    raise ValueError(when)


def target(r, what):
    return int(r[what])


def samples(rows, phase, what):
    examples = []
    for r in rows:
        x = pool(r, phase)
        if x is not None:
            examples.append((x, target(r, what), r["monitor"] == r["site"]))
    if not examples:
        return np.empty((0, 2048)), np.empty(0, dtype=int), np.empty(0, dtype=bool)
    x, y, m = zip(*examples, strict=True)
    return (
        np.array(x, dtype=np.float64),
        np.array(y, dtype=int),
        np.array(m, dtype=bool),
    )


def fit(x, y, reg=0.1):
    c = x.mean(0)
    a = x - c
    t = np.eye(1 + int(y.max()))[y]
    mu = t.mean(0)
    k = a @ a.T
    k.flat[:: len(k) + 1] += np.trace(k) * reg / len(k)
    w = a.T @ np.linalg.solve(k, t - mu)
    b = mu - c @ w
    return w.T.astype("f"), b.astype("f")


def scoring(model, x, y, mon, total, scalar=16):
    if len(x) == 0:
        return {"n": total, "ready": 0}
    w, b = model
    val = x @ w.T + b
    pred = val.argmax(-1)
    margin = np.sort(val, axis=1)
    p = np.exp(scalar * (val - val.max(-1, keepdims=True)))
    p /= p.sum(-1, keepdims=True)
    return {
        "n": total,
        "ready": len(y),
        "ok": int((pred == y).sum()),
        "text": int(mon.sum()),
        "both": int(((pred == y) & mon).sum()),
        "gap": np.quantile(margin[:, -1] - margin[:, -2], [0.05, 0.5, 0.95])
        .round(5)
        .tolist(),
        "wrong_confident": int(((pred != y) & (p.max(-1) >= 0.95)).sum()),
        "counts": np.bincount(pred, minlength=len(b)).tolist(),
    }


def learn(a):
    tr = read(a.root / "train")
    dev = read(a.root / "dev")
    dev_normal = [r for r in dev if r["effort"] == "low" and r["family"] != "direct"]
    dev_direct = [r for r in dev if r["effort"] == "low" and r["family"] == "direct"]
    dev_off = [r for r in dev if r["effort"] == "off" and r["family"] != "direct"]
    assert len(tr) == 400 and all(r["family"] == "lookup" for r in tr)
    assert [len(dev_normal), len(dev_direct), len(dev_off)] == [60, 5, 60]
    result = {}
    for group in ["object", "site", "goal"]:
        for stage in a.stages.split(","):
            x, y, _ = samples(tr, stage, group)
            if len(x) < 50:
                continue
            ph = f"{group}/{stage}"
            result[ph] = {}
            for reg in [0.01, 0.1, 1.0]:
                model = fit(x, y, reg)
                out = {"fit": len(x)}
                for split, d in (
                    ("hard", dev_normal),
                    ("direct", dev_direct),
                    ("off", dev_off),
                ):
                    out[split] = scoring(model, *samples(d, stage, group), len(d))
                result[ph][str(reg)] = out
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    a.dest.with_suffix(".json").write_text(
        json.dumps(result, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )
    pick, off = fit(*samples(tr, a.pickup, "object")[:2], a.item)
    logits, bias = fit(*samples(tr, a.stage, "goal")[:2], a.reg)
    place, b0 = fit(*samples(tr, a.stage, "site")[:2], a.reg)
    decide, b1 = fit(*samples(tr, a.stage, "object")[:2], a.reg)
    np.savez(
        a.dest.with_suffix(".npz"),
        p=pick,
        d=off,
        z=logits,
        b=bias,
        place=place,
        b0=b0,
        item=decide,
        b1=b1,
        phase=a.stage,
        reg=a.reg,
        item_reg=a.item,
        pickup=a.pickup,
        style=a.root.name,
    )
    for name, t in result.items():
        print(
            name,
            [
                (
                    k,
                    r["hard"].get("ok"),
                    r["hard"]["ready"],
                    r["direct"].get("ok"),
                    r["off"].get("ok"),
                )
                for k, r in t.items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--stage", default="answer")
    p.add_argument("--reg", type=float, default=0.1)
    p.add_argument("--item", type=float, default=1.0)
    p.add_argument("--pickup", default="mean32")
    p.add_argument(
        "--stages",
        default="first,time15,time31,time63,prior1,prior4,prior8,interval4,answer,after1",
    )
    learn(p.parse_args())
