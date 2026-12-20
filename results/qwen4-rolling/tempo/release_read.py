"""Two semantic forecasts from one decoder, plus predicted error of the first.

The error target comes from out-of-fold forecast mistakes. No question type,
template ID, ground-truth timing, future token count or matching trajectory index
is a feature. At inference only vectors already returned by the model are used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from state_fit import fit

ITEMS = "012456"
READERS = ("open", "first", "second")
CUTOFF = 0.10
MARGIN = 0.40


def probability(raw, scale=48.0):
    p = np.exp((raw - np.max(raw)) * scale)
    return p / p.sum()


def readout(feats, labels, reg):
    assert set(labels) == set(range(6))
    return fit(feats.astype("d"), labels, reg)


def train(data, reg=0.1):
    y = np.array([list(map(ITEMS.index, row["code"])) for row, _ in data], dtype=int)
    fold = np.array([row["case"] % 6 for row, _ in data])
    assert set(fold) == set(range(6)) and {r["split"] for r, _ in data} == {"train"}
    assert len({r["code"] for r, _ in data}) == 18
    weights = {}
    for name in READERS:
        idx = np.array([name in h for _, h in data])
        v = np.stack([h[name] for _, h in data if name in h])
        w, b = readout(v, y[idx, int(name == "second")], reg)
        weights["w" + name] = w
        weights["b" + name] = b
        weights["n" + name] = len(v)
    x = np.stack([h["open"] for _, h in data]).astype("d")
    err = np.full(len(data), -1, dtype=int)
    for i in range(6):
        taken = fold != i
        w, b = readout(x[taken], y[taken, 0], reg)
        err[~taken] = np.argmax(x[~taken] @ w.T + b, axis=1) != y[~taken, 0]
    assert set(err) == {0, 1}
    wr, br = fit(x, err, reg)
    weights.update(
        wrisk=wr[1], brisk=br[1], reg=reg, oof_errors=err.sum(), cutoff=CUTOFF
    )
    return weights


class Forecast:
    def __init__(self, path):
        with np.load(path) as z:
            self.weights = {k: z[k] for k in z.files}
            self.style = str(z["style"])
            self.effort = str(z["effort"])
            self.cutoff = float(z["cutoff"])
        self.width = self.weights["wopen"].shape[1]
        assert self.width in (2048, 4096)
        for k in READERS:
            assert self.weights["w" + k].shape == (6, self.width)

    def item(self, key, h):
        assert h.shape == (self.width,)
        return probability(self.weights["w" + key] @ h + self.weights["b" + key])

    def early(self, h):
        p = self.item("open", h)
        # A clipped regression score. Calibration is checked on other tasks.
        r = float(self.weights["wrisk"] @ h + self.weights["brisk"])
        return np.r_[p, np.zeros_like(p)], min(1.0, max(0.0, r))

    def margin(self, h):
        # Compare scores before the sharp softmax used by the actuator.
        raw = self.weights["wopen"] @ h + self.weights["bopen"]
        a, b = np.sort(raw)[-2:]
        return float(b - a)

    def late(self, first, second):
        return np.r_[self.item("first", first), self.item("second", second)]


def examples(path, tasks, style, effort):
    rows = json.loads(tasks.read_bytes())
    data = []
    for q in rows:
        f = path / q["split"] / f"{q['case']:03d}-{q['pair']:02d}"
        r = json.loads(f.with_suffix(".json").read_bytes())
        with np.load(f.with_suffix(".npz")) as buf:
            h = {k: buf[k].astype("f") for k in buf.files}
        assert all(
            q[k] == r[k] for k in ("layout", "split", "case", "pair", "family", "code")
        )
        assert r["style"] == style and r["effort"] == effort
        assert ("second" in h) == (r["answer_at"] > 0)
        assert r["width"] in (2048, 4096)
        assert all(
            a.shape == (r["width"],) and np.isfinite(a).all() for a in h.values()
        )
        data.append((r, h))
    return data


def describe(d, data):
    scores = []
    for r, h in data:
        vec, risk = d.early(h["open"])
        known = risk <= d.cutoff and d.effort != "off"
        early = ITEMS[np.argmax(vec[:6])]
        if "second" in h:
            x = d.late(h["first"], h["second"])
            final = ITEMS[np.argmax(x[:6])] + ITEMS[np.argmax(x[6:])]
        else:
            final = ""
        scores.append(
            {
                "first": early == r["code"][0],
                "released": known,
                "bad": known and early != r["code"][0],
                "defer_bad": not known and early != r["code"][0],
                "changed": known and bool(final) and final[0] != early,
                "both": final == r["code"],
                "complete": bool(final),
                "text": r["monitor"] == r["code"],
                "right_now": known and early == r["code"][0],
                "rejected_correct": not known and early == r["code"][0],
                "risk": risk,
                "latency": r["marks"].get("second"),
            }
        )

    def summary(g):
        m = {k: sum(z[k] for z in g) for k in g[0] if k not in ("risk", "latency")}
        times = [z["latency"] for z in g if z["latency"] is not None]
        ready = sum(t["released"] for t in g)
        m.update(
            count=len(g),
            risk=round(float(np.mean([z["risk"] for z in g])), 5),
            early_error=round(m["bad"] / ready, 4) if ready else None,
            latency=round(float(np.median(times)), 3) if times else None,
        )
        return m

    out = {"all": summary(scores)}
    if {r["split"] for r, h in data} == {"dev"}:
        for k, name in enumerate(("explicit", "inferred")):
            out[name] = summary(
                [
                    z
                    for z, (r, h) in zip(scores, data, strict=True)
                    if r["pair"] // 2 == k
                ]
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--style", choices=("offer", "plain"), default="offer")
    p.add_argument("--effort", choices=("high", "off"), default="high")
    p.add_argument("--reg", type=float, default=0.1)
    a = p.parse_args()
    tr = examples(a.root, Path("release-train.json"), a.style, a.effort)
    dev = examples(a.root, Path("release-dev.json"), a.style, a.effort)
    params = train(tr, a.reg)
    file = a.root / "read.npz"
    np.savez(file, style=a.style, effort=a.effort, **params)
    model = Forecast(file)
    result = {
        "train": describe(model, tr),
        "dev": describe(model, dev),
        "style": a.style,
        "effort": a.effort,
        "oof_errors": int(params["oof_errors"]),
        "cutoff": model.cutoff,
    }
    (a.root / "score.json").write_text(
        json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
    print(result, flush=True)
