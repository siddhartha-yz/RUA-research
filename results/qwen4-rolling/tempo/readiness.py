"""Fit a causal estimate of which pickup can be carried out early.

For two training requests needing different objects we balance their early
targets. Least squares against the average target minimizes expected squared
error to both actions. The final targets remain separate. This assumption
can be too conservative and is tested against hard targets and waiting.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from state_fit import fit, pool, read, samples


def matrices(rows, early, mode):
    assert mode in ("paired", "ordinary", "lookup")
    x, y = [], []
    for r in rows:
        h = pool(r, early)
        if h is None or (mode == "lookup" and r["family"] != "lookup"):
            continue
        x.append(h)
        y.append(
            [0.5, 0.5]
            if mode == "paired" and not r.get("shared", True)
            else np.eye(2)[r["object"]]
        )
    return np.stack(x).astype("d"), np.stack(y)


def least(x, y, reg):
    c = x.mean(0)
    b = y.mean(0)
    u = x - c
    k = u @ u.T
    k.flat[:: len(k) + 1] += reg * np.trace(k) / len(k)
    w = u.T @ np.linalg.solve(k, y - b)
    return w.T.astype("f"), (b - c @ w).astype("f")


def validate(training):
    pairs = defaultdict(list)
    efforts = {v["effort"] for v in training}
    assert efforts in ({"low"}, {"high"})
    for r in training:
        assert r["family"] in ("lookup", "cards")
        if r["family"] == "cards":
            pairs[r["case"]].append(r)
    for records in pairs.values():
        u, v = records
        assert u["img"] == v["img"] and u["shared"] == v["shared"] == (
            u["object"] == v["object"]
        )
        assert u["goal"] != v["goal"]
    assert (
        len(pairs) == 160 and sum(r["shared"] for v in pairs.values() for r in v) == 160
    )


def setup(tr, style, phase, mode, late, reg, item, history=1):
    x, t = matrices(tr, phase, mode)
    p, d = least(x, t, item)
    q = [v for v in tr if v["family"] == "lookup" or late == "all"]
    z, b = fit(*samples(q, "answer", "goal")[:2], reg)
    u, b0 = fit(*samples(q, "answer", "site")[:2], reg)
    assert 1 <= history <= 256
    o, b1 = fit(*samples(q, f"interval{history}", "object")[:2], reg)
    return {
        "p": p,
        "d": d,
        "z": z,
        "b": b,
        "place": u,
        "b0": b0,
        "item": o,
        "b1": b1,
        "phase": "answer",
        "history": history,
        "reg": reg,
        "item_reg": item,
        "pickup": phase,
        "style": style,
        "mode": mode,
        "late": late,
        "n_early": len(t),
        "n_late": sum(r["ready"] for r in q),
    }


def final_scores(z, dev):
    scores = {}
    for effort in ["low", "off", "high"]:
        for family in ["quote", "dispatch", "roster", "transfer"]:
            d = [r for r in dev if r["family"] == family and r["effort"] == effort]
            if not d:
                continue
            x, y, monitor = samples(d, "answer", "goal")
            entry = {"n": len(d), "ready": len(y)}
            if len(y):
                recent = samples(d, f"interval{int(z.get('history', 1))}", "object")[0]
                obj = recent @ z["item"].T + z["b1"]
                pos = x @ z["place"].T + z["b0"]
                score = x @ z["z"].T + z["b"]
                two = obj[:, [0, 0, 0, 1, 1]] + pos[:, [0, 1, 2, 3, 2]]
                entry.update(
                    direct=int((score.argmax(-1) == y).sum()),
                    factor=int((two.argmax(-1) == y).sum()),
                    object=int((obj.argmax(-1) == (y >= 3)).sum()),
                    site=int((pos.argmax(-1) == np.where(y == 4, 2, y)).sum()),
                    text=int(monitor.sum()),
                )
            scores[family + "/" + effort] = entry
    return scores


def chosen(p, d, phase, dev):
    decision = {}
    for family in ("quote", "dispatch", "roster", "transfer"):
        rows = [
            r for r in dev if r["family"] == family and r["effort"] in ("low", "high")
        ]
        if not rows:
            continue
        x, y, _ = samples(rows, phase, "object")
        margin = np.diff(x @ p.T + d, axis=1).ravel()
        vals = {}
        for cut in (0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
            pick = np.abs(margin) >= cut
            vals[str(cut)] = [int(pick.sum()), int((((margin > 0) == y) & pick).sum())]
        decision[family] = {
            "total": len(rows),
            "coverage": vals,
            "margin": np.quantile(abs(margin), [0.1, 0.5, 0.9]).round(5).tolist()
            if len(x)
            else [],
        }
    return decision


def run(a):
    tr = read(a.root / "train") + read(a.root / "cards")
    assert len(tr) == 720
    validate(tr)
    z = setup(tr, a.root.name, a.early, a.mode, a.late, a.reg, a.item, a.history)
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.dest.with_suffix(".npz"), **z)
    if not a.audit:
        return
    dev = read(a.root / "dev") + read(a.root / "points")
    assert len(dev) == 290
    assert {r["family"] for r in dev} == {
        "direct",
        "roster",
        "transfer",
        "dispatch",
        "quote",
    }
    assert all(r["style"] == a.root.name for r in tr + dev)
    result = {
        "width": len(z["p"][0]),
        "style": a.root.name,
        "training": dict(Counter(r["family"] for r in tr)),
        "early": {},
        "late": {},
        "nt": int(z["n_early"]),
        "nf": int(z["n_late"]),
    }
    for mode in ("paired", "ordinary", "lookup"):
        for phase in ("mean6", "mean16", "mean32", "mean48", "mean64", "mean96"):
            x, t = matrices(tr, phase, mode)
            for reg in (0.1, 1.0):
                p, d = least(x, t, reg)
                data = chosen(p, d, phase, dev)
                result["early"][f"{mode}/{phase}/{reg}"] = data
                if phase == "mean32" and reg == 1.0:
                    print(
                        mode,
                        [(g, b["coverage"]["0.25"]) for g, b in data.items()],
                        flush=True,
                    )
    for how in ("lookup", "all"):
        for reg in (0.01, 0.1, 1.0):
            w = setup(tr, a.root.name, a.early, a.mode, how, reg, a.item, a.history)
            data = final_scores(w, dev)
            result["late"][f"{how}/{reg}"] = data
            print(
                how,
                reg,
                [(g, b.get("factor"), b.get("direct")) for g, b in data.items()],
                flush=True,
            )
    a.dest.with_suffix(".json").write_text(
        json.dumps(result, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", choices=("paired", "ordinary", "lookup"), default="paired")
    p.add_argument("--early", default="mean32")
    p.add_argument("--late", choices=("lookup", "all"), default="all")
    p.add_argument("--reg", type=float, default=0.1)
    p.add_argument("--item", type=float, default=1)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--history", type=int, default=1)
    run(p.parse_args())
