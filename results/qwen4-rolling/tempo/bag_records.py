"""Recompute every action, timing, decision interface, and completion field for the grocery tables.

Input files are private raw logs and one independent physical replay for each.
The exported rows contain only measurements. They exclude hidden states and prompts.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from bag_astra import tasks
from bag_signal import Slots
from bag_tasks import ITEMS, problems
from scene import NEUTRAL, frozen

from extract import quant, read, save

QH, QO = "qlead16/high.npz", "qlead16/off.npz"
OH, OO = "olead16/high.npz", "olead16/off.npz"
AUTHORS = {
    "pi": ("nativepi/raw", None),
    "qwen": ("nativem/run", QH),
    "off": ("nativeqoff/run", QO),
    "ora": ("nativeo/run", OH),
}
FULL = {
    "qwen": ("bagm/run", QH),
    "wait": ("bagm/wait", QH),
    "off": ("bagoff/run", QO),
    "ora": ("bago/run", OH),
    "pi_targets": ("bagpi/direct", None),
    "pi_problem": ("bagpi/raw", None),
    "targets": ("bagideal/target", None),
    "targets_joint": ("bagjoint/target", None),
}
EXTRA = {"ora_off": ("bagooff/run", OO)}
ADAPT = {
    **{k: FULL[k] for k in ("qwen", "targets", "pi_targets", "pi_problem")},
    "adapt_targets": ("bag_adapter/direct", None),
    "adapt_problem": ("bag_adapter/raw", None),
}
RANK = {
    "targets": ("ranktar/target", None),
    "memory_targets": ("rankmem/target", None),
    "qwen": ("rankq/run", QH),
    "memory_qwen": ("rankqm/run", QH),
    "off": ("rankoff/run", QO),
    "ora": ("rankora/run", OH),
    "pi_targets": ("rankpi/direct", None),
    "pi_problem": ("rankpi/raw", None),
}


def attention(r, z, d):
    # Reconstruct from every call, including the last prediction if unfinished.
    sequence = r["alpha"]
    stage = r.get("progress", "none")
    if stage == "none":
        assert "attention" not in z
    else:
        obs = z["attention"]
        assert obs.shape == (len(sequence), 2) and np.isfinite(obs).all()
        old = memory = 0.0
        for (weight, evidence), (_i, p) in zip(obs.tolist(), sequence, strict=True):
            assert 0 <= evidence <= 1 and abs(p - weight) < 0.000006
            both = min(old, evidence)
            old = evidence
            if stage != "watch":
                memory = max(
                    memory * (0.965 if stage == "leak" else 1.0),
                    both if both >= 0.95 else 0.0,
                )
            assert abs(weight - max(evidence, memory)) < 0.00001
        d["bound_calls"] = int(np.sum(obs[:, 0] > obs[:, 1]))
    if not sequence:
        return
    assert [i for i, _ in sequence] == z["calls"][:, 0].tolist()
    weights = np.asarray(sequence)
    a, b = r["targets"]
    if r["end"][a] <= 0:
        return
    lifted = np.flatnonzero(z["checks"][:, 7 + b])
    if len(lifted) == 0 or lifted[0] + 1 <= r["end"][a]:
        return
    start = int(lifted[0]) + 1
    opened = np.flatnonzero(z["actions"][start:, 6] <= 0)
    if not len(opened) or opened[0] < 10:
        return
    stop = int(opened[0]) + start
    before = weights[:, 0] < stop
    v = weights[before, 1]
    assert len(v) >= 2
    d.update(
        second_up=start,
        release=stop,
        prior_two=bool(np.any((v[1:] >= 0.95) & (v[:-1] >= 0.95))),
        weight_last=float(v[-1]),
        frame_last=int(weights[before, 0][-1]),
    )
    if stage != "none":
        d["raw_last"] = round(float(obs[before, 1][-1]), 5)


def first(bits):
    where = np.flatnonzero(bits)
    return int(where[0]) + 1 if len(where) else None


def history(root, path, z, r):
    n = r["steps"]
    u = z["actions"]
    states = z["states"]
    assert len(u) == n >= 1 and len(states) == n + 1
    assert np.isfinite(states).all() and np.isfinite(u).all()
    assert frozen(z["init"]) == r["initial"] and frozen(states[0]) == r["start"]
    a = read((root / "baudit" / path).with_suffix(".json"))
    assert a["verified"] and a["begin"] == 0 and a["steps"] == n
    assert a["success"] == r["success"] and a["targets"] == r["targets"]
    t = r["targets"]
    b = z["checks"]
    assert b.shape == (n, 28)
    touch, lifted, inside, settled = np.hsplit(b.astype(bool), 4)
    assert not (lifted[:-1] & ~lifted[1:]).any()
    assert touch.any(0).tolist() == r["contact"]
    assert lifted[-1].tolist() == r["lift"] and settled[-1].tolist() == r["last"]
    assert not (settled & (~lifted | ~inside | touch)).any()
    for key, check in (("first", inside), ("end", settled)):
        assert [first(c) or -1 for c in check.T] == r[key]
    hit = inside[:, t].all(1)
    success = settled[:, t].all(1) & (inside.sum(1) == len(t))
    wrong = any(k not in t and v > 0 for k, v in enumerate(r["first"]))
    extra = any(k not in t and v for k, v in enumerate(r["lift"]))
    order = 0 < r["first"][t[0]] < r["first"][t[1]]
    assert (wrong, extra, order) == (r["wrong"], r["extra_lift"], r["ordered"])
    assert bool(success[-1]) == r["success"] and bool(hit[-1]) == r["native"]
    return {
        "state": r["initial"][:16],
        "reset": r["start"][:16],
        "commands": frozen(u)[:16],
        "ticks": n,
        "stable": r["success"],
        "still": a["still"],
        "last": a["last"],
        "entry": r["first"],
        "rest": r["end"],
        "in": first(hit),
        "stable_first": first(success),
        "order": order,
        "wrong": wrong,
        "extra": extra,
        "lift": [first(lifted[:, k]) for k in range(7)],
    }


@lru_cache(maxsize=12)
def reader(path):
    return Slots(path)


def timing(r, z, d):
    t, u, c, p = (z[k] for k in ("trace", "actions", "calls", "plans"))
    n = len(t)
    assert n == d["ticks"] <= r["limit"] == 520
    assert t.shape == (n, 6) and r["image"] == z["images"][0]
    assert (np.diff(t[:, 2:], axis=1) >= 0).all() and (t[1:, 2] >= t[:-1, 5]).all()
    wall = np.arange(1, n + 1) * 50000000
    assert (t[:, 5] >= wall).all() and -0.001 <= r["elapsed_ms"] - t[-1, 5] / 1e6 < 10
    assert int(np.sum(t[:, 4] > wall)) == r["overruns"]
    assert len(c) == len(p) == r["calls"] == len(r["model_ms"])
    assert (np.diff(c[:, -4:], axis=1) >= 0).all() and (c[1:, -4] >= c[:-1, -1]).all()
    np.testing.assert_allclose(
        (c[:, -2] - c[:, -3]) / 1.0e6, r["model_ms"], atol=0.0001
    )
    busy = t[:, 0] >= 0
    tick = np.flatnonzero(busy)
    assert int((~busy).sum()) == r["idle"]
    rows, k = t[busy, :2].T
    assert len(set(zip(rows, k, strict=True))) == len(rows)
    np.testing.assert_array_equal(u[busy], p[rows, k])
    assert (t[busy, 3] >= c[rows, -1]).all() and (tick >= c[rows, 1]).all()
    assert (np.diff(rows) >= 0).all() and (np.diff(c[:, 0]) > 0).all()
    assert (u[~busy, :6] == 0).all() and (
        u[~busy, 6] == np.r_[NEUTRAL[6], u[:-1, 6]][~busy]
    ).all()
    assert np.all(k >= c[rows, -5]) and np.all(k < c[rows, -5] + r["chunk"])
    age = (t[busy, 3] - t[c[rows, 0], 2]) / 1e6
    assert (age > 0).all()
    movement = first((np.abs(u[:, :6]) > 1e-5).any(1))
    if movement:
        assert abs(r["first_ms"] - t[movement - 1, 3] / 1e6) < 0.0002
    else:
        assert r["first_ms"] is None
    assert d["in"] == r["first_joint"]
    if d["in"]:
        assert abs(r["first_joint_ms"] - t[d["in"] - 1, 5] / 1e6) < 0.0002
    else:
        assert r["first_joint_ms"] is None
    assert d["stable_first"] in (n, None)
    assert r["on_time"] == (d["stable"] and r["elapsed_ms"] <= 26000)
    d.update(
        ms=r["elapsed_ms"],
        moving=r["first_ms"],
        ok=r["on_time"],
        in_ms=r["first_joint_ms"],
        image=r["image"][:16],
        overruns=r["overruns"],
        n_cmds=len(c),
        idle=r["idle"],
        excess=r["max_late_ms"],
        age=quant(age),
        motor=quant(r["model_ms"]),
        turns=first([a >= 0.5 for _, a in r["alpha"]]),
    )
    if d["turns"]:
        d["turns"] = r["alpha"][d["turns"] - 1][0]
    return t, c, n, tick, rows


def rollout(r, z, d, head):
    t, c, n, tick, rows = timing(r, z, d)
    if not head:
        assert r["base"] in ("openpi", "given") and not r.get("language")
        return
    dec = reader(head)
    meta = r["language"]
    assert r["base"] == ("ora" if dec.width == 4096 else "qwen4")
    assert (
        dec.width == meta["width"]
        and dec.effort == meta["effort"]
        and meta["cached"] == 0
    )
    assert r["mode"] in ("run", "wait") and meta["style"] == dec.style
    assert dec.style in ("reverse", "commit")
    assert r["minimum"] == 0.0
    vector = z["activations"]
    active = np.full(n, -1)
    for j, (e, h) in enumerate(zip(r["signals"], vector, strict=True)):
        at = e["tick"]
        assert 0 <= at <= n and e["received"] + 0.001 >= e["ms"]
        ready = e["stage"] == "both"
        if ready:
            assert e["token"] == meta["answer_at"]
        else:
            assert e["stage"] == "front" and e["token"] == dec.depth and not j
        if j:
            np.testing.assert_array_equal(h[0], vector[0, 0])
        val, gap = dec(h[0], h[1] if ready else None, e["short"])
        np.testing.assert_allclose(val, e["value"], atol=1e-4, rtol=1e-4)
        assert abs(gap - e["margin"]) < 0.0001
        assert bool(e["active"]) == bool(at < n and (r["mode"] != "wait" or ready))
        if e["active"]:
            assert t[at, 3] / 1e6 + 0.001 >= e["received"]
            active[at:] = j
            d.setdefault("front", ITEMS[int(val[:6].argmax())])
            d.setdefault("front_at", e["received"])
            if ready:
                d.update(
                    second=ITEMS[int(val[6:].argmax())], decision=e["received"], cut=at
                )
    np.testing.assert_array_equal(active[tick], c[rows, 2])
    np.testing.assert_array_equal(active[c[:, 0]], c[:, 2])
    assert (active[tick] >= 0).all()
    d.update(
        monitor=meta["monitor"],
        words=meta["n"],
        thought=meta["think_end"],
        answer=meta["answer_at"],
        prefill_ms=meta["ttft_ms"],
        generation_ms=meta["finished"],
        produced=meta["begin"] + meta["decision_ms"]
        if meta.get("decision_ms") is not None
        else None,
        tokens_in=meta["prompt"],
    )
    assert len(str(d["monitor"])) <= 4


def collect(root, folder, head, qs, progress=None):
    rows = []
    adapter = None
    if folder.startswith(("bag_adapter/", "releaseAdapter/")):
        fit = read(root / "piFitA" / "fit.json")
        assert fit["history"][-1]["step"] == 4000
        adapter = fit["4000"]
        assert len(adapter) == 16
    for q in qs:
        path = Path(folder) / str(q["layout"]) / str(q["pair"])
        r = read((root / path).with_suffix(".json"))
        assert all(q[k] == r[k] for k in ("pair", "layout", "case", "split"))
        assert q["code"] == r["label"] == "".join(map(str, r["targets"]))
        assert r["mode"] == Path(folder).name
        message = q["direct" if r["mode"] == "direct" else "question"]
        assert frozen(np.frombuffer(message.encode(), dtype="u1")) == r["message"]
        assert r["seed"] == 567013 + 7 * q["layout"] and r["world"] == q.get(
            "world", "soup"
        )
        with np.load((root / path).with_suffix(".npz")) as z:
            d = history(root, path, z, r)
            rollout(r, z, d, root / head if head else None)
            assert r.get("adapter") == adapter
            if adapter is not None:
                assert r["base"] == "openpi" and r["chunk"] == 5
                d.update(adapter=adapter)
            if q["split"] in ("rank", "test") or progress is not None:
                d["progress"] = r.get("progress", "none")
                expect = (
                    "carry"
                    if folder.split("/")[0]
                    in ("rankmem", "rankqm", "rankoff", "rankora")
                    else "none"
                )
                assert d["progress"] == (expect if progress is None else progress)
                if r["base"] != "openpi":
                    attention(r, z, d)
        d.update(
            pair=q["pair"], layout=q["layout"], code=q["code"], text=r["message"][:16]
        )
        rows.append(d)
    return rows


def experiments(section):
    if section == "adapt":
        return ADAPT, problems("test", 8)
    if section == "official":
        return AUTHORS, tasks("soup") + tasks("butter")
    if section == "dev":
        return {"mtp": ("carry_m/run", QH)}, problems("dev", 4)
    if section == "rank":
        from bag_rank import generate

        return RANK, generate()
    return (FULL if section == "main" else EXTRA), problems("test", 8)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument(
        "--section",
        choices=("main", "official", "extra", "dev", "rank", "adapt"),
        default="official",
    )
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    settings, questions = experiments(a.section)
    rows = {}
    for name in a.only or settings.keys():
        rows[name] = collect(a.root, *settings[name], questions)
        print(name, len(rows[name]), sum(v["ok"] for v in rows[name]))
    save(a.file, {"section": a.section, "rows": rows})
