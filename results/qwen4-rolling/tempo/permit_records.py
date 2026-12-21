"""Check LM authorizations, motor retractions, and physical records independently."""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from contest_records import timing
from permit import STAGES, mode_pair
from permit_live import Translator
from permit_tasks import T, make
from pulse_live import digest
from pulse_records import PROJECT, location, physics
from pulse_task import light

from extract import checked, read, save


@lru_cache(maxsize=32)
def translator(mode, readout, gate, off):
    return Translator(mode, readout, gate, off)


def proposals(m, kind, pred):
    # Recompute all first crossings from logged conditional probabilities.
    remain = np.ones(3)
    chosen = set()
    selected = {}
    for j, entry in enumerate(m["gate"]):
        phase, k, ms, seen, *values = entry
        assert seen == 16 + 8 * j and phase in (0, 1)
        turn = m["turns"][phase]
        assert turn["first"] <= ms <= turn["done"] and 0 < k <= turn["written"]
        assert turn["cut"] < 0 or k < turn["cut"]
        assert not j or m["gate"][j - 1][2] <= ms
        if phase == 0:
            assert k == seen and ms <= m["seen"]
        else:
            assert ms >= m["seen"] and k <= seen <= k + m["turns"][0]["written"]
        if kind == "old":
            assert len(values) == 2 and remain[0] > 0.5
            p = np.array([*values, 1.0 - sum(values)])
            names = ["latent"]
            rows = [p]
        else:
            assert len(values) == 14
            rows = np.split(np.array(values[3:]), [3, 6])
            names = STAGES
        for i, (stage, row) in enumerate(zip(names, rows, strict=True)):
            assert abs(row.sum() - 1.0) < 1e-6 and row.min() >= -1e-7
            remain[i] *= max(0.0, row[-1])
            if stage not in chosen and remain[i] <= 0.5:
                chosen.add(stage)
                if kind != "old" or pred == "early":
                    selected[stage] = (phase, seen, ms, row)
        if kind != "old":
            np.testing.assert_allclose(values[:3], remain, atol=1.0e-7)
    return selected


def sequence(row, buf, d, arrays, root, specs):
    t, c, use, rows, moving = arrays
    mode = d["mode"]
    base, kind = mode_pair(mode)
    meta = row["language"]
    assert meta["permit_mode"] == mode and meta["mode"] == base
    d["mode"] = base
    timing(row, buf, d, arrays)
    d["mode"] = mode
    gate = root / specs[kind] if kind in specs else None
    readout = root / PROJECT[d["base"]]
    off = root / "offq/off.npz" if mode == "off" else None
    assert row["gate_tag"] == (digest(gate) if gate else None)
    assert row["weights"] == "896f035a2affad73" and row["readout"] == digest(readout)
    assert row["off"] == (digest(off) if off else None)
    head = translator(mode, readout, gate, off)
    selected = proposals(meta, kind, base)
    assert [k["stage"] for k in row["signals"]] == list(selected) + (
        ["dest"] if meta["turns"][-1]["answer_at"] is not None else []
    )
    n = len(t)
    generation = np.full(n, -1)
    prior = {}
    early = []
    stamps = []
    stages = []
    d.update(trigger=row["gate_tag"], readout=row["readout"], door=[], max_error=0.0)
    for i, (s, h) in enumerate(zip(row["signals"], buf["activations"], strict=True)):
        name = s["stage"]
        assert name not in stages
        stages.append(name)
        at = s["tick"]
        assert 0 <= at <= n and s["ms"] <= s["received"] + 0.001
        assert i == 0 or row["signals"][i - 1]["tick"] <= at
        v, score, proposal = head.read(mode, name, h, prior)
        assert proposal == s["proposal"] and abs(s["score"] - score) < 1e-5
        if v is None:
            assert s["value"] is None
        else:
            np.testing.assert_allclose(v, s["value"], atol=1e-5)
        assert s["active"] == (v is not None and at < n)
        if s["active"]:
            assert t[at, 3] / 1e6 + 0.001 >= s["received"]
            generation[at:] = i
        stamp = {
            "kind": name,
            "tick": at,
            "time": s["ms"],
            "recv": s["received"],
            "step": s["token"],
            "active": s["active"],
        }
        if name == "dest":
            assert at >= T and s["token"] == meta["turns"][-1]["answer_at"]
            assert meta["turns"][-1]["first"] <= s["ms"] <= meta["turns"][-1]["done"]
            d.update(
                candidate=int(np.argmax(v[2:])),
                decision=s["ms"],
                received=s["received"],
            )
            if s["active"]:
                d.update(choice=d["candidate"], choice_at=at)
        else:
            phase, word, ms, p = selected[name]
            assert (
                word == s["token"]
                and ms == s["ms"]
                and np.array_equal(h[:2048], h[2048:])
            )
            if name == "latent":
                recomputed = head.early.predict(h[:2048])
            else:
                recomputed = head.gate.predict(h[:2048])[STAGES.index(name)]
                assert int(p[:-1].argmax()) == proposal
            # The language and motor processes use separate float32 BLAS builds.
            # Compare probabilities numerically and require the same discrete action.
            np.testing.assert_allclose(recomputed, p, atol=1e-5)
            assert np.argmax(recomputed[:-1]) == np.argmax(p[:-1])
            d["max_error"] = max(d["max_error"], float(np.max(abs(recomputed - p))))
            stamp.update(phase=phase, category=int(p[:-1].argmax()))
            if s["active"]:
                early.append(i)
                if "pick" not in d:
                    d.update(
                        pick=int(v[:2].argmax()),
                        pick_active=True,
                        pick_ms=s["received"],
                        pick_tick=at,
                        pick_phase=phase,
                    )
                if v[2:].sum() > 0:
                    d.update(first_goal=int(v[2:].argmax()), first_goal_tick=at)
        stamps.append(stamp)
    d["events"] = stamps
    d["window_count"] = len(meta["gate"])
    assert len(row["denied"]) <= 1
    tentative = [i for i, k in enumerate(stages) if k in ("approach", "latent")]
    for entry in row["denied"]:
        a = entry["tick"]
        j = entry["ref"]
        assert (
            generation[a] == j
            and j in tentative
            and entry["age"] == a - stamps[j]["tick"]
        )
        assert t[a, 2] / 1e6 - 0.001 <= entry["ms"] <= t[a, 3] / 1e6 + 0.001
        if entry["why"] == "timer":
            assert mode in ("timer", "wall") and entry["age"] == 30
        else:
            assert (
                mode in ("edge", "contact", "only", "strict", "hold_site")
                and entry["why"] == "gripper"
            )
            z, k = entry["call"], entry["slot"]
            assert z >= 0 and k >= 0 and c[z, 2] == j
            assert buf["plans"][z, k, 6] > 0 and c[z, 1] <= a
        end = int(next((x for x in range(a + 1, n) if generation[x] != j), n))
        assert (t[a:end, 0] == -1).all()
        generation[a:end] = -1
        d["door"].append(
            {"why": entry["why"], "tick": a, "age": entry["age"], "resume": end}
        )
    assert (generation[use] >= 0).all()
    np.testing.assert_array_equal(generation[use], c[rows, 2])
    # A request may be sent immediately before refusal on that same tick.
    requested = generation.copy()
    for entry in row["denied"]:
        requested[entry["tick"]] = entry["ref"]
    np.testing.assert_array_equal(requested[c[:, 0]], c[:, 2])
    tentative_used = use & np.isin(generation, tentative)
    closed = tentative_used & (buf["actions"][:, 6] > 0)
    if mode in ("edge", "contact", "only", "strict", "hold_site"):
        assert not closed.any()
    if mode in ("timer", "wall") and tentative:
        assert not tentative_used[stamps[tentative[0]]["tick"] + 30 :].any()

    def first(ok):
        indices = np.flatnonzero(ok)
        return round(float(t[indices[0], 3] / 1e6), 4) if indices.size else None

    act = first(moving & np.isin(generation, early))
    decision = d.get("decision")
    d.update(
        started=act,
        moved_before=bool(act is not None and decision is not None and act < decision),
        issued=first(moving & (generation == stages.index("dest")))
        if "dest" in stages
        else None,
        tentative_moves=int(np.sum(tentative_used & moving)),
        tentative_closed=bool(closed.any()),
        grip_command=first(buf["actions"][:, 6] > 0),
        lift_times=[first(buf["checks"][:, 2 + i] > 0) for i in range(2)],
    )
    return d


def collect(
    root,
    q,
    folder,
    mode,
    specs,
    audit="audit",
):
    f = location(q, folder, mode)
    row = read((root / f).with_suffix(".json"))
    assert all(
        row[k] == v for k, v in q.items() if k not in ("question", "item", "audit")
    )
    assert row["kind"] == mode and row["seed"] == 822003 + row["layout"] * 17
    assert row["spread"] == 0.015 and int(row["goal"] >= 3) == q["item"]
    a = read((root / audit / f).with_suffix(".json"))
    assert (
        a["verified"] and a["steps"] == row["steps"] and a["success"] == row["success"]
    )
    for k in ("windows", "colors", "tint", "goal"):
        assert a[k] == q[k]
    assert [light(q["windows"], q["colors"], t) for t in (0, T)] == [
        None,
        q["colors"][0],
    ]
    buf, d = checked(root / f, row)
    d.update(
        held=a["still"],
        last=a["last"],
        layout=q["layout"],
        pair=q["pair"],
        question=hashlib.sha256(q["question"].encode()).hexdigest()[:16],
        windows=q["windows"],
        tint=q["tint"],
        family=q["family"],
        mode=mode,
        base=row["base"],
    )
    with buf:
        arrays = physics(row, buf, d)
        if "language" in row:
            sequence(row, buf, d, arrays, root, specs)
        else:
            assert (
                mode in ("direct", "raw") and row["execute"] == 5 and row["ode"] == 10
            )
            assert row["device"]["openpi"] == "jax" and row["device"]["capacity"] == 200
            assert row["base"] == "openpi"
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--gates", nargs="*", default=[])
    a = p.parse_args()
    trial = [q for q in make(a.split) if a.start <= q["case"] < a.start + a.count]
    specs = dict(x.split("=", 1) for x in a.gates)
    out = {}
    for spec in a.jobs:
        label, folder, mode = spec.split(":")
        assert label not in out and trial
        out[label] = [collect(a.root, q, folder, mode, specs) for q in trial]
        for k in ("base", "weights", "readout", "trigger", "mtp", "effort"):
            assert len({r.get(k) for r in out[label]}) == 1
        print(label, len(trial), sum(r["ok"] for r in out[label]), flush=True)
    save(a.out, out)
