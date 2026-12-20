"""Replay the causal stopping rule and verify the live executions.

Only measurements, IDs and abbreviated hashes are exported. None of the
task generator's evaluative annotations are accessible by the model client.
"""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from contest_tasks import T, make
from hazard import Hazard
from pulse_records import PROJECT, location, physics, reader
from pulse_task import light
from scene import frozen

from extract import checked, read, save

FULL = ("early", "locked", "stale", "cold", "wait")
EARLY = ("early", "stale", "cold")


@lru_cache(maxsize=12)
def gate(path):
    return Hazard(path), hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def timing(row, buf, d, arrays):
    t, _, _, _, _ = arrays
    mode = d["mode"]
    m = row["language"]
    assert m["mode"] == mode and d["base"] == ("ora" if m["ora"] else "qwen4")
    assert m["effort"] in ("high", "low", "off") and (m["effort"] == "off") == (
        mode == "off"
    )
    assert mode in FULL or mode in ("movie", "off")
    assert not m["ora"] or mode == "movie"
    assert row["chunk"] == 4 and len(m["samples"]) == 2
    assert buf["samples"].shape == (2, 128, 256, 3) and row["views"] == [
        frozen(x)[:16] for x in buf["samples"]
    ]
    samples = np.array(m["samples"])
    assert (t[[0, T], 2] / 1e6 <= samples + 0.001).all() and (
        samples <= t[[0, T], 3] / 1e6 + 0.001
    ).all()
    assert samples[0] <= m["begin"] and samples[1] <= m["sent"] <= m["seen"]
    turns = m["turns"]
    assert len(turns) == 1 + (mode in FULL) and turns[-1]["phase"] == 1
    assert turns[0]["first"] == m["first_token"] and m["finished"] >= turns[-1]["done"]
    previous = m["begin"]
    for r in turns:
        assert previous <= r["request"] <= r["first"] <= r["done"]
        previous = r["done"]
        assert 0 < r["written"] <= r["cap"] == (1536 if r["phase"] else 640)
        assert r["cut"] <= r["written"] and r["prompt"] > r["history"]
        if r["phase"]:
            assert r["request"] >= m["seen"]
            if r["answer_at"] is not None:
                assert 0 <= r["cut"] < r["answer_at"] <= r["written"]
        else:
            assert not r["history"] and r["answer_at"] is None
        if r["notify"] is not None:
            assert r["phase"] == 0 and m["seen"] <= r["notify"] <= r["done"]
        if r["ack"] is not None:
            assert r["notify"] <= r["ack"] <= r["done"]
        if r["history"]:
            assert (
                r["phase"] == 1
                and r["history"] == turns[0]["prompt"] + turns[0]["written"]
            )
            assert r["history"] == r["cached"] + 1 and r["cached"] % 4 == 0
            assert turns[0]["cut"] < 0 and turns[0]["ack"] is not None
    assert bool(turns[-1]["history"]) == m["streamed"]
    if mode in FULL:
        early = turns[0]
        fallback = bool(
            early["cut"] >= 0
            or (early["prompt"] + early["written"] - 1) % 4
            or not early["ack"]
        )
        assert m["fallback"] == fallback and m["streamed"] == (
            mode != "cold" and not fallback
        )
    else:
        assert not (m["streamed"] or m["fallback"] or m["gate"] or m["initial"])
    d.update(
        samples=m["samples"],
        delivery=[m["sent"], m["seen"]],
        turns=turns,
        prefix_tokens=sum(r["written"] for r in turns[:-1]),
        total_tokens=sum(r["written"] for r in turns),
        final_tokens=turns[-1]["written"],
        late_after_samples=round(turns[-1]["first"] - samples[1], 4),
        monitor=m["place_monitor"],
        opening=m["opening_site"],
        mtp=m["mtp"],
        effort=m["effort"],
        streamed=m["streamed"],
        fallback=m["fallback"],
        views=row["views"],
        weights=row["weights"],
        finished=m["finished"],
    )


def sequence(row, buf, d, arrays, root, projection, trigger):
    timing(row, buf, d, arrays)
    t, c, use, rows, moving = arrays
    mode = d["mode"]
    m = row["language"]
    n = len(t)
    head, tag = reader(root / (projection or PROJECT[d["base"]]))
    assert tag == row["readout"]
    d["readout"] = tag
    last = head
    if mode == "off":
        last, tag_off = reader(root / "offq/off.npz")
        assert row["off"] == tag_off
    else:
        assert row["off"] is None
    if row["gate_tag"]:
        stop, g_tag = gate(root / trigger)
        assert g_tag == row["gate_tag"]
        d["trigger"] = g_tag
    else:
        assert mode not in FULL and m["ora"]
    alive = 1.0
    entries = m["gate"]
    tracking = []
    for j, (phase, k, ms, seen, p, q) in enumerate(entries):
        assert alive > 0.5 and 0 <= p <= 1 and 0 <= q <= 1 and p + q <= 1.000001
        assert seen == stop.window + j * stop.stride
        turn = m["turns"][phase]
        assert turn["first"] <= ms <= turn["done"] and 0 < k <= turn["written"]
        assert turn["cut"] < 0 or k < turn["cut"]
        assert not j or entries[j - 1][2] <= ms
        if not phase:
            assert k == seen and ms <= m["seen"]
        else:
            assert ms >= m["seen"] and k <= seen <= k + d["prefix_tokens"]
        alive *= max(0.0, 1 - p - q)
        tracking.append([phase, k, ms, seen, round(p, 7), round(q, 7)])
    d["probes"] = tracking
    assert len(m["initial"]) == int(bool(entries))
    d["fixed_gap"] = next(iter(m["initial"]), None)
    if alive <= 0.5:
        phase, k, ms, seen, p, q = entries[-1]
        d.update(
            proposal=int(q > p),
            proposal_time=ms,
            proposal_phase=phase,
            proposal_word=seen,
        )
    generation = np.full(n, -1)
    stages = []
    for j, (signal, h) in enumerate(
        zip(row["signals"], buf["activations"], strict=True)
    ):
        stage = signal["stage"]
        at = signal["tick"]
        assert 0 <= at <= n and signal["ms"] <= signal["received"] + 0.001
        assert stage not in stages and signal["active"] == (at < n)
        stages.append(stage)
        if stage in ("latent", "pick"):
            assert j == 0
            np.testing.assert_array_equal(h[: head.model_width], h[head.model_width :])
            if stage == "latent":
                assert (
                    mode in EARLY
                    and alive <= 0.5
                    and signal["ms"] == d["proposal_time"]
                )
                assert signal["token"] == d["proposal_word"]
                v, gap = stop.proposal(h[:2048])
                np.testing.assert_allclose(
                    stop.predict(h[:2048])[:2], entries[-1][4:], atol=1e-5
                )
                assert int(np.argmax(v[:2])) == d["proposal"]
            else:
                assert (
                    mode == "locked"
                    and signal["token"] == 16
                    and signal["ms"] == entries[0][2]
                )
                v, gap = head("pick", h)
                assert abs(gap - m["initial"][0]) < 0.0001
            d.update(
                pick=int(np.argmax(v[:2])),
                pick_active=signal["active"],
                pick_ms=signal["received"],
                pick_tick=at,
                pick_phase=entries[-1][0],
                pick_word=signal["token"],
                pick_margin=round(abs(gap), 5),
            )
        else:
            assert (
                stage == "dest"
                and at >= T
                and signal["token"] == m["turns"][-1]["answer_at"]
            )
            assert m["turns"][-1]["first"] <= signal["ms"] <= m["turns"][-1]["done"]
            v, gap = last("dest", h[: last.width])
            d.update(
                candidate=int(np.argmax(v[2:])),
                decision=signal["ms"],
                received=signal["received"],
                destination_margin=round(gap, 5),
            )
            if signal["active"]:
                d.update(choice=d["candidate"], choice_at=at)
        np.testing.assert_allclose(v, signal["value"], atol=0.0002, rtol=0.0002)
        assert abs(signal["score"] - gap) < 0.0001
        if signal["active"]:
            assert t[at, 3] / 1e6 + 0.001 >= signal["received"]
            generation[at:] = j
    assert ("latent" in stages) == (mode in EARLY and alive <= 0.5)
    assert ("pick" in stages) == bool(
        mode == "locked" and entries and abs(d["fixed_gap"]) >= 0.15
    )
    assert ("dest" in stages) == (m["turns"][-1]["answer_at"] is not None)
    assert (generation[use] >= 0).all()
    np.testing.assert_array_equal(generation[use], c[rows, 2])
    np.testing.assert_array_equal(generation[c[:, 0]], c[:, 2])
    for stage, field in (
        ("dest", "issued"),
        ("pick", "started"),
        ("latent", "started"),
    ):
        if stage in stages:
            used = np.flatnonzero(moving & (generation == stages.index(stage)))
            d[field] = round(t[used[0], 3] / 1e6, 4) if len(used) else None
    d["moved_before"] = bool(
        d.get("started") is not None
        and d.get("decision") is not None
        and d["started"] < d["decision"]
    )


def collect(
    root,
    q,
    folder,
    mode,
    projection=None,
    trigger="hazardNet/0.15-82723.npz",
    audit="audit",
    pixels=None,
):
    f = location(q, folder, mode)
    row = read((root / f).with_suffix(".json"))
    assert all(
        row[k] == v for k, v in q.items() if k not in ("question", "item", "audit")
    )
    assert row["kind"] == mode and row["seed"] == 744483 + row["layout"] * 17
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
            sequence(row, buf, d, arrays, root, projection, trigger)
            if pixels:
                b = read((root / pixels / f).with_suffix(".json"))
                assert (
                    b["verified"]
                    and b["goal"] == q["goal"]
                    and b["success"] == row["success"]
                )
                assert len(b["sample_errors"]) == 2 and not b["sample_errors"][0]
                d.update(pixel_errors=b["sample_errors"])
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
    p.add_argument("jobs", nargs="+", help="label:folder:mode[:readout[:gate]]")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--pixels")
    a = p.parse_args()
    trial = [q for q in make(a.split) if a.start <= q["case"] < a.start + a.count]
    out = {}
    for arg in a.jobs:
        label, *parts = arg.split(":")
        assert label not in out and trial
        out[label] = [collect(a.root, q, *parts, pixels=a.pixels) for q in trial]
        for k in ("base", "mode", "effort", "mtp", "readout", "weights", "trigger"):
            assert len({x.get(k) for x in out[label]}) == 1
        print(label, len(out[label]), sum(x["ok"] for x in out[label]))
    save(a.out, out)
