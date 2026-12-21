"""Independent timing, causal-boundary, activation and command checks for the late-message trials."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from contest_records import gate
from pulse_records import PROJECT, location, physics, reader
from pulse_task import light
from reveal_tasks import UPDATE, make
from scene import frozen

from extract import checked, read, save


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()[:16]


def sequence(row, buf, d, arrays, root, projection, trigger):
    t, c, use, rows, moving = arrays
    n = len(t)
    m = row["language"]
    assert row["kind"] == m["mode"] and ("ora" if m["ora"] else "qwen4") == row["base"]
    assert row["effort"] == m["effort"] and row["chunk"] == 4
    assert d["early"] == m["input_hash"] and d["late_msg"] == m["update_hash"]
    assert buf["samples"].shape == (2, 128, 256, 3)
    assert row["views"] == [frozen(x)[:16] for x in buf["samples"]]
    samples = np.array(m["samples"])
    assert samples.shape == (2,) and (t[[0, UPDATE], 2] / 1e6 <= samples + 0.001).all()
    assert (samples <= t[[0, UPDATE], 3] / 1e6 + 0.001).all()
    assert samples[0] <= m["begin"] and samples[1] <= m["sent"] <= m["seen"]
    a, b = m["turns"]
    assert a["phase"] == 0 and b["phase"] == 1
    assert a["first"] == m["first_token"]
    assert (
        m["begin"]
        <= a["request"]
        <= a["done"]
        <= m["seen"]
        <= b["request"]
        <= b["done"]
        <= m["finished"]
    )
    for r, cap in ((a, row["budget"]), (b, row["max_final"])):
        assert (
            r["request"] <= r["first"] <= r["done"]
            and not r["cached"]
            and not r["history"]
        )
        assert r["cut"] <= r["written"] <= r["cap"] == cap and r["written"] > 0
    assert a["answer_at"] is None and (
        b["answer_at"] is None or 0 <= b["cut"] < b["answer_at"] <= b["written"]
    )
    assert 0 <= m["private_length"] <= (a["cut"] - 1 if a["cut"] > 0 else a["written"])
    copied = (
        m["private_length"] if row["kind"] in ("carry", "direct_read", "static") else 0
    )
    assert b["prompt"] - copied > a["prompt"] + 70
    d.update(
        views=row["views"],
        samples=m["samples"],
        delivery=[m["sent"], m["seen"]],
        turns=[a, b],
        prefix_tokens=a["written"],
        total_tokens=a["written"] + b["written"],
        final_tokens=b["written"],
        retained=copied,
        private_length=m["private_length"],
        late_after_samples=round(b["first"] - samples[-1], 4),
        monitor=m["place_monitor"],
        opening=m["opening_site"],
        effort=m["effort"],
        mtp=row["mtp"],
        weights=row["weights"],
        finished=m["finished"],
        fallback=False,
        streamed=False,
    )
    normal, d["readout"] = reader(root / (projection or PROJECT[d["base"]]))
    assert d["readout"] == row["readout"]
    final = normal
    if row["kind"] in ("direct_read", "erase_read", "movie_off"):
        final, tag = reader(root / "offq/off.npz")
        assert tag == row["off"] and b["cut"] == 0
    else:
        assert row["off"] is None
    alive = 1.0
    tracking = []
    fixed = row.get("fixed", m["ora"])
    assert fixed == (not row["gate_tag"]) and (fixed or not m["ora"])
    d["fixed"] = fixed
    if row["gate_tag"]:
        g, d["trigger"] = gate(root / trigger)
        assert row["gate_tag"] == d["trigger"] and not m["ora"]
        for j, (phase, k, ms, seen, p, q) in enumerate(m["gate"]):
            assert not phase and k == seen == g.window + j * g.stride
            assert (a["cut"] < 0 or seen < a["cut"]) and seen <= a["written"]
            assert a["first"] <= ms <= a["done"] and (not j or tracking[-1][1] <= ms)
            assert 0 <= p <= 1 and 0 <= q <= 1 and p + q <= 1.000001 and alive > 0.5
            alive *= max(0.0, 1 - p - q)
            tracking.append([seen, ms, round(p, 7), round(q, 7)])
        if alive <= 0.5:
            d.update(proposal=int(q > p), proposal_time=ms, proposal_word=k)
        else:
            avail = a["written"] if a["cut"] < 0 else a["cut"] - 1
            assert len(tracking) == max(0, (avail - g.window) // g.stride + 1)
    else:
        assert fixed and not m["gate"]
    d["probes"] = tracking
    gen = np.full(n, -1)
    stages = []
    for j, (e, h) in enumerate(zip(row["signals"], buf["activations"], strict=True)):
        name = e["stage"]
        at = e["tick"]
        assert name not in stages and 0 <= at <= n and e["active"] == (at < n)
        assert e["ms"] <= e["received"] + 0.001
        stages.append(name)
        if name == "dest":
            assert e["token"] == b["answer_at"] and b["first"] <= e["ms"] <= b["done"]
            assert at >= UPDATE
            v, gap = final(name, h[: final.width])
            d.update(
                candidate=int(v[2:].argmax()),
                decision=e["ms"],
                received=e["received"],
                destination_margin=round(gap, 5),
            )
            if e["active"]:
                d.update(choice=d["candidate"], choice_at=at)
        else:
            assert j == 0 and a["first"] <= e["ms"] <= a["done"]
            np.testing.assert_array_equal(
                h[: normal.model_width], h[normal.model_width :]
            )
            if name == "latent":
                assert (
                    alive <= 0.5
                    and e["token"] == d["proposal_word"]
                    and e["ms"] == d["proposal_time"]
                )
                v, gap = g.proposal(h[:2048])
                np.testing.assert_allclose(
                    g.predict(h[:2048])[:2], m["gate"][-1][4:], atol=1e-5
                )
                assert int(v[:2].argmax()) == d["proposal"]
            else:
                assert fixed and name == "pick" and e["token"] == 16
                v, gap = normal(name, h)
            d.update(
                pick=int(v[:2].argmax()),
                pick_active=e["active"],
                pick_ms=e["received"],
                pick_tick=at,
                pick_phase=0,
                pick_word=e["token"],
                pick_margin=round(abs(gap), 5),
            )
        np.testing.assert_allclose(v, e["value"], rtol=0.0002, atol=0.0002)
        assert abs(gap - e["score"]) < 0.0001
        if e["active"]:
            assert t[at, 3] / 1e6 + 0.001 >= e["received"]
            gen[at:] = j
    assert ("latent" in stages) == (alive <= 0.5)
    assert ("pick" in stages) == (
        fixed and a["written"] >= 16 and not 0 <= a["cut"] <= 16
    )
    assert ("dest" in stages) == (b["answer_at"] is not None)
    assert (gen[use] >= 0).all()
    np.testing.assert_array_equal(gen[use], c[rows, 2])
    np.testing.assert_array_equal(gen[c[:, 0]], c[:, 2])
    for j, stage in enumerate(stages):
        idx = np.flatnonzero(moving & (gen == j))
        key = "issued" if stage == "dest" else "started"
        d[key] = round(t[idx[0], 3] / 1e6, 4) if len(idx) else None
    d["moved_before"] = bool(
        d.get("started") is not None
        and d.get("decision") is not None
        and d["started"] < d["decision"]
    )


def collect(root, q, folder, mode, projection=None, trigger="hazardNet/0.15-82723.npz"):
    f = location(q, folder, mode)
    r = read((root / f).with_suffix(".json"))
    a = read((root / "audit" / f).with_suffix(".json"))
    for key in (
        "layout",
        "family",
        "pair",
        "case",
        "split",
        "goal",
        "windows",
        "colors",
        "tint",
    ):
        assert r[key] == q[key]
    assert (
        r["spread"] == 0.015
        and r["kind"] == mode
        and r["seed"] == 544983 + r["layout"] * 23
    )
    assert a["verified"] and all(
        a[key] == r[key]
        for key in ("steps", "success", "goal", "windows", "colors", "tint")
    )
    assert [light(r["windows"], r["colors"], t) for t in (0, UPDATE)] == [
        None,
        r["colors"][0],
    ]
    buf, d = checked(root / f, r)
    d.update(
        held=a["still"],
        last=a["last"],
        layout=q["layout"],
        pair=q["pair"],
        question=digest(q["question"]),
        family=q["family"],
        mode=mode,
        base=r["base"],
        early=digest(q["early"]),
        late_msg=digest(q["late"]),
        windows=q["windows"],
        tint=q["tint"],
        color=q["colors"][0],
    )
    with buf:
        arrays = physics(r, buf, d)
        if "language" in r:
            sequence(r, buf, d, arrays, root, projection, trigger)
        else:
            assert (
                mode in ("direct", "raw")
                and r["execute"] == 5
                and r["ode"] == 10
                and r["base"] == "openpi"
            )
            assert r["device"]["openpi"] == "jax" and r["device"]["capacity"] == 200
            d.update(
                message_active=int(
                    next((x for x in buf["calls"][:, 0] if x >= UPDATE), -1)
                )
            )
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--amount", action="store_true")
    a = p.parse_args()
    if a.amount:
        from amount_tasks import make as generator
    else:
        generator = make
    trial = [q for q in generator(a.split) if a.start <= q["case"] < a.start + a.count]
    out = {}
    for arg in a.jobs:
        label, *parts = arg.split(":")
        assert label not in out and trial
        out[label] = [collect(a.root, q, *parts) for q in trial]
        for k in ("base", "mode", "effort", "mtp", "weights", "readout", "trigger"):
            assert len({r.get(k) for r in out[label]}) == 1
        print(label, len(out[label]), sum(r["ok"] for r in out[label]))
    save(a.out, out)
