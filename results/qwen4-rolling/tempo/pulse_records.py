"""Export causally checked live trials. The output contains no raw thoughts or images."""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from motor_map import Latent
from pulse_task import light, tasks
from scene import NEUTRAL, frozen

from extract import checked, quant, read, save

TIMES = np.array([0, 10, 20, 30, 40])
CONTINUOUS = ("stream", "brief", "role", "stale", "burst", "tape")
PROJECT = {"qwen4": "depth/temporal.npz", "ora": "ora_plain/smooth.npz"}


@lru_cache(maxsize=12)
def reader(path):
    return Latent(path, factor=True), hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def location(q, folder, mode):
    return Path(folder) / mode / q["family"] / f"{q['case']:03d}" / str(q["pair"])


def physics(row, buf, d):
    n = d["steps"]
    t, u, c, p = (buf[k] for k in ("trace", "actions", "calls", "plans"))
    assert TIMES[-1] < n <= row["limit"] == 240
    assert d["init"] == row["init"][:16] and d["reset"] == row["start"][:16]
    assert t.shape == (n, 6) and len(c) == len(p) == row["calls"]
    assert len(u) == len(buf["images"]) == n and row["image"] == buf["images"][0]
    wall = 50000000 * np.arange(1, n + 1)
    assert (np.diff(t[:, 2:], axis=1) >= 0).all() and (t[1:, 2] >= t[:-1, 5]).all()
    assert (t[:, 5] >= wall).all() and -0.001 <= row["elapsed_ms"] - t[-1, 5] / 1e6 < 10
    assert int(np.sum(t[:, 4] > wall)) == row["overruns"]
    assert abs((t[:, 3] - wall + 50000000).max() / 1e6 - row["max_late_ms"]) < 0.001
    assert np.all(np.diff(c[:, -4:], axis=1) >= 0) and (c[1:, -4] >= c[:-1, -1]).all()
    np.testing.assert_allclose(
        (c[:, -2] - c[:, -3]) / 1e6, row["model_ms"], atol=0.00011
    )
    use = t[:, 0] >= 0
    sent = np.flatnonzero(use)
    assert int((~use).sum()) == row["idle"]
    rows, idx = t[use, :2].T
    np.testing.assert_array_equal(u[use], p[rows, idx])
    assert len(set(zip(rows, idx, strict=True))) == len(rows)
    assert (sent >= c[rows, 1]).all() and (t[use, 3] >= c[rows, -1]).all()
    assert (np.diff(c[:, 0]) > 0).all() and (np.diff(rows) >= 0).all()
    assert (u[~use, :6] == 0).all() and (
        u[~use, 6] == np.r_[NEUTRAL[6], u[:-1, 6]][~use]
    ).all()
    assert (idx >= c[rows, -5]).all() and (
        idx < c[rows, -5] + row.get("chunk", 5)
    ).all()
    moving = (np.abs(u[:, :6]) > 1e-5).any(1)
    delta = t[moving, 3] / 1e6
    if len(delta):
        assert abs(delta[0] - row["movement_ms"]) < 0.001
    else:
        assert row["movement_ms"] is None
    wrong = 1 - int(row["goal"] >= 3)
    checks = buf["checks"][:, :4].astype(bool)
    assert row["lift"] == checks[:, 2:].any(0).tolist()
    d.update(
        elapsed=row["elapsed_ms"],
        movement=row["movement_ms"],
        idle=row["idle"],
        motor=quant(row["model_ms"]),
        calls=row["calls"],
        late=row["overruns"],
        worst=row["max_late_ms"],
        image=row["image"][:16],
        age=quant((t[use, 3] - t[c[rows, 0], 2]) / 1e6),
        acted_early=bool(moving[:40].any()),
        wrong_lift=bool(row["lift"][wrong]),
        raised_early=bool(checks[:40, 2:].any()),
        prefix=frozen(buf["states"][:41])[:16],
        hands=frozen(u[:40])[:16],
        sampled_ticks=c[c[:, 0] <= 40, 0].tolist(),
    )
    return t, c, use, rows, moving


def sequence(row, buf, d, arrays, root, projection):
    t, c, use, rows, moving = arrays
    n = len(t)
    mode = d["mode"]
    model = d["base"]
    m = row["language"]
    assert m["mode"] == mode and ("ora" if m["ora"] else "qwen4") == model
    assert m["streamed"] + m["fallback"] == int(mode in CONTINUOUS)
    assert m["effort"] in (("low",) if model == "ora" else ("high", "low"))
    assert row["chunk"] == 4 and row["minimum"] == 0.15
    assert row["views"] == [frozen(frame)[:16] for frame in buf["samples"]]
    assert buf["samples"].shape == (5, 128, 256, 3)
    assert len(m["samples"]) == 5 and len(m["deliveries"]) == 4
    samples = np.array(m["samples"])
    assert (t[TIMES, 2] / 1e6 <= samples + 0.001).all() and (
        samples <= t[TIMES, 3] / 1e6 + 0.001
    ).all()
    for j, r in enumerate(m["deliveries"], 1):
        assert r["sample"] == j and samples[j] <= r["sent"] <= r["received"]
    turns = m["turns"]
    assert 2 <= len(turns) <= 5
    assert turns[0]["first"] == m["first_token"] and turns[-1]["index"] == 4
    previous = m["begin"]
    assert previous >= samples[0]
    for j, r in enumerate(turns):
        assert previous <= r["request"] <= r["first"] <= r["done"]
        previous = r["done"]
        if j > 0:
            assert r["request"] >= m["deliveries"][r["index"] - 1]["received"]
        assert 0 < r["written"] <= r["cap"]
        if r["index"] < 4:
            assert r["index"] == j and r["answer_at"] is None
            if mode in ("burst", "tape"):
                assert 48 <= r["cap"] <= 51 and r["notify"] is None
        if r["history"]:
            prior = turns[j - 1]
            assert r["history"] == prior["history"] + prior["added"] + prior["written"]
            assert r["history"] == r["cached"] + 1
            assert prior["cut"] < 0 and (r["history"] - 1) % 4 == 0
        elif j == 0:
            assert r["cached"] == 0
        else:
            assert r["index"] == 4 and not m["streamed"]
        if r["notify"] is not None:
            assert m["deliveries"][j]["received"] <= r["notify"] <= r["done"]
        if r["interrupted"] is not None:
            assert r["notify"] <= r["interrupted"] <= r["done"]
    assert m["finished"] >= previous and turns[-1]["cap"] == 1536
    assert bool(turns[-1]["history"]) == m["streamed"]
    assert not m["streamed"] or len(turns) == 5
    head, digest = reader(root / (projection or PROJECT[model]))
    assert digest == row["readout"]
    last = head
    if mode == "off":
        last, checksum = reader(root / "offq/off.npz")
        assert row["off"] == checksum
    else:
        assert row["off"] is None
    generation = np.full(n, -1)
    stages = []
    for j, (event, x) in enumerate(
        zip(row["signals"], buf["activations"], strict=True)
    ):
        stage = event["stage"]
        at = event["tick"]
        assert 0 <= at <= n and event["ms"] <= event["received"] + 0.001
        assert stage not in stages
        stages.append(stage)
        if stage == "pick":
            assert mode != "wait" and event["token"] == 16 and j == 0
            assert turns[0]["first"] <= event["ms"] <= turns[0]["done"]
            np.testing.assert_array_equal(x[: head.model_width], x[head.model_width :])
            v, margin = head("pick", x)
            selection = int(np.argmax(v[:2]))
            d.update(
                pick=selection,
                pick_active=event["active"],
                pick_ms=event["received"],
                pick_margin=round(abs(margin), 5),
            )
        else:
            assert stage == "dest" and event["token"] == turns[-1]["answer_at"]
            assert turns[-1]["first"] <= event["ms"] <= turns[-1]["done"] and at >= 40
            v, margin = last("dest", x[: last.width])
            selection = int(np.argmax(v[2:]))
            d.update(
                candidate=selection,
                decision=event["ms"],
                received=event["received"],
                destination_margin=round(margin, 5),
            )
            if event["active"]:
                d.update(choice=selection, choice_at=at)
        np.testing.assert_allclose(v, event["value"], rtol=0.0002, atol=0.0002)
        assert abs(event["score"] - margin) < 0.0001
        assert event["active"] == (
            at < n and (stage == "dest" or abs(margin) >= row["minimum"])
        )
        if event["active"]:
            assert t[at, 3] / 1e6 + 0.001 >= event["received"]
            generation[at:] = j
    assert ("dest" in stages) == (turns[-1]["answer_at"] is not None)
    assert ("pick" in stages) == (mode != "wait" and turns[0]["written"] >= 16)
    assert (generation[use] >= 0).all()
    np.testing.assert_array_equal(generation[use], c[rows, 2])
    np.testing.assert_array_equal(generation[c[:, 0]], c[:, 2])
    index = next((j for j, x in enumerate(stages) if x == "dest"), -2)
    first = np.flatnonzero(moving & (generation == index))
    d.update(
        issued=float(round(t[first[0], 3] / 1e6, 4)) if len(first) else None,
        moved_before=bool(
            d["movement"] is not None
            and d.get("decision") is not None
            and d["movement"] < d["decision"]
        ),
        samples=m["samples"],
        deliveries=m["deliveries"],
        turns=turns,
        prefix_tokens=sum(x["written"] for x in turns[:-1]),
        total_tokens=sum(x["written"] for x in turns),
        final_tokens=turns[-1]["written"],
        late_after_samples=round(turns[-1]["first"] - samples[4], 4),
        monitor=m["place_monitor"],
        opening=m.get("opening_site"),
        mtp=m["mtp"],
        effort=m["effort"],
        streamed=m["streamed"],
        fallback=m["fallback"],
        interrupted=sum(x["interrupted"] is not None for x in turns),
        views=row["views"],
        readout=digest,
        weights=row["weights"],
    )


def collect(root, q, folder, mode, projection=None, audit="audit", pixels=None):
    f = location(q, folder, mode)
    row = read((root / f).with_suffix(".json"))
    assert all(row[k] == v for k, v in q.items() if k not in ("question", "item"))
    assert row["kind"] == mode and row["seed"] == 657133 + 31 * row["layout"]
    assert row["spread"] == 0.015 and int(row["goal"] >= 3) == q["item"]
    a = read((root / audit / f).with_suffix(".json"))
    assert (
        a["verified"] and a["steps"] == row["steps"] and a["success"] == row["success"]
    )
    for k in ("windows", "colors", "tint", "goal"):
        assert a[k] == q[k]
    seen = [light(q["windows"], q["colors"], t) for t in TIMES]
    assert seen == [None, q["colors"][0], None, q["colors"][1], None]
    buf, d = checked(root / f, row)
    d.update(
        held=a["still"],
        last=a["last"],
        layout=q["layout"],
        pair=q["pair"],
        question=hashlib.sha256(q["question"].encode()).hexdigest()[:16],
        windows=q["windows"],
        tint=q["tint"],
        mode=mode,
        base=row["base"],
    )
    with buf:
        arrays = physics(row, buf, d)
        if "language" in row:
            sequence(row, buf, d, arrays, root, projection)
            if pixels:
                b = read((root / pixels / f).with_suffix(".json"))
                assert (
                    b["verified"]
                    and b["goal"] == q["goal"]
                    and b["success"] == row["success"]
                )
                assert len(b["sample_errors"]) == 5 and not b["sample_errors"][0]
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
    p.add_argument("jobs", nargs="+", help="label:folder:mode[:readout]")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--pixels")
    a = p.parse_args()
    trial = [q for q in tasks(a.split) if a.start <= q["case"] < a.start + a.count]
    out = {}
    for arg in a.jobs:
        label, *parts = arg.split(":")
        assert label not in out and trial
        out[label] = [collect(a.root, q, *parts, pixels=a.pixels) for q in trial]
        for k in ("base", "mode", "effort", "mtp", "readout", "weights"):
            assert len({x.get(k) for x in out[label]}) == 1
        print(label, len(out[label]), sum(x["ok"] for x in out[label]))
    save(a.out, {"split": a.split, "runs": out})
