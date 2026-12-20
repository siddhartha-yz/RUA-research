"""Offline validation of learned release versus unconditional starting and waiting."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from bag_records import attention, history, timing
from release_read import ITEMS, MARGIN, Forecast
from release_tasks import tasks
from scene import frozen

from extract import read, save


def assess(r, z, d, decoder, tag):
    t, c, n, ticks, which = timing(r, z, d)
    assert r["reader"] == tag and r["weights"] == "732ac7da0d6fd9fb"
    assert (
        r["base"] == ("ora" if decoder.width == 4096 else "qwen4")
        and r["threshold"] == decoder.cutoff
    )
    assert r["mode"] in ("always", "select", "wait", "margin")
    assert r["chunk"] == 4 and r["progress"] == "carry"
    info = r["language"]
    assert info["style"] == decoder.style and info["effort"] == decoder.effort
    assert info["width"] == decoder.width and not info["cached"]
    at = info["marks"]
    assert "open" in at and all(
        0 <= x <= info["finished"] - info["begin"] + 0.01 for x in at.values()
    )
    if info["answer_at"] > 0:
        assert (
            0 <= info["think_end"] < info["answer_at"] <= info["n"]
            and at["open"] <= at["first"] <= at["second"]
        )
    active = np.full(n, -1)
    events = set()
    for j, (e, h) in enumerate(zip(r["signals"], z["activations"], strict=True)):
        k = e["tick"]
        assert 0 <= k <= n and e["ms"] <= e["received"] + 0.001
        kind = e["stage"]
        assert kind not in events
        events.add(kind)
        if kind == "front":
            assert not j and e["token"] == 1 and not h[1].any()
            v, risk = decoder.early(h[0])
            assert abs(e["risk"] - risk) < 0.0001
            assert abs(info["begin"] + at["open"] - e["ms"]) < 0.01
            issued = r["mode"] == "always" or (
                r["mode"] == "select" and risk <= decoder.cutoff
            )
            gap = decoder.margin(h[0])
            if r["mode"] == "margin":
                issued = gap >= MARGIN
            d.update(
                margin=round(gap, 7),
                margin_permit=gap >= MARGIN,
                proposed=ITEMS[int(np.argmax(v[:6]))],
                error_score=round(risk, 6),
                released=e["active"],
                early_ms=e["received"],
                early_tick=k,
            )
        else:
            assert (
                kind == "both" and e["token"] == info["answer_at"] and e["risk"] is None
            )
            assert abs(info["begin"] + at["second"] - e["ms"]) < 0.01
            v = decoder.late(*h)
            issued = True
            if e["active"]:
                d.update(
                    front=ITEMS[int(np.argmax(v[:6]))],
                    second=ITEMS[int(np.argmax(v[6:]))],
                    decision=e["received"],
                    cut=k,
                )
        np.testing.assert_allclose(v, e["value"], atol=1e-4, rtol=1e-4)
        assert bool(e["active"]) == bool(k < n and issued)
        if e["active"]:
            assert t[k, 3] / 1e6 + 0.001 >= e["received"]
            active[k:] = j
    assert ("front" in events) == (info["effort"] != "off")
    assert ("both" in events) == (info["answer_at"] > 0)
    assert (active[ticks] >= 0).all()
    np.testing.assert_array_equal(active[ticks], c[which, 2])
    np.testing.assert_array_equal(active[c[:, 0]], c[:, 2])
    d.update(
        monitor=info["monitor"],
        words=info["n"],
        thought=info["think_end"],
        answer=info["answer_at"],
        prefill_ms=at["open"],
        tokens_in=info["prompt"],
        generation_ms=info["finished"],
        produced=round(info["begin"] + at["second"], 4) if "second" in at else None,
        mode=r["mode"],
        mapper=tag,
        base=r["base"],
        effort=info["effort"],
        style=info["style"],
        mtp=r["mtp"],
        progress=r["progress"],
    )
    attention(r, z, d)


def collect(root, source, head, questions):
    results = []
    decoder = Forecast(root / head)
    key = hashlib.sha256((root / head).read_bytes()).hexdigest()[:16]
    for q in questions:
        folder = Path(source) / str(q["layout"]) / str(q["pair"])
        r = read((root / folder).with_suffix(".json"))
        assert r["mode"] == Path(source).name and r["world"] == "soup"
        assert all(r[k] == q[k] for k in ("pair", "case", "layout", "split"))
        assert r["seed"] == 567013 + 7 * q["layout"]
        assert q["code"] == r["label"] == "".join(map(str, r["targets"]))
        assert r["message"] == frozen(np.frombuffer(q["question"].encode(), dtype="u1"))
        with np.load((root / folder).with_suffix(".npz")) as z:
            d = history(root, folder, z, r)
            assess(r, z, d, decoder, key)
        d.update(
            pair=q["pair"], code=q["code"], layout=q["layout"], text=r["message"][:16]
        )
        results.append(d)
    for k in ("style", "effort", "mtp", "mapper", "mode"):
        assert len({x[k] for x in results}) == 1
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "specs",
        nargs="+",
        help="name:folder/mode:readout.npz, native baselines can use '-' in the last field",
    )
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=24)
    a = p.parse_args()
    qs = [x for x in tasks(a.split) if a.start <= x["case"] < a.start + a.count]
    runs = {}
    for item in a.specs:
        name, src, head = item.split(":")
        assert name not in runs and qs
        if head == "-" or head.startswith(("qlead", "olead", "commit")):
            from bag_records import collect as baseline

            progress = "none" if Path(src).name in ("direct", "raw") else "carry"
            runs[name] = baseline(
                a.root, src, None if head == "-" else head, qs, progress
            )
        else:
            runs[name] = collect(a.root, src, head, qs)
        print(name, len(runs[name]))
    save(a.out, {"split": a.split, "runs": runs})
