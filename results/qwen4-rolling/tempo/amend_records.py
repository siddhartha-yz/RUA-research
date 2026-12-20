"""Check physical replays, intermediate decisions, their timestamps and the commands actually issued."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from amend_tasks import KINDS, generate
from motor_map import Latent
from scene import NEUTRAL, frozen

from extract import checked, quant, read, save

Q = "depth/smooth.npz"
ORA = "ora_plain/smooth.npz"
D = "offq/off.npz"
MAIN = {
    "role": ("change_role", "role", Q),
    "fresh": ("change_fresh", "fresh", Q),
    "off": ("change_serial", "serial", D),
    "brief": ("change_brief", "brief", Q),
    "ora": ("change_ora", "brief", ORA),
    "direct": ("change_pi", "direct", None),
    "raw": ("change_pi", "raw", None),
}
DEV = {
    "stream": ("upc1", "stream", Q),
    "fresh_early": ("upf1", "fresh", Q),
    "role_early": ("upr1", "role", Q),
    "brief_early": ("upb1", "brief", Q),
    "brief_mask": ("upb2", "brief", Q),
    "role_mask": ("upr2", "role", Q),
    "fresh_mask": ("upf2", "fresh", Q),
    "brief_mask_gate": ("upb3", "brief", Q),
    "brief_mask_carry": ("upb4", "brief", Q),
    "ora": ("upo1", "brief", ORA),
    "off": ("upoff", "serial", D),
    "direct": ("upp1", "direct", None),
    "raw": ("upp1", "raw", None),
    "role": ("upj1", "role", Q),
    "fresh": ("upj2", "fresh", Q),
}


@lru_cache(maxsize=8)
def interface(file):
    return Latent(file, factor=True)


def keys(q, mode):
    return (
        Path(f"{mode}-t{q['when']}") / q["family"] / f"{q['case']:03d}" / str(q["pair"])
    )


def basic(d, z, r):
    t, u, c, p = (z[k] for k in ("trace", "actions", "calls", "plans"))
    n = d["steps"]
    assert n <= r["limit"] == 240 and t.shape == (n, 6)
    assert len(c) == len(p) == r["calls"] and len(u) == n
    q = r["when"]
    assert t[q, 2] / 1e6 - 0.001 <= r["reveal_ms"] <= t[q, 3] / 1.0e6 + 0.001
    assert d["init"] == r["init"][:16] and d["reset"] == r["start"][:16]
    assert r["image"] == z["images"][0]
    wall = 50000000 * np.arange(1, n + 1)
    assert (np.diff(t[:, 2:], axis=1) >= 0).all() and (t[1:, 2] >= t[:-1, 5]).all()
    assert (t[:, 5] >= wall).all() and -0.001 <= r["elapsed_ms"] - t[-1, 5] / 1e6 < 10
    assert int(np.sum(t[:, 4] > wall)) == r["overruns"]
    assert np.all(np.diff(c[:, -4:], axis=1) >= 0) and (c[1:, -4] >= c[:-1, -1]).all()
    np.testing.assert_allclose(
        (c[:, -2] - c[:, -3]) / 1.0e6, r["model_ms"], atol=0.0001
    )
    sel = t[:, 0] >= 0
    emitted = np.flatnonzero(sel)
    assert int((~sel).sum()) == r["idle"]
    rows, idx = t[sel, :2].T
    np.testing.assert_array_equal(u[sel], p[rows, idx])
    assert len(set(zip(rows, idx, strict=True))) == len(rows)
    assert (emitted >= c[rows, 1]).all() and (t[sel, 3] >= c[rows, -1]).all()
    assert (np.diff(c[:, 0]) > 0).all() and (np.diff(rows) >= 0).all()
    assert (u[~sel, :6] == 0).all() and (
        u[~sel, 6] == np.r_[NEUTRAL[6], u[:-1, 6]][~sel]
    ).all()
    assert (idx >= c[rows, -5]).all() and (idx < c[rows, -5] + r.get("chunk", 5)).all()
    nonzero = (np.abs(u[:, :6]) > 1e-5).any(1)
    delta = t[nonzero, 3] / 1.0e6
    assert bool(len(delta)) == (r["movement_ms"] is not None)
    if len(delta):
        assert abs(delta[0] - r["movement_ms"]) < 0.001
    other = 1 - int(r["goal"] >= 3)
    touch = z["checks"][:, :4]

    def first(col):
        a = np.flatnonzero(col)
        return int(a[0]) + 1 if len(a) else None

    assert r["lift"] == touch[:, 2:].astype(bool).any(0).tolist()
    d.update(
        when=q,
        was=r["was"],
        old=r["old"],
        change=r["change"],
        layout=r["layout"],
        pair=r["pair"],
        family=r["family"],
        mode=r["mode"],
        base=r["base"],
        elapsed=r["elapsed_ms"],
        movement=r["movement_ms"],
        message=r["reveal_ms"],
        idle=r["idle"],
        motor=quant(r["model_ms"]),
        calls=r["calls"],
        late=r["overruns"],
        worst=r["max_late_ms"],
        image=r["image"][:16],
        age=quant((t[sel, 3] - t[c[rows, 0], 2]) / 1e6),
        prefix=frozen(z["states"][: q + 1])[:16],
        hands=frozen(u[:q])[:16],
        acted_early=bool(np.any(nonzero[:q])),
        first_touch=first(touch.any(1)),
        wrong_lift=first(touch[:, other + 2]),
        touch_before=bool(touch[:q, :2].any()),
        ticks_before=int(sel[:q].sum()),
        prior_lift=bool(touch[:q, 2:].any()),
        same_goal=r["was"] == r["goal"],
    )
    return t, c, sel, emitted, rows


def language(r, z, d, arrays, head):
    t, c, sel, emitted, rows = arrays
    m = r["language"]
    q = r["when"]
    n = len(t)
    assert r["views"] == [frozen(v) for v in z["seen"]] and len(r["views"]) == 2
    assert m["mode"] == r["mode"] and bool(m["off"]) == (r["effort"] == "off")
    begin, after = m["turns"]
    assert (
        r["reveal_ms"]
        <= m["update_sent"]
        <= m["arrived"]
        <= after["request"]
        <= m["first_after"]
    )
    assert after["first"] == m["first_after"] and begin["first"] == m["first_token"]
    assert begin["done"] <= after["request"] and m["finished"] >= after["done"]
    assert begin["cached"] == 0 and m["decision_at"] == after["answer_at"]
    if m["active"]:
        assert m["mode"] in ("role", "stream") and m["interrupted"] and m["alert"]
        assert not m["pre_complete"] and m["interrupted"] >= m["notify"] >= m["arrived"]
        assert (
            after["history"] == begin["added"] + begin["written"] == after["cached"] + 1
        )
    else:
        assert after["history"] == 0 and after["cached"] == 0
    if r["mode"] == "brief":
        assert begin["written"] <= 16 and not m["active"]
    d.update(
        reuse=m["active"],
        alert=m["alert"],
        before=begin["written"],
        completed=m["pre_complete"],
        second_words=after["written"],
        reason=after["thinking"],
        answer_at=after["answer_at"],
        original_prompt=begin["added"],
        updated_prompt=after["added"],
        cached=after["cached"],
        second_start=after["request"],
        first_new=m["first_after"],
        original_stop=begin["done"],
        update_received=m["arrived"],
        time_to_first=round(m["first_after"] - r["reveal_ms"], 4),
        monitor=m["place_monitor"],
        first_response=m["first_token"],
        revised_image=r["views"][1][:16],
        policy=r["policy"],
        effort=r["effort"],
        early=r.get("early"),
        threshold=r["minimum"],
        interrupted=m["interrupted"],
        thinking_at_change=bool(
            begin["done"] > r["reveal_ms"] and not begin["complete"]
        ),
    )
    output = np.full(n, -1)
    if r["policy"] == "hold":
        output[q:] = -2
    for j, (ev, x) in enumerate(zip(r["signals"], z["activations"], strict=True)):
        stage = ev["stage"]
        pre = stage in ("start", "old")
        is_pick = stage in ("start", "pick")
        at = ev["tick"]
        assert 0 <= at <= n and ev["ms"] <= ev["received"] + 0.001
        assert pre or at >= q
        assert bool(ev["stale"]) == (pre and at >= q)
        if is_pick:
            assert ev["token"] == 16 and np.array_equal(
                x[: head.model_width], x[head.model_width :]
            )
        else:
            assert ev["token"] == (begin if pre else after)["answer_at"]
        v, score = head("pick" if is_pick else "dest", x)
        assert abs(ev["score"] - score) < 0.0001
        np.testing.assert_allclose(v, ev["value"], rtol=0.0002, atol=0.0002)
        threshold = r["early"] if pre and r.get("early") is not None else r["minimum"]
        can_send = not is_pick or (
            (pre or r["policy"] != "final") and abs(score) >= threshold
        )
        assert ev["active"] == (at < n and not ev["stale"] and can_send)
        selection = int(np.argmax(v[:2] if is_pick else v[2:]))
        assert stage not in d.get("signals", {})
        d.setdefault("signals", {})[stage] = [
            at,
            selection,
            ev["active"],
            ev["received"],
            ev["score"],
        ]
        if ev["active"]:
            assert t[at, 3] / 1.0e6 + 0.001 >= ev["received"]
            end = q if pre and r["policy"] == "hold" else n
            output[at:end] = j
            if pre:
                d.setdefault("original", selection if is_pick else int(selection >= 3))
            elif is_pick:
                d.update(item=selection, item_at=at)
            else:
                d.update(
                    choice=selection,
                    choice_at=at,
                    ms=ev["received"],
                    delay=round(ev["received"] - r["reveal_ms"], 4),
                    available=round(ev["ms"] - r["reveal_ms"], 4),
                )
    assert (output[sel] >= 0).all()
    np.testing.assert_array_equal(output[sel], c[rows, 2])
    np.testing.assert_array_equal(output[c[:, 0]], c[:, 2])
    moving = (np.abs(z["actions"][:, :6]) > 1e-5).any(1)
    old = 0
    active = []
    for i, g in zip(emitted, output[sel], strict=True):
        if i < q:
            continue
        stage = r["signals"][g]["stage"]
        if stage in ("old", "start"):
            old += 1
        elif moving[i]:
            active.append(i)
    d["sent_previous"] = old
    d["first_new_command"] = (
        round(float(t[active[0], 3] / 1e6 - r["reveal_ms"]), 4) if active else None
    )
    d["moves_before_update_answer"] = sum(
        int(i < d.get("choice_at", n)) for i in active
    )
    if r["policy"] == "hold":
        assert old == 0


def baseline(r, z, d, arrays):
    t, c, _, emitted, rows = arrays
    assert (
        r["device"]["openpi"] == "jax"
        and r["device"]["capacity"] == 200
        and r["execute"] == 5
    )
    stale = r["stale"]
    if stale >= 0:
        assert stale not in rows and c[stale, 0] < r["when"] <= c[stale, 1]
    assert np.all((c[rows, 0] < r["when"]) == (emitted < r["when"]))
    active = [
        i
        for i in emitted
        if i >= r["when"] and np.any(np.abs(z["actions"][i, :6]) > 1e-5)
    ]
    d.update(
        sent_previous=0,
        discarded=stale >= 0,
        first_new_command=round(float(t[active[0], 3] / 1e6 - r["reveal_ms"]), 4)
        if active
        else None,
    )


def collect(root, q, spec):
    folder, mode, readout = spec
    f = (
        folder / keys(q, mode)
        if isinstance(folder, Path)
        else Path(folder) / keys(q, mode)
    )
    r = read((root / f).with_suffix(".json"))
    assert all(
        q[k] == r[k]
        for k in (
            "family",
            "case",
            "pair",
            "when",
            "goal",
            "was",
            "layout",
            "old",
            "change",
            "split",
        )
    )
    assert r["mode"] == mode and r["seed"] == 829235 + 7 * r["layout"]
    assert r["spread"] == (0.015 if q["split"] == "test" else 0.0)
    audit = read((root / "audit" / f).with_suffix(".json"))
    assert audit["verified"] and audit["goal"] == q["goal"]
    assert r["success"] == audit["success"] and r["steps"] == audit["steps"]
    z, d = checked(root / f, r)
    d["held"] = audit["still"]
    d["last"] = audit["last"]
    if r["success"]:
        extra = read((root / "durable" / f).with_suffix(".json"))
        assert d["held"] == extra["passing"] and d["last"] == extra["final"]
        d.update(retained=extra["site"] == 50, recontact=bool(extra["touch"]))
    with z:
        try:
            arrays = basic(d, z, r)
            if readout:
                language(r, z, d, arrays, interface(root / readout))
            else:
                baseline(r, z, d, arrays)
        except Exception:
            print("failed validation", f, flush=True)
            raise
    return d


def suite(section, name):
    dev = section == "dev"
    return generate(
        section,
        6 if dev else 12,
        KINDS,
        (20,) if dev and name not in ("role", "fresh") else (20, 36),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--section", choices=("test", "dev"), default="test")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    plan = DEV if a.section == "dev" else MAIN
    data = {}
    for k in a.only or plan.keys():
        data[k] = [collect(a.root, d, plan[k]) for d in suite(a.section, k)]
        print(k, len(data[k]), sum(v["ok"] for v in data[k]), flush=True)
    save(a.out, {"split": a.section, "runs": data})
