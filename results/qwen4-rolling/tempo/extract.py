"""Audit raw timelines locally. Only numerical measurements and abbreviated source hashes leave this script."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scene import NEUTRAL, frozen


def read(f):
    return json.loads(f.read_text())


def checked(stem, row):
    data = np.load(stem.with_suffix(".npz"), allow_pickle=False)
    k = int(row["goal"] if "goal" in row else row["y"])
    assert 0 <= k <= 4
    actions = data["actions"]
    n = len(actions)
    b = data["checks"]
    s = data["states"]
    assert np.isfinite(actions).all() and np.isfinite(s).all() and len(s) == n + 1
    assert b.shape == (n, 14) and n == row["steps"]

    def first(col):
        w = np.flatnonzero(col)
        return int(w[0]) + 1 if len(w) else -1

    for j in range(5):
        assert (
            first(b[:, 4 + j]) == row["first"][j]
            and first(b[:, 9 + j]) == row["stable"][j]
        )
    lift = first(b[:, 2 + int(k >= 3)])
    stable = row["stable"][k]
    hit = stable > 0
    assert not hit or (lift > 0 and n == stable)
    wrong = [y for y, v in enumerate(row["stable"]) if v > 0 and y != k]
    d = {
        "goal": k,
        "case": row["case"],
        "ok": row["success"],
        "steps": n,
        "lift_tick": lift,
        "first": row["first"][k],
        "wrong": wrong,
        "init": frozen(data["initial"])[:16],
        "reset": frozen(s[0])[:16],
        "actions": frozen(actions)[:16],
    }
    assert d["ok"] == bool(hit and row.get("elapsed_ms", 0) <= 50 * row.get("limit", n))
    return data, d


def quant(a, ms=True):
    if len(a) == 0:
        return []
    return np.quantile(a, [0.5, 0.95, 1]).round(4 if ms else 6).tolist()


def trial(file, readout):
    r = read(file)
    z, d = checked(file, r)
    n = d["steps"]
    t = z["trace"]
    u = z["actions"]
    c = z["calls"]
    p = z["plans"]
    assert t.shape == (n, 6) and len(c) == len(p) == r["calls"]
    assert d["init"] == r["init"][:16] and d["reset"] == r["start"][:16]
    assert z["images"][0] == r["image"]
    assert (np.diff(t[:, 2:], axis=1) >= 0).all()
    assert (t[1:, 2] >= t[:-1, 5]).all()
    assert (t[:, 5] >= (1 + np.arange(n)) * 50000000).all()
    assert abs(r["elapsed_ms"] - t[-1, 5] / 1e6) < 5
    assert int(np.sum(t[:, 4] > (1 + np.arange(n)) * 50000000)) == r["overruns"]
    assert np.all(np.diff(c[:, -4:], axis=1) >= 0)
    assert np.all(c[1:, -4] >= c[:-1, -1])
    s = r.get("signals", [])
    ids = t[:, 0]
    busy = ids >= 0
    assert int(np.sum(~busy)) == r["idle"]
    use = t[busy, :2]
    rows = use[:, 0]
    slot = use[:, 1]
    tick = np.flatnonzero(busy)
    np.testing.assert_array_equal(u[busy], p[rows, slot])
    assert np.all(t[busy, 3] >= c[rows, -1]) and np.all(t[busy, 2] >= c[rows, -2])
    assert np.all(tick >= c[rows, 1]) and np.all(np.diff(rows) >= 0)
    assert np.all(u[~busy, :6] == 0)
    assert np.all(u[~busy, 6] == np.r_[NEUTRAL[6], u[:-1, 6]][~busy])
    assert len({tuple(a) for a in use}) == len(use)
    assert np.all(np.diff(c[:, 0]) > 0)
    framelag = (t[busy, 3] - t[c[rows, 0], 2]) / 1e6
    latent = r.get("project") == "hidden"
    if latent:
        from motor_map import Latent

        decoder = Latent(readout, r["scale"], r["factor"])
        assert decoder.style == r["prompt"] and decoder.cut == r["read_at"]
        if decoder.window:
            from stream_gate import check_log

            measures = r["language"]["rolling"]
            released = check_log(decoder, measures)
            assert (released >= 0) == any(v["stage"] == "pick" for v in s)
            d.update(evidence_count=len(measures), released_at=released)
    if s:
        generation = np.full(n, -1)
        assert len(s) == len(z["activations"])
        for j, (evt, h) in enumerate(zip(s, z["activations"], strict=True)):
            idx = evt["tick"]
            assert 0 <= idx <= n and evt["received"] + 0.0002 >= evt["ms"]
            if evt["active"]:
                assert idx < n and t[idx, 3] / 1e6 + 0.001 >= evt["received"]
                generation[idx:] = j
            code = evt["value"]
            if latent:
                predicted, gap = decoder(evt["stage"], h)
                np.testing.assert_allclose(predicted, code, rtol=2e-4, atol=2e-4)
                assert abs(gap - evt["score"]) < 1e-4
                if evt["stage"] == "pick":
                    assert evt["token"] == (released if decoder.window else decoder.cut)
                    if decoder.window:
                        assert abs(gap - measures[-1][1]) < 1e-4
                        assert (
                            released < r["language"]["thinking"]
                            or not r["language"]["decision_at"]
                        )
                        w = decoder.model_width
                        np.testing.assert_array_equal(
                            h[w:],
                            np.zeros_like(h[:w]) if released > decoder.cut else h[:w],
                        )
                    d["picked_live"] = evt["active"]
                    d["pick_margin"] = evt["score"]
                else:
                    assert evt["token"] == r["language"]["decision_at"]
                    assert evt["token"] >= r["language"]["thinking"] + 1
                    if decoder.model_width == 2048:
                        assert evt["token"] == r["language"]["thinking"] + 1
                    d["max_condition"] = round(float(max(code[2:])), 6)
            if evt["stage"] == "dest":
                target = int(np.argmax(code[2:]))
                if not latent:
                    scores = (readout["head"] @ h).reshape(5, 2).max(1)
                    assert (
                        target == np.argmax(scores)
                        or scores.max() - scores[target] < 1e-4
                    )
                d.update(
                    choice=target,
                    choice_live=bool(
                        evt["active"] and evt["received"] <= 50 * r["limit"]
                    ),
                    answer_ms=evt["ms"],
                    accepted_ms=evt["received"],
                    answer_tick=idx,
                    margin=evt["score"],
                )
            elif evt["stage"] == "pick":
                pickup = int(np.argmax(code[:2]))
                if not latent:
                    assert pickup == int(readout["weight"] @ h + readout["bias"] > 0)
                d.update(pick=pickup, pick_ms=evt["ms"], pick_tick=idx)
            else:
                raise ValueError(evt["stage"])
        assert np.all(generation[busy] == c[rows, 2])
    if "language" in r:
        m = r["language"]
        if latent:
            d.update(
                raw=r.get("raw", False),
                place_monitor=m["place_monitor"],
                project="hidden",
                factor=r["factor"],
                scale=r["scale"],
                minimum=r["minimum"],
                history=r.get("history", 1),
                effort=r.get("effort", "off" if m["off"] else "low"),
            )
        d.update(
            formatted=m["formatted"],
            thinking=m["thinking"],
            first_word_ms=m["first_token"],
            finished_ms=m["finished"],
        )
        if m["formatted"] >= 0 and "choice" in d:
            d["align"] = bool(d["choice"] == m["formatted"])
        d.update(
            base=r.get("base", "qwen4"),
            clear=bool(r.get("flush", False)),
            template=r.get("prompt", "base"),
        )
    d.update(
        family=r["family"],
        pair=r["pair"],
        split=r["split"],
        kind=r["kind"],
        deadline=50 * r["limit"],
        elapsed_ms=r["elapsed_ms"],
        initial_view=r["image"][:16],
        first_ms=r["first_ms"],
        motion_ms=r["movement_ms"],
        first_predicate_ms=r["first_predicate_ms"],
        idle=r["idle"],
        gaps=r["after_start"],
        late=r["overruns"],
        max_late_ms=r["max_late_ms"],
        samples=len(c),
        cadence=quant(np.diff(t[:, 2]) / 1e6),
        frame_to_issue=quant(framelag),
        forward_ms=quant(r["model_ms"]),
        model_ms=r["model_ms"],
    )
    return d


def summary(path):
    r = read(path)
    return {
        k: r[k]
        for k in (
            "episodes",
            "labels",
            "samples",
            "params",
            "steps",
            "seed",
            "bs",
            "nominal",
            "jitter",
            "alternate",
            "rack",
            "only_pairs",
            "intersection",
        )
        if k in r
    }


def labels(root):
    student = {
        k: summary(root / k / "fit.json")
        for k in (
            "fit0",
            "pairpilot",
            "matchpilot",
            "pair1",
            "match1",
            "routeall",
            "teacherall",
        )
    }
    bank = []
    for name in ("teach", "jitter"):
        for f in sorted((root / name).glob("?????/[0-4].json")):
            r = read(f)
            bank.append(
                [r["idx"], r["label"], int(r["success"]), r["steps"], r["initial"][:16]]
            )
    assert len(bank) == 1380
    initials = [a[-1] for a in bank[::5]]
    assert len(set(initials)) == 276
    assert all(y == initials[j // 5] for j, (*_, y) in enumerate(bank))
    examples = []
    for f in sorted((root / "routes").glob("?????/[0-9].json")):
        r = read(f)
        examples.append([r["i"], r["index"], int(r["success"]), r["fork"], r["steps"]])
    return {"fits": student, "demonstrations": bank, "substitutions": examples}


def export(root, dirs, head="read48.npz", require_audit=False, *, check_twins=True):
    results = {}
    for sub in dirs:
        folder = root / sub
        group = []
        stemmap = {}
        for f in sorted(folder.rglob("*.json")):
            if not f.with_suffix(".npz").exists():
                continue
            r = read(f)
            if "at" in r:
                z, d = checked(f, r)
                k = r["at"]
                d.update(at=k)
                key = (d["case"], k, int(d["goal"] >= 3))
                sig = frozen(z["states"][: k + 1])
                if check_twins and key in stemmap:
                    assert stemmap[key] == sig
                stemmap[key] = sig
                d["prefix"] = sig[:16]
            elif "kind" in r:
                if r.get("project") == "hidden":
                    d = trial(f, root / head)
                else:
                    with np.load(root / head) as h:
                        d = trial(f, h)
            else:
                raise ValueError("unexpected result")
            audit = root / "audit" / f.relative_to(root)
            if audit.exists():
                item = read(audit)
                assert (
                    item["verified"]
                    and item["success"] == d["ok"]
                    and d["goal"] == item["goal"]
                )
                d["replay"] = True
                d["after"] = item["last"]
                d["held"] = item["still"]
                d["drift"] = item["max_drift_mm"]
            elif require_audit:
                raise ValueError(str(audit))
            group.append(d)
        assert group, sub
        results[sub] = group
        print(sub, len(group), flush=True)
    return results


def save(output, payload):
    content = (
        json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()
    output.write_bytes(
        gzip.compress(content, mtime=0) if output.suffix == ".gz" else content
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--labels", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--head", default="read48.npz")
    a = p.parse_args()
    bag = export(a.root, a.dirs, a.head, a.audit)
    out = {"runs": bag}
    if a.labels:
        train = labels(a.root)
        hashes = {x[-1] for x in train["demonstrations"]}
        assert all(x["init"] not in hashes for vals in bag.values() for x in vals)
        out["training"] = train
    save(a.out, out)
