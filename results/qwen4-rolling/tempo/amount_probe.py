"""Change just the ones digit of a naturally computed total.

This is only a controlled intervention. The evaluator checks the model's own
calculation after the first request. No text, oracle or parsed quantity is
ever supplied to the motor. The first request does not know the later question.
"""

import argparse
import gzip
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
from amount_tasks import TREATMENTS, make
from ground import Natural
from motor_map import Latent
from reveal_client import finish, planner
from reveal_probe import read_image
from scene import frozen
from spec_check import flush


def matches(q, text):
    """First equation associated with each person and the correct number.
    Require a unique total across people, nearest name, explicit equality,
    and numeric operands on the printed calculation. Do not read later text.
    """
    d = q["audit"]
    names = "|".join(re.escape(n) for n in d["positions"])
    assert len(set(d["costs"].values())) == 3
    last_name = re.compile(r"\b(" + names + r")\b", re.IGNORECASE)
    eq = re.compile(
        r"(?:=|equals\b|comes to\b|is\b|total\b[: ]*)[\s$*~\x60{}()\\:]*?(\d{2})(?!\d)",
        re.IGNORECASE,
    )
    hits = {}
    for m in eq.finditer(text):
        label = [x for x in last_name.finditer(text, 0, m.start())]
        if not label:
            continue
        last = label[-1]
        name = next(n for n in d["positions"] if last[0].lower() == n.lower())
        if name in hits or int(m[1]) != d["costs"][name]:
            continue
        terms = text[last.end() : m.start(1)]
        numbers = list(map(int, re.findall(r"\d+", terms)))
        a, b, c = d["entries"][name]
        full = all(x in numbers for x in (a, b, c))
        reduced = a * b in numbers and c in numbers
        if not (full or reduced) or len(terms) > 230:
            continue
        hits[name] = m.span(1)
    return hits


def versions(c, q, prefix):
    d = q["audit"]
    mid = d["costs"][d["pivot"]]

    def decode(ids):
        return c.encoder.tok.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    text = decode(prefix)
    hits = matches(q, text)
    eligible = len(hits) == 3
    end = len(prefix)
    changed = None
    variants = {}
    why = "incomplete"
    if eligible:
        last = max(k[1] for k in hits.values())
        pos = hits[d["pivot"]][1] - 1
        keep = text[:last]
        indexes = [i for i in range(1, len(prefix) + 1) if decode(prefix[:i]) == keep]
        eligible = False
        why = "boundary"
        if len(indexes) == 1:
            end = indexes[0]
            why = "repetition"
            # There must be no other instance of the selected intermediate quantity.
            if len(re.findall(rf"(?<!\d){mid}(?!\d)", keep)) == 1:
                assert int(keep[pos]) == mid % 10
                why = "tokens"
                for s in (-1, 1):
                    target = (
                        keep[:pos] + str(mid % 10 + s * d["delta"]) + keep[pos + 1 :]
                    )
                    assert len(target) == len(keep)
                    ids = c.encoder.chars(target, allow_special=False)
                    if len(ids) != end or decode(ids) != target:
                        break
                    changes = [j for j in range(end) if ids[j] != prefix[j]]
                    if (
                        len(changes) != 1
                        or changed is not None
                        and changed != changes[0]
                    ):
                        break
                    changed = changes[0]
                    variants[s] = ids
                eligible = len(variants) == 2
                if eligible:
                    why = "yes"
    if not eligible:
        variants = {}
        end = len(prefix)
        changed = None
    versions = {0: prefix[:end], **variants}
    if eligible:
        assert all(
            sum(x != y for x, y in zip(u, v, strict=True)) == 1
            for u, v in itertools.combinations(versions.values(), 2)
        )
        assert len({tuple(v) for v in versions.values()}) == 3
    info = {
        "valid": eligible,
        "reason": why,
        "original": len(prefix),
        "equations": len(hits),
        "position": changed,
        "mentions": len(
            set(
                re.findall(
                    r"\b(?:rack|plate|cabinet|stove)\b",
                    text[:last] if eligible else text,
                    re.IGNORECASE,
                )
            )
        ),
    }
    return versions, info


def evaluate(c, model, q, base, work, views, a):
    sent = []

    def send(stage, t, n, h):
        assert stage == "dest" and h.shape == (4096,)
        sent.append((t, h))

    r, (verbal, first) = finish(
        c, base, work, q["early"], q["late"], views, "high", "carry", a.limit, send
    )
    pred = margin = elapsed = h = None
    assert len(sent) == int(r["answer_at"] is not None)
    if sent:
        t, h = sent[0]
        choice, margin = model("dest", h)
        margin = round(margin, 6)
        pred = int(choice[2:].argmax())
        elapsed = round((t - r["request"]) / 1e6, 3)
    return {
        "state": frozen(h)[:16] if h is not None else None,
        "first": first,
        "verbal": verbal,
        "pred": pred,
        "margin": margin,
        "arrival": elapsed,
        "n": r["written"],
        "prompt": r["prompt"],
        "at": r["answer_at"],
    }, h


def run(a):
    assert a.split == "dev" or a.locked and not a.inspect
    tasks = make(a.split)
    a.pilot = False
    c = Natural("verify")
    assert not c.ora
    head = Latent(a.head, factor=True)
    flush(c)
    a.out.mkdir(exist_ok=True, parents=True)
    jobs = list(range(a.start, a.start + a.count))
    rng = random.Random(3357103)
    rng.shuffle(jobs)
    for i in jobs:
        dest = a.out / f"{i:03d}.json.gz"
        if dest.exists():
            continue
        q = {r["pair"]: r for r in tasks if r["case"] == i}
        assert set(q) == set(range(8))
        if a.inspect:
            # A development-only screen for equation coverage, no closed-loop result.
            path = a.images / ("race" if i % 2 else "fee") / f"{i % 4:03d}" / "0.npz"
            with np.load(path) as z:
                frame = z["samples"][0]
            views = {}
        else:
            views = {k: read_image(a, t) for k, t in q.items()}
            frame = views[0][0]
            assert all(np.array_equal(pair[0], frame) for pair in views.values())
        early = {}
        for k in (0, 2):
            base, row, prefix, _ = planner(
                c, q[k]["early"], frame, "high", a.budget, lambda *args: None, None
            )
            versions0, info = versions(c, q[k], prefix)
            info.update(cut=row["cut"], written=row["written"])
            early[k] = base, versions0, info
            print(
                i,
                k,
                info["reason"],
                info["equations"],
                len(versions0[0]),
                info["original"],
                info["position"],
                flush=True,
            )
        if a.inspect:
            continue
        seq = list(itertools.product(range(8), TREATMENTS))
        rng.shuffle(seq)
        out = {}
        hs = {}
        for k, mode in seq:
            t = q[k]
            bit = k & 2
            base, versions0, info = early[bit]
            z = t["audit"]
            assert t["early"] == q[bit]["early"]
            s = {
                "same": 0,
                "repeat": 0,
                "flip": z["relevant"],
                "placebo": -z["relevant"],
            }[mode]
            if not info["valid"] and s:
                continue
            work = versions0[s]
            numbers, h = evaluate(c, head, t, base, work, views[k], a)
            out[k, mode] = dict(
                case=i,
                layout=t["layout"],
                pair=k,
                mode=mode,
                family=t["family"],
                sign=s,
                photos=[frozen(f)[:16] for f in views[k]],
                prefix_changes=int(bool(s)),
                common=len(work),
                retained=len(work),
                pilot=False,
                goal=t["goal"],
                begin=info,
                source={"n_sites": info["mentions"]},
                work_id=frozen(np.asarray(work, dtype="<i4"))[:16],
                delta=z["delta"],
                effort="high",
                budget=a.budget,
                limit=a.limit,
                **numbers,
            )
            if h is not None:
                hs[f"{mode}_{k}"] = h
            print(
                i, k, mode, numbers["pred"], t["goal"], numbers["arrival"], flush=True
            )
        for k in range(8):
            for mode in TREATMENTS:
                if (k, mode) not in out:
                    r = out[k, "same"]
                    assert not r["begin"]["valid"] and mode in ("flip", "placebo")
                    # A failed calculation is charged as a zero treatment effect.
                    out[k, mode] = {**r, "mode": mode}
                    if f"same_{k}" in hs:
                        hs[f"{mode}_{k}"] = hs[f"same_{k}"]
            assert len({out[k, m]["prompt"] for m in TREATMENTS}) == 1
        records = [out[k] for k in sorted(out)]
        np.savez(a.out / f"{i:03d}.npz", **hs)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(
            gzip.compress(
                json.dumps(records, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
        tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--locked", action="store_true")
    p.add_argument("--budget", type=int, default=240)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--head", type=Path, default=Path("depth/temporal.npz"))
    run(p.parse_args())
