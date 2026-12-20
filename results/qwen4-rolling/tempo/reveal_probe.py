"""Intervene on reasoning *before* the identity test or either destination exists.

Never deserialize text into an action. Prefixes used to force the second LM
request live only inside this process. The optional features are the normalized
rows which immediately precede the visible reply, for closed-loop replay.
"""

import argparse
import gzip
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
from ground import Natural
from hazard import Hazard
from motor_map import Latent
from reveal_client import finish, planner
from scene import frozen
from spec_check import flush

# k ^ 1, k ^ 2, and k ^ 4 toggle second photo, facts and late message.
CHECK = ("same", "other", "shuffle", "counter")
ORIGINAL = ("carry", "erase", "movie", "direct_read", "erase_read", "static")


def reorder(q):
    # Preserve every assertion and only change their order.
    pieces = q["early"].split(". ")
    # One pickup, 3 bills or 1 introduction plus 5 relations, then the request.
    lo, hi = (1, 4) if q["family"] == "fee" else (2, 7)
    assert len(pieces) >= hi + 1 and hi - lo >= 3
    before = sorted(pieces)
    pieces[lo:hi] = pieces[lo + 1 : hi] + pieces[lo : lo + 1]
    assert sorted(pieces) == before
    result = ". ".join(pieces)
    assert result != q["early"]
    return result


def read_image(a, q):
    i = q["case"]
    k = q["pair"]
    if a.pilot:
        assert q["split"] == "dev"
        i %= 2
        k %= 2
    path = a.images / q["family"] / f"{i:03d}" / str(k)
    source = json.loads(path.with_suffix(".json").read_bytes())
    assert source["colors"] == q["colors"] and source["tint"] == q["tint"]
    if not a.pilot:
        assert source["layout"] == q["layout"] and source["goal"] == q["goal"]
    with np.load(path.with_suffix(".npz")) as z:
        views = z["samples"].copy()
    assert views.shape == (2, 128, 256, 3)
    return list(views)


def run(a):
    c = Natural("verify")
    gate = Hazard(a.gate)
    head = Latent(a.head, factor=True)
    short = Latent(a.off, factor=True)
    assert not c.ora and short.width == 2048
    tasks = json.loads(a.tasks.read_bytes())
    assert all(t["split"] == ("test" if a.locked else "dev") for t in tasks)
    assert len(set(a.mode)) == len(a.mode)
    rng = random.Random(7540727)
    flush(c)
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [i for i in range(a.start, a.start + a.count)]
    rng.shuffle(jobs)
    for i in jobs:
        dest = a.out / f"{i:03d}.json.gz"
        if dest.is_file():
            continue
        entries = {q["pair"]: q for q in tasks if q["case"] == i}
        assert set(entries) == set(range(8))
        views = {k: read_image(a, q) for k, q in entries.items()}
        frame = views[0][0]
        assert all(np.array_equal(pair[0], frame) for pair in views.values())
        flip = bool(set(a.mode).intersection(CHECK))
        group = {}
        for bit, different in itertools.product(
            [0, 2], [False, True] if flip else [False]
        ):
            q = entries[bit]
            text = reorder(q) if different else q["early"]
            opening = []

            def send(stage, t, n, h, opening=opening):
                assert stage == "latent" and np.array_equal(h[:2048], h[2048:])
                y, _ = gate.proposal(h[:2048])
                opening.append({"pick": int(y[:2].argmax()), "tick": n, "at": t})

            base, row, prefix, _ = planner(
                c, text, frame, a.effort, a.budget, send, gate
            )
            assert len(opening) <= 1 and len(prefix) <= a.budget
            if opening:
                opening[0]["at"] = round((opening[0]["at"] - row["request"]) / 1e6, 2)
            # Count explicit site mentions without recording any generated text.
            text = c.encoder.tok.decode(prefix, skip_special_tokens=True).lower()
            site_count = len(set(re.findall(r"\b(?:rack|stove|cabinet|plate)\b", text)))
            info = dict(
                n=len(prefix),
                written=row["written"],
                answer_boundary=row["cut"],
                duration=round((row["done"] - row["request"]) / 1e6, 3),
                n_sites=site_count,
                **(opening[0] if opening else {}),
            )
            group[bit, different] = (base, prefix, info)
        cuts = min(len(p[1]) for p in group.values())
        if a.length:
            cuts = min(a.length, cuts)
        jobs = list(itertools.product(range(8), a.mode))
        rng.shuffle(jobs)
        runs = []
        features = {}
        for k, mode in jobs:
            q = entries[k]
            base, work, opening = group[k & 2, False]
            chosen = mode
            donor = opening
            if mode in CHECK:
                alternate = (k & 2) ^ (2 if mode in ("other", "counter") else 0)
                _, work, donor = group[alternate, mode in ("shuffle", "counter")]
                work = work[:cuts]
                chosen = "carry"
            reply = []
            work_id = work[:cuts]
            own_id = group[k & 2, False][1][:cuts]
            diff = [
                i
                for i, (aa, bb) in enumerate(zip(own_id, work_id, strict=True))
                if aa != bb
            ]

            def catch(stage, t, n, h, reply=reply):
                assert stage == "dest" and h.shape == (4096,)
                reply.append((t, h))

            r, (verbal, first) = finish(
                c,
                base,
                work,
                q["early"],
                q["late"],
                views[k],
                a.effort,
                chosen,
                a.limit,
                catch,
            )
            answer = margin = latency = None
            assert len(reply) == int(r["answer_at"] is not None)
            if reply:
                stamp, h = reply[0]
                read = short if mode in ("direct_read", "erase_read") else head
                pred, margin = read("dest", h[: read.width])
                margin = round(margin, 6)
                answer = int(pred[2:].argmax())
                latency = round((stamp - r["request"]) / 1e6, 3)
                if a.features:
                    features[f"{mode}_{k}"] = h
            runs.append(
                {
                    "case": i,
                    "photos": [frozen(f)[:16] for f in views[k]],
                    "prefix_changes": len(diff),
                    "first_change": min(diff, default=None),
                    "state": frozen(reply[0][1])[:16] if reply else None,
                    "layout": q["layout"],
                    "pair": k,
                    "mode": mode,
                    "family": q["family"],
                    "goal": q["goal"],
                    "pred": answer,
                    "first": first,
                    "verbal": verbal,
                    "margin": margin,
                    "n": r["written"],
                    "prompt": r["prompt"],
                    "at": r["answer_at"],
                    "arrival": latency,
                    "spent": round((r["done"] - r["request"]) / 1e6, 3),
                    "begin": opening,
                    "source": donor,
                    "retained": len(work)
                    if chosen in ("carry", "direct_read", "static")
                    else 0,
                    "common": cuts,
                    "effort": a.effort,
                    "budget": a.budget,
                    "limit": a.limit,
                    "pilot": a.pilot,
                }
            )
            print(
                i,
                k,
                mode,
                answer,
                q["goal"],
                latency,
                opening.get("pick"),
                cuts,
                flush=True,
            )
        for k in range(8):
            matched = [
                r["prompt"] for r in runs if r["pair"] == k and r["mode"] in CHECK
            ]
            assert len(set(matched)) <= 1
        if a.features:
            np.savez(dest.with_suffix("").with_suffix(".npz"), **features)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(
            gzip.compress(
                json.dumps(runs, sort_keys=True, allow_nan=False).encode(), mtime=0
            )
        )
        tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("tasks", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument(
        "--mode",
        nargs="+",
        choices=CHECK + ORIGINAL,
        default=list(CHECK) + ["carry", "erase"],
    )
    p.add_argument("--head", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--off", type=Path, default=Path("offq/off.npz"))
    p.add_argument("--gate", type=Path, default=Path("hazardNet/0.15-82723.npz"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--locked", action="store_true")
    p.add_argument("--features", action="store_true")
    p.add_argument("--budget", type=int, default=240)
    p.add_argument("--length", type=int)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--effort", default="low", choices=("low", "high"))
    run(p.parse_args())
