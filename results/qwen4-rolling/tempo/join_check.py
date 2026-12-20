"""Check whether joining a frame is numerically consistent with a cold prefill.

Use only development data. Four boundary types isolate the presence of an image
before or after the join. Limit 1 exercises a pure prefill + one returned (not
yet consumed) token. Longer prefixes exercise the aligned decode pause. Save
neither token streams, images, model tensors nor intermediate text.
"""

import argparse
import json
import os
import uuid
from pathlib import Path

import numpy as np
from ground import Natural
from insert import event_module, rpc
from pulse_client import OPEN, VISION, update
from spec_check import flush
from verify_rows import load_head


def one(c, q, frames, media0, media1, depth, offset):
    left = c.tokenize(q["question"] + "\n" + OPEN, "high")
    right = update(c, "stream", 1, "high")

    def remove(ids):
        k = ids.index(VISION[1]) - 1
        assert ids[k : k + 3] == VISION
        return ids[:k] + ids[k + 3 :]

    if not media0:
        left = remove(left)
    if not media1:
        right = remove(right)
    # Pad the user text so first prefill ends at a complete page.
    if depth == 1:
        k = -(len(left) + 71 * int(media0)) % 4
        left[-len(c.forms["high"][1]) : -len(c.forms["high"][1])] = c.encoder.chars(
            " Pad" * k, allow_special=False
        )
        assert (len(left) + 71 * int(media0)) % 4 == 0
    before = [frames[0]] if media0 else []
    after = [frames[1]] if media1 else []
    gate = event_module()
    page = gate.connect()
    key = uuid.uuid4().hex
    flush(c)
    assert (
        rpc(c, "open_session", capacity_of_str_len=8192, session_id=key, streaming=True)
        == key
    )
    gate.bind(page, key)
    spec = os.environ.get("TEMPO_MTP") == "1"
    d = {
        "case": q["case"],
        "pair": q["pair"],
        "depth": depth,
        "media0": media0,
        "media1": media1,
        "mtp": spec,
        "trial": offset,
    }
    try:
        params = {"session_params": {"id": key}, "cache_salt": key}
        orig = {}
        sent = None
        for _, seq, _h in c.stream(
            left, before, 1 if depth == 1 else 384, measure=orig, **params
        ):
            if not sent and depth > 1 and len(seq) >= depth:
                sent = gate.notify(page)
        ack = gate.ack(page)
        page[0] = 0
        assert orig["prompt"] == len(left) + 71 * len(before) and not orig["cached"]
        d.update(written=len(seq), prefix=orig["prompt"] + len(seq) - 1)
        if depth > 1 and not ack:
            return dict(d, ended=True), None
        if depth > 1:
            assert d["prefix"] % 4 == 0 and ack[0] == sent and ack[2] == len(seq)
        b = {}
        ((_, warm, h1),) = c.stream(right, after, 1, measure=b, **params)
        assert b["prompt"] == d["prefix"] + 1 + len(right) + 71 * len(after)
        d.update(cached=b["cached"], prompt=b["prompt"])
    finally:
        page[0] = 0
        page.close()
        rpc(c, "close_session", session_id=key)
    flush(c)
    cold_t = {}
    ((_, cold, h2),) = c.stream(
        left + seq + right,
        before + after,
        1,
        measure=cold_t,
        cache_salt=uuid.uuid4().hex,
    )
    assert cold_t["prompt"] == b["prompt"] and not cold_t["cached"]

    def cos(u, v):
        u, v = u.astype("d"), v.astype("d")
        return round(float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))), 8)

    d.update(ended=False, same_token=bool(warm[0] == cold[0]), cos=cos(h1, h2))
    if offset < 2:
        ((_, _, h3),) = c.stream(
            left + seq + right, before + after, 1, cache_salt=uuid.uuid4().hex
        )
        d["repeat"] = cos(h2, h3)
    return d, np.stack([h1, h2])


def run(a):
    import torch

    c = Natural("verify")
    q = json.loads(a.tasks.read_bytes())
    trials = [t for t in q if 1 <= t["case"] <= 4 and t["pair"] == (t["case"] + 1) % 4]
    assert all(t["split"] == "dev" for t in trials)
    out = []
    buf = []
    for i, t in enumerate(trials[: a.count]):
        with np.load(
            a.images / t["family"] / f"{t['case']:03d}" / f"{t['pair']}.npz"
        ) as z:
            frames = z["samples"]
        for m, n in [(a, b) for a in [False, True] for b in [False, True]]:
            for dep in a.depth:
                d, b = one(c, t, frames, m, n, dep, i)
                print(
                    i,
                    int(m),
                    int(n),
                    dep,
                    d.get("prefix"),
                    d.get("cached"),
                    d.get("cos"),
                    d.get("same_token"),
                    flush=True,
                )
                out.append(d)
                buf.append(b)
    head = load_head()
    for d, y in zip(out, buf, strict=True):
        if y is None:
            continue
        x = torch.as_tensor(y, device="cuda", dtype=head.dtype)
        p, q = (x @ head.T).float().softmax(1)
        d["tv"] = round(float((p - q).abs().sum() / 2), 7)
    a.out.write_text(json.dumps(out, sort_keys=True, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--tasks", type=Path, default=Path("pulse-dev.json"))
    p.add_argument("--images", type=Path, default=Path("pd1/stream"))
    p.add_argument("--count", type=int, default=4, choices=range(1, 5))
    p.add_argument("--depth", type=int, nargs="+", default=[1, 20, 74])
    run(p.parse_args())
