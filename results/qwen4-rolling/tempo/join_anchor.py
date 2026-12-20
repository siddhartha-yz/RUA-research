"""Does a streaming join differ from ordinary decoding more than a cold prefill does?

There are three estimates of exactly the same row. A fourth full pass controls
repeatability. The next tokens are the ordinary, uninterrupted model's choices.
Only distances and timings leave the driver. One trusted test server, TP=1.
"""

import argparse
import json
import os
import uuid
from pathlib import Path

import numpy as np
from ground import Natural
from insert import rpc
from pulse_client import OPEN, VISION
from spec_check import flush
from verify_rows import load_head


def forced(c, prompt, media, **kw):
    info = {}
    ((_, v, h),) = c.stream(prompt, media, 1, measure=info, **kw)
    return info, v[0], h


def experiment(c, row, views, media, klist):
    base = c.tokenize(row["question"] + "\n" + OPEN, "high")
    if not media:
        j = base.index(248056) - 1
        assert base[j : j + 3] == VISION
        base = base[:j] + base[j + 3 :]
    k = -(len(base) + 71 * int(media)) % 4
    split = len(base) - len(c.forms["high"][1])
    base[split:split] = c.encoder.chars(" Pad" * k, allow_special=False)
    before = [views[0]] if media else []
    pre = len(base) + 71 * int(media)
    assert pre % 4 == 0
    flush(c)

    def salt():
        return uuid.uuid4().hex

    trace = {}
    ref = list(c.stream(base, before, max(klist) + 1, measure=trace, cache_salt=salt()))
    assert trace["prompt"] == pre and not trace["cached"]
    bank = []
    for k in klist:
        if k >= len(ref):
            break
        _, seq, original = ref[k]
        assert len(seq) == k + 1 and k > 1
        cold, cv, ch = forced(c, base + seq[:k], before, cache_salt=salt())
        assert not cold["cached"] and cold["prompt"] == pre + k
        duplicate, vv, vh = forced(c, base + seq[:k], before, cache_salt=salt())
        assert duplicate == cold and vv == cv
        key = salt()
        assert (
            rpc(
                c,
                "open_session",
                capacity_of_str_len=8192,
                session_id=key,
                streaming=True,
            )
            == key
        )
        try:
            params = {"session_params": {"id": key}, "cache_salt": key}
            first, chosen, h0 = forced(c, base, before, **params)
            assert first["prompt"] == pre and not first["cached"]
            assert chosen == seq[0] and np.array_equal(h0, ref[0][2])
            joined, jv, jh = forced(c, seq[1:k], [], **params)
            assert joined["cached"] == pre and joined["prompt"] == cold["prompt"]
        finally:
            rpc(c, "close_session", session_id=key)
        data = {
            "case": row["case"],
            "pair": row["pair"],
            "image": media,
            "mtp": os.environ.get("TEMPO_MTP") == "1",
            "past": pre,
            "extend": k,
            "cold_match": bool(cv == seq[k]),
            "join_match": bool(jv == seq[k]),
            "agree": bool(jv == cv),
            "repeat": bool(np.array_equal(ch, vh)),
        }
        bank.append((data, np.stack([original, ch, jh])))
        print(
            data["case"], media, k, data["cold_match"], data["join_match"], flush=True
        )
    return bank


def run(a):
    import torch

    c = Natural("verify")
    examples = [
        r
        for r in json.loads(a.tasks.read_bytes())
        if r["case"] in range(1, 5) and r["pair"] == (r["case"] + 1) % 4
    ]
    assert len(examples) == 4 and all(r["split"] == "dev" for r in examples)
    groups = []
    for r in examples[: a.count]:
        with np.load(
            a.images / r["family"] / f"{r['case']:03d}" / f"{r['pair']}.npz"
        ) as z:
            views = z["samples"]
        for media in [False, True]:
            groups += experiment(c, r, views, media, a.lengths)
    head = load_head()
    out = []
    for data, matrix in groups:
        scores = (
            (torch.as_tensor(matrix, dtype=head.dtype, device="cuda") @ head.T)
            .float()
            .softmax(1)
        )
        for i, j, name in [(0, 1, "cold"), (0, 2, "join"), (1, 2, "between")]:
            x, y = matrix[i].astype("d"), matrix[j].astype("d")
            data[name + "_cos"] = round(
                float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), 8
            )
            data[name + "_tv"] = round(
                float((scores[i] - scores[j]).abs().sum() / 2), 7
            )
        out.append(data)
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=4, choices=range(1, 5))
    p.add_argument("--lengths", type=int, nargs="+", default=[2, 8, 24, 64, 96])
    p.add_argument("--tasks", type=Path, default=Path("pulse-dev.json"))
    p.add_argument("--images", type=Path, default=Path("pd1/stream"))
    run(p.parse_args())
