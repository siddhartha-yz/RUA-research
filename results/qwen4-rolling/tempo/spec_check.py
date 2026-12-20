"""Check isolated streaming sessions against the same prefix in a cold prefill.

Never save token ids, outputs, raw images, or hidden vectors. All extra
LM-head computations happen offline after timing the five input turns.
"""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
from ground import Natural
from insert import event_module, rpc
from pulse_client import OPEN, update
from verify_rows import load_head

NOW = time.perf_counter_ns


def flush(c):
    r = c.http.post(c.base + "/flush_cache", params={"timeout": 10}, timeout=30)
    r.raise_for_status()


def live(c, task, frames, offset, short=False):
    gate = event_module()
    page = gate.connect()
    key = uuid.uuid4().hex
    already = 0
    flush(c)
    assert (
        rpc(c, "open_session", capacity_of_str_len=8192, session_id=key, streaming=True)
        == key
    )
    gate.bind(page, key)
    payload = []
    work = []
    try:
        for j, view in enumerate(frames):
            ids = (
                c.tokenize(task["question"] + "\n" + OPEN, "high")
                if not j
                else update(c, "stream", j, "high")
            )
            payload.extend(ids)
            want = 16 + (offset * 13 + j * 7) % 27
            if short:
                want = 3 + (offset * 13 + j * 7) % 12
            trace = {}
            stamps = []
            hh = []
            sent = None
            start = NOW()
            for stamp, seq, h in c.stream(
                ids,
                view,
                384 if j < 4 else 32,
                measure=trace,
                session_params={"id": key},
                cache_salt=key,
            ):
                assert len(seq) == len(stamps) + 1
                stamps.append(stamp)
                hh.append(h.copy())
                if sent is None and len(seq) >= want and j < 4:
                    sent = gate.notify(page)
            end = NOW()
            ack = gate.ack(page)
            page[0] = 0
            assert trace["cached"] == max(0, already - 1), (already, trace)
            assert (
                trace["prompt"]
                == len(payload) + 71 * (j + 1)
                == already + len(ids) + 71
            )
            already = trace["prompt"] + len(seq)
            if j < 4:
                if not ack:
                    print("no pause", offset, j, want, len(seq), bool(sent), trace)
                    assert len(seq) < 384
                    break
                assert sent and sent == ack[0] <= ack[1] <= end and len(seq) == ack[2]
                assert (already - 1) % 4 == 0
            else:
                assert sent is None and ack is None
            desc = {
                "case": task["case"],
                "pair": task["pair"],
                "j": j,
                "mtp": os.getenv("TEMPO_MTP") == "1",
                "request_after": want if ack else None,
                "extra": len(seq) - want if ack else None,
                "sent_done_ms": round((end - sent) / 1e6, 4) if sent else None,
                "sent_ack_ms": round((ack[1] - ack[0]) / 1e6, 4) if sent else None,
                "first_ms": round((stamps[0] - start) / 1e6, 4),
                "duration_ms": round((end - start) / 1e6, 4),
                "cached": trace["cached"],
                "prompt": trace["prompt"],
                "overshoot": trace.get("overshoot", 0),
                "n": len(hh),
                "packets": len(set(stamps)),
            }
            work.append((desc, payload.copy(), seq, np.stack(hh)))
            payload += seq
    finally:
        page.close()
        rpc(c, "close_session", session_id=key)
    return work


def fresh(c, frames, bank):
    # Use the exact same image array sequence and force the actual prior
    # thought prefix before each new first row. A new salt and a flush
    # prohibit reuse. Only compare the row before sampling the next token.
    groups = []
    for desc, ids, toks, h in bank:
        j = desc["j"]
        trace = {}
        flush(c)
        outs = list(
            c.stream(
                ids,
                list(frames[: j + 1]),
                1,
                measure=trace,
                cache_salt=uuid.uuid4().hex,
            )
        )
        assert (
            len(outs) == 1 and not trace["cached"] and trace["prompt"] == desc["prompt"]
        )
        _, cold, y = outs[0]
        assert len(cold) == 1
        u, v = y.astype("d"), h[0].astype("d")
        desc.update(
            same_first=bool(cold[0] == toks[0]),
            cos=round(float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)), 8),
            relative_l2=round(float(np.linalg.norm(u - v) / np.linalg.norm(u)), 7),
        )
        groups.append((desc, h, np.asarray(toks), y))
    return groups


def verify(a):
    import torch

    c = Natural("verify")
    q = json.loads(a.tasks.read_bytes())
    trials = [
        t for t in q if 1 <= t["case"] <= 4 and t["pair"] == (t["case"] + 1) % 4
    ] + [t for t in q if 1 <= t["case"] <= 4 and t["pair"] == (t["case"] + 3) % 4]
    assert len(trials) == 8 and all(t["split"] == "dev" for t in trials)
    groups = []
    for i, t in enumerate(trials[: a.count]):
        filename = (
            a.images / t["family"] / f"{t['case']:03d}" / (str(t["pair"]) + ".npz")
        )
        with np.load(filename) as z:
            frames = z["samples"]
        assert frames.shape == (5, 128, 256, 3)
        groups += fresh(c, frames, live(c, t, frames, i, a.short))
        print(
            i,
            [(d["n"], d["cached"], d["same_first"], d["cos"]) for d, *_ in groups[-5:]],
            flush=True,
        )
    head = load_head()
    stats = []
    for d, h, seq, v in groups:
        gaps = []
        for j in range(0, len(seq), 24):
            x = torch.as_tensor(h[j : j + 24], device="cuda", dtype=head.dtype)
            logits = (x @ head.T).float()
            codes = torch.as_tensor(seq[j : j + 24], device="cuda", dtype=torch.long)
            gaps.extend(
                (logits.max(1).values - logits.gather(1, codes[:, None])[:, 0])
                .cpu()
                .tolist()
            )
        rows = torch.as_tensor(np.stack([v, h[0]]), device="cuda", dtype=head.dtype)
        logits = (rows @ head.T).float()
        cold, warm = logits.softmax(1)
        d.update(
            same_max=sum(x == 0 for x in gaps),
            worst_logit_gap=round(max(gaps), 6),
            tv=round(float((cold - warm).abs().sum() / 2), 7),
        )
        stats.append(d)
    print(
        len(stats),
        sum(d["same_max"] for d in stats),
        sum(d["n"] for d in stats),
        min(d["cos"] for d in stats),
        flush=True,
    )
    a.out.write_text(
        json.dumps(stats, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=8, choices=range(1, 9))
    p.add_argument("--short", action="store_true")
    p.add_argument("--tasks", type=Path, default=Path("pulse-dev.json"))
    p.add_argument("--images", type=Path, default=Path("pd1/stream"))
    verify(p.parse_args())
