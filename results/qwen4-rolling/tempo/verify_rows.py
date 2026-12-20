"""Check timing, block shape and logit alignment on public development questions only.

Save only aggregate counts. The actor does not use the vocabulary head.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from bills import make
from collect import rgb
from ground import Natural


def load_head():
    import torch
    from safetensors import safe_open

    p = Path(os.environ["Q4"])
    name = "lm_head.weight"
    file = (
        p
        / json.loads((p / "model.safetensors.index.json").read_bytes())["weight_map"][
            name
        ]
    )
    with safe_open(str(file), framework="pt", device="cpu") as source:
        head = source.get_tensor(name).cuda()
    assert head.shape == (248320, 2048) and head.dtype == torch.bfloat16
    return head


def run(a):
    model = Natural("verify")
    q = make("dev")
    queries = (q[0], q[41], q[18], q[79], q[5], q[58], q[11], q[65])
    bank = []
    total = []
    for question in queries[: a.count]:
        frame = rgb(Path("points_frames") / str(question["layout"]) / "image.npz")
        desc = {
            "case": question["case"],
            "family": question["family"],
            "pair": question["pair"],
        }
        req = model.tokenize(question["question"], a.effort)
        h = []
        ticks = []
        meta = {}
        response = model.http.post(
            model.base + "/flush_cache", params={"timeout": 10}, timeout=30
        )
        response.raise_for_status()
        start = time.perf_counter_ns()
        for ts, words, z in model.stream(req, frame, a.limit, measure=meta):
            assert len(words) == len(h) + 1
            ticks.append(ts)
            h.append(z.copy())
        delta = (ticks[-1] - ticks[0]) * 1e-9
        _, group_size = np.unique(ticks, return_counts=True)
        stop = (
            0
            if a.effort == "off"
            else (words.index(model.stop) + 1 if model.stop in words else -1)
        )
        desc.update(
            n=len(h),
            packets=len(group_size),
            block_lengths=np.bincount(group_size).tolist(),
            first_ms=round((ticks[0] - start) / 1e6, 3),
            complete_ms=round((ticks[-1] - start) / 1e6, 3),
            rate=round((len(h) - 1) / delta, 4) if delta else None,
            answer_slot=stop,
            metadata=meta,
        )
        print(desc, flush=True)
        bank.append((np.stack(h), np.asarray(words), stop))
        total.append(desc)
    import torch

    head = load_head()
    for desc, (h, ids, stop) in zip(total, bank, strict=True):
        observed = []
        for first in range(0, len(h), 32):
            x = torch.from_numpy(h[first : first + 32]).to("cuda", dtype=head.dtype)
            logits = (x @ head.T).float()
            i = torch.as_tensor(
                ids[first : first + 32], device="cuda", dtype=torch.long
            )
            err = logits.max(1).values - logits.gather(1, i[:, None])[:, 0]
            observed.append(err.cpu().numpy())
        gap = np.concatenate(observed)
        desc.update(
            same_max=int((gap == 0).sum()),
            within_point25=int((gap <= 0.25).sum()),
            worst_logit_gap=round(float(gap.max()), 5),
            at_answer=round(float(gap[stop]), 5) if 0 <= stop < len(gap) else None,
            at_open=round(float(gap[0]), 5),
            initial_16=int((gap[:16] == 0).sum()),
        )
        print(
            "projection",
            desc["same_max"],
            len(h),
            desc["worst_logit_gap"],
            desc["at_answer"],
        )
    a.out.write_text(json.dumps(total, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--effort", choices=["off", "low", "high"], default="high")
    p.add_argument("--count", type=int, default=8)
    run(p.parse_args())
