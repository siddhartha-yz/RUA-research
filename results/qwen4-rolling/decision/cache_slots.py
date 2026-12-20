"""Collect exact, serial last-attention inputs from the real Qwen4 serving model.

One locked server per worker. The training cache contains no intermediate
vector from another checkpoint. Scores use only a fresh full-model call.
"""

import argparse
from pathlib import Path
import json
import time
import hashlib
import numpy as np
from slot_cases import query, all_rows, STAGE
from task_api import question
from client import Agent


def readouts(out):
    x = out["subset"]
    z = np.logaddexp(x[:, :14], x[:, 14:28])
    a = int(np.argmax(z[0, list(STAGE)]))
    b = int(np.argmax(z[1, :10]))
    loc = [int(np.argmax(x[j, 28:])) for j in (2, 3)]
    return dict(
        slots=[a, b, *loc, int(out["code"])],
        code=(b if a == 0 else int(STAGE[a])),
        action=int(out["code"]),
        unconstrained=int(out["unconstrained"]),
        elapsed_ms=float(out["elapsed_ms"]),
        api_ms=float(out["api_ms"]),
    )


def main(a):
    agent = Agent()
    opt = query(agent)
    file = a.out
    file.mkdir(exist_ok=True, parents=True)
    if a.table:
        from inventory import Inventory

        finder = Inventory(a.table)
    t = time.perf_counter()
    buffer = []
    meta = []

    def save(i):
        path = file / f"{i:06d}"
        if meta:
            if buffer:
                content = {
                    k: np.stack([z[k] for z in buffer])
                    for k in (
                        "resid",
                        "attn",
                        "orig_out",
                        "post",
                        "final",
                        "subset",
                        "native",
                    )
                }
                content.update(
                    ids=out["ids"], labels=np.array([m["labels"] for m in meta])
                )
                with path.with_suffix(".part").open("wb") as stream:
                    np.savez(stream, **content)
                path.with_suffix(".part").replace(path.with_suffix(".npz"))
            with path.with_suffix(".tmp").open("w") as f:
                json.dump(meta, f)
            path.with_suffix(".tmp").replace(path.with_suffix(".json"))
            print(i, len(meta), round(time.perf_counter() - t, 2), flush=True)
            buffer.clear()
            meta.clear()

    count = 0
    final = 0
    for idx, (info, args, rgb) in enumerate(all_rows(a)):
        if idx % a.count != a.worker:
            continue
        num = idx // a.count
        if a.limit and num >= a.limit:
            break
        batch = num // a.batch
        end = (batch + 1) * a.batch
        if (file / f"{end:06d}.json").is_file():
            continue
        q = question(**args)
        if a.table:
            q = finder.describe(rgb) + q
        if a.plain:
            out = agent.call(rgb, q)
            record = dict(
                code=out["code"],
                unconstrained=out["unconstrained"],
                elapsed_ms=out["elapsed_ms"],
                api_ms=out["api_ms"],
            )
        else:
            out = agent.call(rgb, q, **opt, adapter=a.adapter, detail=a.details)
            record = readouts(out)
        stamp = hashlib.sha256(q.encode() + rgb.tobytes()).hexdigest()
        meta.append(dict(info, **record, sha=stamp))
        if a.details:
            buffer.append(out)
        count += 1
        if num + 1 == end:
            save(end)
        final = end
    if meta:
        save(final)
    print("done", a.part, count, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("part", choices=["train", "dev", "test", "prior", "extra"])
    p.add_argument("--finish", type=Path)
    p.add_argument("--table", type=Path)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--details", action="store_true")
    p.add_argument("--adapter", default="")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    if a.plain:
        assert not a.details and not a.adapter
    main(a)
