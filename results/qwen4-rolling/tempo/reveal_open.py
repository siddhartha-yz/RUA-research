"""Only the first sentence group is available. Select the early readout on development scenes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from reveal_tasks import make
from scene import frozen


def pictures(a):
    from demos import pixels
    from pose import varying
    from pulse_task import Display

    table = Display()
    frames = {}
    try:
        for q in make("dev"):
            if q["pair"]:
                continue
            j = q["layout"]
            state = varying(table.train_start(j, 0.015), j, 0.02, 50231)
            table.configure(q["windows"], q["colors"], q["tint"])
            frames[str(j)] = np.concatenate(pixels(table.reset(state)), 1)
    finally:
        table.close()
    np.savez(a.images, **frames)
    print(len(frames))


def estimate(a):
    from ground import Natural
    from hazard import Hazard
    from motor_map import Latent
    from reveal_client import starting
    from spec_check import flush

    client = Natural("verify")
    head = Latent(a.head, factor=True)
    gate = Hazard(a.trigger)
    out = []
    with np.load(a.images) as f:
        frames = dict(f)
    for q in make("dev"):
        if q["pair"] not in (0, 2):
            continue
        frame = frames[str(q["layout"])]
        ids = starting(client, q["early"], "high")
        flush(client)
        gate.reset()
        start = time.perf_counter_ns()
        rows = []
        result = {
            "case": q["case"],
            "pair": q["pair"],
            "item": q["item"],
            "view": frozen(frame)[:16],
        }
        for t, seq, h in client.stream(ids, [frame], a.budget):
            if client.stop in seq:
                continue
            rows.append(h)
            if not gate.chosen:
                signal = gate.observe(h)
                if signal is not None:
                    z, v = gate.proposal(signal)
                    result.update(hazard=int(z[:2].argmax()), at=len(rows))
            if len(rows) == 16:
                v = np.mean(np.stack(rows), axis=0, dtype="f")
                z, gap = head("pick", np.tile(v, 2))
                u = gate.predict(v)
                result.update(
                    fixed=int(z[:2].argmax()),
                    logit=round(float(gap), 5),
                    first=int(u[:2].argmax()),
                    wait=round(float(u[2]), 5),
                    ms=round((t - start) * 1e-6, 3),
                )
        result.update(count=len(rows))
        out.append(result)
        print(result, flush=True)
    a.out.write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    for key in ("fixed", "first", "hazard"):
        valid = [r for r in out if key in r]
        print(key, len(valid), sum(r["item"] == r[key] for r in valid), len(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--head", type=Path, default=Path("depth/temporal.npz"))
    p.add_argument("--trigger", type=Path, default=Path("hazardNet/0.15-82723.npz"))
    p.add_argument("--budget", type=int, default=240)
    a = p.parse_args()
    (estimate if a.out else pictures)(a)
