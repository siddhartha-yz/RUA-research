"""Interleave four visual rates with 10 Hz control, fixed first release and real clocks."""

import argparse
import json
import random
from pathlib import Path

import torch

from encode import Encoder, sample
from evaluate import checkpoint
from live import episode, launch, load_past
from replay_action import Captured


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--features", type=Path, default=Path("embeddings"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--libero-python", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--temporal",
        action="store_true",
        help="Two rates crossed with single / causal two-frame input",
    )
    a = p.parse_args()
    a.seed = 20261219
    a.gripper = "history"
    a.lead = 25
    a.revise = None
    a.horizon = 10
    a.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = True
    items = json.loads(a.plan.read_text())
    encoder = Encoder(a.model)
    assert encoder.compact
    encoder.unfiltered = True
    net = checkpoint(a.checkpoints / f"repair-{a.seed}" / "best.pt")
    nets = {"repair": Captured(net)}
    for item in items[:2]:
        row, *_ = load_past(a, item)
        encoder.get(*sample(row, a.data / item["folder"] / "observations", "prior"))
    conn, proc = launch(a.libero_python)
    rng = random.Random(92017 if a.temporal else 73561)
    try:
        with (a.out / "live.jsonl").open("x") as f:
            for i, item in enumerate(items):
                arms = (
                    [(1, False), (2, False), (1, True), (2, True)]
                    if a.temporal
                    else [(s, False) for s in (1, 2, 4, 8)]
                )
                views = [(stride, paired, b) for stride, paired in arms for b in (0, 1)]
                rng.shuffle(views)
                for stride, paired, b in views:
                    a.control_stride = stride
                    a.patch_pair = paired
                    key = "p" if paired else "s"
                    tag = f"{i:03d}_{key}{stride}_{b}"
                    r = episode(
                        a,
                        item,
                        "repair/retain",
                        b,
                        nets,
                        encoder,
                        conn,
                        a.out / (tag + ".npz"),
                    )
                    r.update(label=tag, index=i, stride=stride)
                    if a.temporal:
                        r["paired"] = paired
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
                    f.flush()
                    v = [z["version"] for z in r["compute"]]
                    print(
                        tag,
                        v,
                        len(r["frames"]),
                        sum(s["missed"] for s in r["steps"]),
                        flush=True,
                    )
    finally:
        try:
            conn.send(("close",))
        except (BrokenPipeError, ConnectionResetError):
            pass
        conn.close()
        proc.wait(timeout=60)
        if proc.returncode:
            raise RuntimeError("Simulator failed")


if __name__ == "__main__":
    main()
