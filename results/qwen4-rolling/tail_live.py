"""Run all preselected initial states with an independently clocked simulator.

The common stop time comes from the recording length. It is not input to either
model. The policy only sees past conversation, images and local robot history.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from encode import Encoder, now, sample
from evaluate import checkpoint
from live import episode, launch, load_past
from replay_action import Captured


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "pack": "pack",
        "plan": "plan.json",
        "train": "train_tail",
        "out": "live_tail",
    }.items():
        ap.add_argument("--" + k, type=Path, default=Path(v))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--libero-python", required=True)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument(
        "--arms", nargs="+", choices=["early", "full", "mix"], default=["early", "full"]
    )
    ap.set_defaults(
        lead=25,
        revise=6,
        gripper="history",
        on_ready=False,
        control_stride=None,
        patch_pair=False,
    )
    a = ap.parse_args()
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    assert len(set(a.arms)) == len(a.arms)
    items = json.loads(a.plan.read_text())
    lengths = {
        (r["key"], r["branch"]): r["n"]
        for p in a.pack.glob("train-*/complete.json")
        for r in json.loads(p.read_text())
    }
    assert len(items) == 24 and all(
        lengths[it["key"], 0] == lengths[it["key"], 1] for it in items
    )
    cfg = {
        "trajectories": len(items) * 2 * len(a.arms),
        "steps_per_arm": sum(lengths[it["key"], b] for it in items for b in (0, 1)),
        "seed": a.seed,
        "plan_sha256": hashlib.sha256(a.plan.read_bytes()).hexdigest(),
        "arms": a.arms,
        "lead": a.lead,
        "revise": a.revise,
        "gripper": a.gripper,
    }
    torch.backends.cuda.matmul.allow_tf32 = True
    models = {
        arm: Captured(checkpoint(a.train / arm / f"repair-{a.seed}" / "last.pt"))
        for arm in a.arms
    }
    encoder = Encoder(a.model)
    for it in items[:2]:
        row, *_ = load_past(a, it)
        encoder.get(*sample(row, a.data / it["folder"] / "observations", "prior"))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "settings.json").write_text(json.dumps(cfg, indent=2) + "\n")
    conn, proc = launch(a.libero_python)
    rng = random.Random(20261219)
    start = now()
    try:
        with (a.out / "live.jsonl").open("x") as f:
            for i, it in enumerate(items):
                jobs = [(arm, b) for arm in a.arms for b in [0, 1]]
                rng.shuffle(jobs)
                for arm, b in jobs:
                    a.horizon = lengths[it["key"], b]
                    label = f"{i:03d}_{arm}_{b}"
                    result = episode(
                        a,
                        it,
                        "repair/retain+late",
                        b,
                        {"repair": models[arm]},
                        encoder,
                        conn,
                        a.out / (label + ".npz"),
                    )
                    result.update(index=i, label=label, arm=arm)
                    f.write(
                        json.dumps(result, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )
                    f.flush()
                    print(
                        label,
                        "frames",
                        len(result["frames"]),
                        "miss",
                        sum(r["missed"] for r in result["steps"]),
                        "elapsed_ms",
                        result["elapsed_ms"],
                        "total_s",
                        round((now() - start) / 1000, 1),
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
            raise RuntimeError("Simulator process error")


if __name__ == "__main__":
    main()
