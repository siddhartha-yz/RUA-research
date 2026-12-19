"""Post-selection check for one observed success. Keep policy and duration fixed."""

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

JOBS = [
    ("live", "keep"),
    ("live", "change"),
    ("fixed", "keep"),
    ("fixed", "change"),
    ("fixed", "basket"),
    ("fixed", "floor"),
]
TEXTS = {
    "basket": "Put the butter in the basket.",
    "floor": "Put the butter on the floor.",
}


def main():
    assert __debug__
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in {
        "data": "prepared",
        "features": "embeddings",
        "plan": "plan.json",
        "train": "train_tail",
        "out": "butter_trials",
    }.items():
        p.add_argument("--" + k, type=Path, default=Path(v))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--libero-python", required=True)
    p.set_defaults(
        lead=25, gripper="history", on_ready=False, horizon=60, patch_pair=False
    )
    p.add_argument("--early-first", action="store_true")
    a = p.parse_args()
    assert (
        hashlib.sha256(a.plan.read_bytes()).hexdigest()
        == "598ce79561cd77fc239ed11b9a7261fe06eba6da13bf321d02734923347a71aa"
    )
    it = json.loads(a.plan.read_text())[15]
    assert it["task"] == "libero_object/t06"
    torch.backends.cuda.matmul.allow_tf32 = True
    encoder = Encoder(a.model)
    net = Captured(checkpoint(a.train / "full" / "repair-20261219" / "last.pt"))
    row, *_ = load_past(a, it)
    assert "floor" in row["new"].lower() and "basket" in row["initial"].lower()
    for _ in range(3):
        encoder.get(*sample(row, a.data / it["folder"] / "observations", "prior"))
    a.out.mkdir(exist_ok=False, parents=True)
    conn, proc = launch(a.libero_python)
    rng = random.Random(80535)
    start = now()
    try:
        with (a.out / "live.jsonl").open("x") as f:
            for draw in range(5):
                jobs = (
                    [("first", q) for q in ("keep", "change", "basket", "floor")]
                    if a.early_first
                    else JOBS.copy()
                )
                rng.shuffle(jobs)
                for schedule, request in jobs:
                    tag = f"{draw}_{schedule}_{request}"
                    a.revise = 6 if schedule == "live" else None
                    a.control_stride = None if schedule == "live" else 1
                    mode = (
                        "repair/retain+late" if schedule == "live" else "repair/retain"
                    )
                    record = episode(
                        a,
                        it,
                        mode,
                        int(request != "keep"),
                        {"repair": net},
                        encoder,
                        conn,
                        a.out / (tag + ".npz"),
                        draw_offset=draw * 1009,
                        new_words=TEXTS.get(request),
                    )
                    record.update(
                        index=15,
                        label=tag,
                        schedule=schedule,
                        request=request,
                        draw=draw,
                    )
                    f.write(
                        json.dumps(record, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )
                    f.flush()
                    print(
                        "trial",
                        tag,
                        sum(s["missed"] for s in record["steps"]),
                        "missed",
                        round((now() - start) / 1000, 2),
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
            raise RuntimeError("The simulator exited with an error")


if __name__ == "__main__":
    main()
