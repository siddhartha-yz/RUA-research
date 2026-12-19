"""Run the action model beside a separately clocked LIBERO simulator.

A live camera buffer holds at most one pending image. A single encoder thread
continues in parallel with the control path. Only completed contexts are read.
"""

import argparse
import hashlib
import json
import queue
import random
import socket
import subprocess
import threading
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch

from corpus import local_inputs
from encode import Encoder, now, sample
from evaluate import checkpoint
from experiment import noise_bank
from policy import K


class Camera:
    def __init__(self, encoder, initial, new, lag_test=False):
        self.encoder = encoder
        self.initial = initial
        self.new = new
        self.latest = None
        self.lag_test = lag_test
        self.recent = ()
        self.ready = threading.Event()
        self.work = queue.Queue(maxsize=1)
        self.done = []
        self.failed = None
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def push(self, item):
        try:
            self.work.get_nowait()
        except queue.Empty:
            pass
        self.work.put_nowait(item)

    def run(self):
        try:
            while True:
                item = self.work.get()
                if item is None:
                    return
                index, clock, capture, available, rgb = item
                start = now()
                h, cost = self.encoder.get(rgb, self.initial, self.new)
                end = now()
                metadata = {
                    "frame": index,
                    "capture": round(capture - clock, 3),
                    "published": round(available - clock, 3),
                    "start": round(start - clock, 3),
                    "end": round(end - clock, 3),
                    **{k: round(v, 3) for k, v in cost.items()},
                }
                self.done.append(metadata)
                self.latest = (index, h, metadata)
                if self.lag_test:
                    self.recent = (*self.recent[-1:], self.latest)
                self.ready.set()
        except Exception as e:  # noqa: BLE001 -- propagate to the caller after the thread exits
            self.failed = e
            self.ready.set()

    def wait_newer(self, version, until):
        """Offer the first newer result, with the existing primary as a fallback."""
        while True:
            self.ready.clear()
            latest = self.latest
            if self.failed:
                raise self.failed
            if latest is not None and latest[0] > version:
                return
            remaining = (until - now()) * 0.001
            if remaining <= 0 or not self.ready.wait(remaining):
                return

    def close(self):
        self.push(None)
        self.t.join()
        if self.failed:
            raise self.failed


def launch(interpreter):
    a, b = socket.socketpair()
    proc = subprocess.Popen(
        [
            interpreter,
            "-u",
            str(Path(__file__).parent / "simulator.py"),
            str(b.fileno()),
        ],
        pass_fds=(b.fileno(),),
    )
    b.close()
    return Connection(a.detach()), proc


def cuda(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cuda")


def net_project(net, feature, bit, changed):
    if bit:
        feature = np.full_like(feature, float(changed))
    return net.project(cuda(feature)[None])


def load_past(args, item):
    base = args.data / item["folder"]
    key = item["key"]
    observation = base / "observations"
    row = next(
        x
        for x in json.loads((observation / "inputs.json").read_text())
        if x["id"] == key
    )
    with np.load(base / "targets" / (key + ".npz"), allow_pickle=False) as z:
        old = z["past_state"]
        history = local_inputs(old[-11:-1], old[-12:-2], z["past"][-11:-1])
        past = z["past"][-1].copy()
        age = (int(z["ktick"]) - int(z["btick"])) / 10
    with np.load(args.features / (key + ".npz"), allow_pickle=False) as f:
        initial = f["features"][0].astype(np.float32)
    return row, history, old[-2].copy(), past, age, initial


@torch.inference_mode()
def episode(
    args,
    item,
    name,
    branch,
    models,
    encoder,
    conn,
    trace,
    *,
    draw_offset=0,
    new_words=None,
):
    kind, mode = name.split("/")
    retry = mode.endswith("+late")
    mode = mode.removesuffix("+late")
    if mode not in ("retain", "flush", "stale") or (retry and args.revise is None):
        raise ValueError("Unknown update mode or missing revision time")
    bit = kind.startswith("bit")
    net = models[kind]
    key = item["key"]
    start_path = args.data / item["folder"] / "physics" / (key + "_physics.npz")
    conn.send(("prepare", item, str(start_path), args.gripper))
    row, history, prev_pose, prev_command, age0, initial = load_past(args, item)
    s = int.from_bytes(
        hashlib.sha256((key + "/wall-roll").encode()).digest()[:4], "big"
    )
    # Optional matched repeats. Defaults preserve the original trajectory.
    s += draw_offset
    if new_words is not None:
        assert branch and new_words.strip()
        row = {**row, "new": new_words}
    noise = noise_bank(1, "cuda", s)
    # Longer timing traces keep the original noise sequence identical in the
    # first ten ticks. No extension is used for the one-second benchmark.
    if args.horizon > K:
        extra = [
            noise_bank(1, "cuda", s + j + 1)
            for j in range((args.horizon - K + 3 * K - 1) // (3 * K))
        ]
        noise = torch.cat([noise, *extra], dim=1)
    h = net_project(net, initial, bit, False)
    buf = noise[:, :K].clone()
    depth = torch.zeros(1, dtype=torch.long, device="cuda")
    for j in range(K):
        _, buf, depth = net.step(
            h,
            cuda(history[j])[None],
            cuda([age0 - 1 + j * 0.1]),
            buf,
            depth,
            noise[:, K + j : K + j + 1],
        )
    tag, pose = conn.recv()
    assert tag == "ready"
    cur = local_inputs(np.asarray(pose), prev_pose, prev_command)
    first, buf, depth = net.step(
        h, cuda(cur)[None], cuda([age0]), buf, depth, noise[:, 2 * K : 2 * K + 1]
    )
    command = first[0].cpu().tolist()
    stride = getattr(args, "control_stride", None)
    paired = getattr(args, "patch_pair", False)
    last_rgb = None
    if stride is not None:
        # A matched-frequency test fixes the first readable slot for all arms.
        assert not retry and stride in (1, 2, 4, 8) and args.horizon >= 10
    camera = Camera(
        encoder, row["initial"], row["new"] if branch else "", stride is not None
    )
    ctx = None
    version = -1
    provisional = None
    revisions = []
    decisions = [
        {
            "command": 0,
            "version": -1,
            "age_ms": round(age0 * 1000, 2),
            "start": None,
            "sent": None,
            "compute_ms": None,
        }
    ]
    conn.send(("go", command, args.horizon, str(trace) if trace else None))
    try:
        while True:
            message = conn.recv()
            if message[0] == "done":
                stats = message[1]
                break
            tag, i, clock, capture, published, pose, chosen, raw, revised = message
            if provisional is not None:
                alternative, log = provisional
                revisions[-1]["accepted"] = revised
                if revised:
                    version, h, ctx, buf, depth = alternative
                    decisions[-1] = log
                provisional = None
            else:
                assert not revised
            assert tag == "frame"
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(200, 400, 3)
            # All new frames have a real timestamp. The pair uses the same old policy
            # at t=0. The latest language evidence is first released at t=0.
            if (stride is None and i < args.horizon - 1) or (
                stride is not None and i < args.horizon - 2 and i % stride == 0
            ):
                frame = (last_rgb, rgb) if paired and last_rgb is not None else rgb
                camera.push((i, clock, capture, published, frame))
            if paired:
                last_rgb = rgb
            if i == args.horizon - 1:
                continue
            j = i + 1
            first_chance = j == 1 and getattr(args, "early_first", False)
            if first_chance:
                assert stride == 1 and not retry
            block_until = clock + 100 * j - (6 if first_chance else args.lead)
            remain = block_until - now()
            if remain > 0:
                time.sleep(remain * 0.001)
            before = version, h, ctx, buf, depth
            for is_revision in (False, True):
                if is_revision:
                    if not retry:
                        break
                    cutoff = clock + 100 * j - args.revise
                    if getattr(args, "on_ready", False):
                        camera.wait_newer(version, cutoff)
                        if now() >= cutoff:
                            break
                    else:
                        delay = cutoff - now()
                        if delay > 0:
                            time.sleep(delay * 0.001)
                    if (
                        camera.latest is None
                        or camera.latest[0] <= version
                        or now() >= clock + 100 * j
                    ):
                        break
                    primary = version, h, ctx, buf, depth
                    version, h, ctx, buf, depth = before
                begin = now()
                shown = camera.latest
                if stride is not None:
                    # Hold a just-finished image for at most one extra control
                    # period, never wait for it or use later observations.
                    ceiling = 0 if first_chance else j - 2
                    shown = next(
                        (p for p in reversed(camera.recent) if p[0] <= ceiling), None
                    )
                refresh = shown is not None and shown[0] > version
                update = refresh and version < 0
                if refresh:
                    version, feature, ctx = shown
                    if mode != "stale":
                        h = net_project(net, feature, bit, bool(branch))
                if update and mode == "flush":
                    buf = noise[:, K + j : 2 * K + j].clone()
                    depth = depth * 0
                if ctx is not None and mode != "stale":
                    age_ms = 100 * j - ctx["capture"]
                else:
                    age_ms = age0 * 1000 + 100 * j
                fast = local_inputs(np.asarray(pose), prev_pose, np.asarray(chosen))
                a, buf, depth = net.step(
                    h,
                    cuda(fast)[None],
                    cuda([age_ms / 1000]),
                    buf,
                    depth,
                    noise[:, 2 * K + j : 2 * K + j + 1],
                )
                output = a[0].cpu().tolist()
                conn.send(("action", j, output, is_revision, now()))
                sent = now()
                log = {
                    "command": j,
                    "version": version if mode != "stale" else -1,
                    "age_ms": round(age_ms, 3),
                    "start": round(begin - clock, 3),
                    "sent": round(sent - clock, 3),
                    "compute_ms": round(sent - begin, 3),
                    "refresh": refresh,
                    "update": update,
                }
                if not is_revision:
                    decisions.append(log)
                else:
                    # The revision starts from the *same* pre-step buffer and noise.
                    # Wait for the simulator's verdict before adopting its shifted buffer.
                    revisions.append({"primary": decisions[-1], "alternative": log})
                    provisional = ((version, h, ctx, buf, depth), log)
                    version, h, ctx, buf, depth = primary
            prev_pose = np.asarray(pose)
    finally:
        camera.close()
    assert len(decisions) == len(stats["steps"]) == args.horizon
    assert provisional is None
    assert sum(r["accepted"] for r in revisions) == sum(
        s["revised"] for s in stats["steps"]
    )
    for r in revisions:
        assert r["alternative"]["version"] > r["primary"]["version"]
        d = decisions[r["primary"]["command"]]
        assert d == r["alternative" if r["accepted"] else "primary"]
    return {
        **stats,
        "compute": decisions,
        "frames": camera.done,
        "revisions": revisions,
        "mode": name,
        "branch": branch,
        "split": item["split"],
        "suite": item["suite"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--features", type=Path, default=Path("embeddings"))
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--libero-python", required=True)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--lead", type=float, default=25)
    ap.add_argument(
        "--on-ready",
        action="store_true",
        help="Try once when the first newer image arrives before the revision cutoff",
    )
    ap.add_argument("--action-graph", action="store_true")
    ap.add_argument(
        "--revise",
        type=float,
        help="Optionally retry with new features N ms before expiry",
    )
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--traces", action="store_true")
    ap.add_argument(
        "--gripper",
        choices=["history", "reset"],
        default="history",
        help="Restore controller from executed history. Use reset only for the original faulty runs.",
    )
    ap.add_argument("--horizon", type=int, default=10, choices=range(2, 11))
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["standard/retain", "standard/flush", "repair/retain"],
    )
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.revise is not None and not (0 < args.revise < args.lead < 100):
        raise ValueError("Expected 0 < revise < lead < 100")
    if not __debug__:
        raise ValueError("Use assertions")
    torch.backends.cuda.matmul.allow_tf32 = True
    items = json.loads(args.plan.read_text())[: args.limit]
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "on_ready": args.on_ready,
        "action_graph": args.action_graph,
        "gripper": args.gripper,
        "lead": args.lead,
        "revise": args.revise,
        "horizon": args.horizon,
        "modes": args.modes,
        "pairs": len(items),
        "seed": args.seed,
        "plan_hash": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
    }
    (args.out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    encoder = Encoder(args.model)
    models = {
        k: checkpoint(args.checkpoints / f"{k}-{args.seed}" / "best.pt")
        for k in sorted({m.split("/")[0] for m in args.modes})
    }
    if args.action_graph:
        from replay_action import Captured

        models = {k: Captured(net) for k, net in models.items()}
    # Bring up the same path used at evaluation, using only untimed prior frames.
    for test in items[:2]:
        row, *_ = load_past(args, test)
        encoder.get(*sample(row, args.data / test["folder"] / "observations", "prior"))
    conn, proc = launch(args.libero_python)
    rng = random.Random(20261219)
    start = now()
    try:
        with (args.out / "live.jsonl").open("x") as f:
            for i, item in enumerate(items):
                plans = [(x, b) for x in args.modes for b in (0, 1)]
                rng.shuffle(plans)
                for mode, branch in plans:
                    label = f"{i:03d}_{mode.replace('/', '_')}_{branch}"
                    trace = (args.out / (label + ".npz")) if args.traces else None
                    record = episode(
                        args, item, mode, branch, models, encoder, conn, trace
                    )
                    record.update(index=i, label=label)
                    f.write(json.dumps(record, separators=(",", ":")) + "\n")
                    f.flush()
                    misses = sum(row["missed"] for row in record["steps"])
                    print(
                        label,
                        "frames",
                        len(record["frames"]),
                        "miss",
                        misses,
                        "ms",
                        record["elapsed_ms"],
                        "session_s",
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
