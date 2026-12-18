"""Counterfactual order on the recorded p2 rollouts. This script never executes
a new action in the simulator. All future buffers follow the original input.
Archive only the derived metrics, not images, hidden states or control histories.
"""

import argparse
import json
from pathlib import Path

import numpy as np

CONDITIONS = ("prior", "current", "forward", "reverse", "repeat", "mean_rgb")


def records(a):
    plan = json.loads(a.plan.read_text())
    rs = [
        r
        for r in map(json.loads, (a.run / "live.jsonl").read_text().splitlines())
        if r["paired"] and r["stride"] == 2
    ]
    rs.sort(key=lambda r: (r["index"], r["branch"]))
    assert len(plan) == 24 and len(rs) == 48
    for index, r in enumerate(rs):
        assert (r["index"], r["branch"]) == divmod(index, 2)
        yield plan[r["index"]], r


def extract(a):
    from encode import Encoder

    enc = Encoder(a.model)
    assert enc.compact
    enc.unfiltered = True
    a.cache.mkdir(parents=True, exist_ok=True)
    for item, r in records(a):
        label = r["label"]
        dst = a.cache / (label + ".npz")
        if dst.exists():
            raise FileExistsError(dst)
        with np.load(a.images / (label + ".npz")) as z:
            assert z["max_state_error"] <= 1e-8
            frames = z["rgb"]
            first = z["first"]
        obs = a.data / item["folder"] / "observations"
        row = next(
            x
            for x in json.loads((obs / "inputs.json").read_text())
            if x["id"] == item["key"]
        )
        text = (row["initial"], row["new"] if r["branch"] else "")
        sizes = []

        def query(image, text=text, sizes=sizes):
            h, meta = enc.get(image, *text)
            sizes.append(meta["n"])
            return h

        first_feature = query(first)
        entries = []
        for old, new in zip(frames[::2], frames[1::2], strict=True):
            mean = ((old.astype(np.uint16) + new + 1) // 2).astype(np.uint8)
            inputs = [old, new, (old, new), (new, old), (old, new), mean]
            entries.append(np.stack([query(z) for z in inputs]))
        assert len(set(sizes)) == 1 and sizes[0] == r["frames"][0]["n"]
        np.savez_compressed(
            dst, first=first_feature, h=np.stack(entries), positions=sizes[0]
        )
        print(label, len(sizes), flush=True)


def distances(inputs):
    z = np.array(inputs, dtype=np.float64)
    assert z.shape[0] == len(CONDITIONS)
    pairs = {
        "old_new": (0, 1),
        "swap": (2, 3),
        "repeat": (2, 4),
        "to_current": (2, 1),
        "to_prior": (2, 0),
        "to_mean": (2, 5),
    }
    return {k: float(np.linalg.norm(z[i] - z[j])) for k, (i, j) in pairs.items()}


def score(a):
    import hashlib

    import torch

    from corpus import local_inputs
    from evaluate import checkpoint
    from experiment import noise_bank
    from live import cuda, load_past
    from policy import K
    from replay_action import Captured

    results = []
    commands = {}
    replay = []
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.inference_mode():
        net = Captured(checkpoint(a.checkpoints / "repair-20261219" / "best.pt"))
        for item, r in records(a):
            filename = r["label"] + ".npz"
            with np.load(a.run / filename) as z:
                poses = z["poses"]
            with np.load(a.cache / filename) as z:
                first = z["first"]
                feats = z["h"]
                assert feats.shape == (3, len(CONDITIONS), 9, 2048)
            key = item["key"]
            _, history, prev_pose, prev_command, age0, initial = load_past(a, item)
            seed = int.from_bytes(
                hashlib.sha256((key + "/wall-roll").encode()).digest()[:4], "big"
            )
            noise = noise_bank(1, "cuda", seed)
            h = net.project(cuda(initial)[None])
            buf = noise[:, :K].clone()
            depth = torch.zeros(1, dtype=torch.long, device="cuda")
            for k in range(K):
                _, buf, depth = net.step(
                    h,
                    cuda(history[k])[None],
                    cuda([age0 - 1 + k * 0.1]),
                    buf,
                    depth,
                    noise[:, K + k : K + k + 1],
                )
            actions = np.array([s["action"] for s in r["steps"]])
            error = []
            seen = set()
            for j, c in enumerate(r["compute"]):
                assert c["command"] == j
                age = age0 if j == 0 else c["age_ms"] / 1000
                if j == 0:
                    fast = local_inputs(poses[0], prev_pose, prev_command)
                else:
                    fast = local_inputs(poses[j - 1], prev_pose, actions[j - 1])
                    prev_pose = poses[j - 1]
                inputs = (
                    cuda(fast)[None],
                    cuda([age]),
                    buf,
                    depth,
                    noise[:, 2 * K + j : 2 * K + j + 1],
                )
                v = c["version"]
                if v == 0:
                    h = net.project(cuda(first)[None])
                if v > 0:
                    assert v in (2, 4, 6) and v <= j - 2
                    x = feats[v // 2 - 1]
                    if v not in seen:
                        if (
                            j != v + 2
                            or j + 1 >= len(r["compute"])
                            or r["compute"][j + 1]["version"] != v
                        ):
                            raise ValueError(
                                f"{filename} at {j}: delayed or partial update, cannot assume two whole ticks"
                            )
                        seen.add(v)
                        project = [net.project(cuda(xx)[None]) for xx in x]
                        outputs = [net.step(z, *inputs) for z in project]
                        h = project[2]
                        act = np.stack([t[0][0].cpu().numpy() for t in outputs])
                        nxt = np.stack([t[1][0].cpu().numpy() for t in outputs])
                        proj = np.stack([z[0].cpu().numpy() for z in project])
                        if a.commands:
                            # The successor is computed before the effect of action j
                            # can be observed. Preserve the original age and pose.
                            logged = r["compute"][j + 1]
                            assert logged["version"] == v and logged["command"] == j + 1
                            second = []
                            for branch, out in enumerate(outputs):
                                next_local = local_inputs(
                                    poses[j],
                                    poses[j - 1],
                                    act[branch].astype(np.float64),
                                )
                                y, _, _ = net.step(
                                    project[branch],
                                    cuda(next_local)[None],
                                    cuda([logged["age_ms"] / 1000]),
                                    out[1],
                                    out[2],
                                    noise[:, 2 * K + j + 1 : 2 * K + j + 2],
                                )
                                second.append(y[0].cpu().numpy())
                            pair_commands = np.stack([act, np.stack(second)], axis=1)
                            assert np.array_equal(pair_commands[2], actions[j : j + 2])
                            assert np.array_equal(pair_commands[2], pair_commands[4])
                            commands[r["label"] + "_" + str(j)] = pair_commands
                        results.append(
                            {
                                "index": r["index"],
                                "branch": r["branch"],
                                "new_tick": v,
                                "command": j,
                                "state": distances(x),
                                "pooled_visual": distances(x[:, :8]),
                                "last": distances(x[:, 8]),
                                "projected": distances(proj),
                                "next_buffer": distances(nxt),
                                "position": distances(act[:, :3]),
                                "pose": distances(act[:, :6]),
                                "grip": distances(act[:, 6]),
                                "grip_inverted": bool(
                                    np.sign(act[2, 6]) != np.sign(act[3, 6])
                                ),
                                "pose_size": float(np.linalg.norm(act[2, :6])),
                            }
                        )
                # Continue only the recorded forward order, even after a probe.
                actual, buf, depth = net.step(h, *inputs)
                error.append(
                    float(np.max(np.abs(actual[0].cpu().numpy() - actions[j])))
                )
            replay.append(
                {
                    "index": r["index"],
                    "branch": r["branch"],
                    "max_abs": max(error),
                    "steps": len(error),
                }
            )
    assert 0 < len(results) <= 24 * 2 * 3 and sum(t["steps"] for t in replay) == 480
    assert all(t["max_abs"] == 0 for t in replay), (
        "Recorded forward commands were not reproduced exactly"
    )
    if a.commands:
        assert len(commands) == len(results)
        np.savez_compressed(a.commands, **commands)
    payload = {"conditions": CONDITIONS, "rows": results, "replay": replay}
    a.table.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    )
    print(
        "Recorded actions",
        sum(t["steps"] for t in replay),
        "max deviation",
        max(t["max_abs"] for t in replay),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--images", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--plan", type=Path, default=Path("plan.json"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("prepared"))
    p.add_argument("--features", type=Path, default=Path("embeddings"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--table", type=Path)
    p.add_argument(
        "--commands",
        type=Path,
        help="Private pairs of consecutive controls for a separate physics replay",
    )
    a = p.parse_args()
    if a.model:
        assert a.images and not a.table
        extract(a)
    else:
        assert a.table and not a.table.exists()
        assert not a.commands or not a.commands.exists()
        score(a)


if __name__ == "__main__":
    main()
