"""Supervise executed teacher commands. Before a destination is known, use only the shared pickup and short holds."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scene import NEUTRAL
from student import GAIN, LENGTH, OBJECT, SIZE, Policy, known, proprio


def read(f):
    return json.loads(f.read_bytes())


def sources(a):
    if a.rack in ("resumed", "resume-control", "resume-all"):
        return resumed_sources(a)
    records = []
    ids = []
    alternate = 0
    for name, start, n in (("teach", 50, a.nominal), ("jitter", 200, a.jitter)):
        for i in range(start, start + n):
            hashes = []
            path = None
            if a.rack != "teacher":
                for route in sorted(
                    (a.root / a.routes / f"{i:05d}").glob("[0-9].json")
                ):
                    r = read(route)
                    assert r["i"] == i and r["upright"] and r["render"]
                    if r["success"] and r["index"] < a.route_limit:
                        assert path is None
                        path = route.with_suffix(".npz")
                        branch = r
            cabinet_demo = read(a.root / name / f"{i:05d}/4.json")["success"]
            if (
                a.intersection
                and not read(a.root / name / f"{i:05d}/3.json")["success"]
            ):
                path = None
            if cabinet_demo and a.rack != "teacher":
                assert (a.root / a.routes / f"{i:05d}/0.json").exists()
            for y in range(5):
                f = a.root / name / f"{i:05d}/{y}.json"
                r = read(f)
                assert r["idx"] == i and r["label"] == y and r["chunk"] == 5
                hashes.append((r["initial"], r["start"], r["image"]))
                if y == 3 and a.rack == "route":
                    if path is not None:
                        assert cabinet_demo
                        with (
                            np.load(path) as b,
                            np.load(f.parent / "4.npz") as original,
                        ):
                            k = branch["fork"]
                            assert np.array_equal(b["init"], original["init"])
                            for key in ("states", "hand", "actions", "rgb"):
                                j = k + int(key != "actions")
                                assert np.array_equal(b[key][:j], original[key][:j]), (
                                    key,
                                    i,
                                )
                        records.append((path, y, branch["steps"]))
                        alternate += 1
                    continue
                if y == 3 and a.rack == "matched" and path is None:
                    continue
                if y == 4 and a.rack != "teacher" and path is None and a.only_pairs:
                    continue
                if r["success"]:
                    assert r["stable"][y] == r["steps"]
                    records.append((f.with_suffix(".npz"), y, r["steps"]))
            assert len(set(hashes)) == 1
            ids.append(hashes[0][0])
    assert len(set(ids)) == len(ids)
    return records, alternate


def resumed_sources(a):
    # Include no geometry-generated trajectories or eligibility criteria here.
    seen = set()
    count = 0
    items = []
    for name, start, n in (("teach", 50, a.nominal), ("jitter", 200, a.jitter)):
        for i in range(start, start + n):
            p = a.root / name / f"{i:05d}"
            rows = [read(p / f"{k}.json") for k in range(5)]
            assert len({(r["initial"], r["start"], r["image"]) for r in rows}) == 1
            assert rows[0]["initial"] not in seen
            seen.add(rows[0]["initial"])
            q = a.root / a.continuations / "34/lift" / f"{i:05d}" / "0.json"
            eligible = rows[3]["success"]
            if eligible:
                z = read(q)
                assert (
                    z["initial"] == rows[3]["initial"]
                    and z["old"] == 3
                    and z["goal"] == 4
                )
                assert (
                    z["policy"] == "rlinf"
                    and z["stage"] == "lift"
                    and z["attempt"] == 0
                )
                eligible = z["success"] and (
                    rows[4]["success"] or a.rack == "resume-all"
                )
            for y, r in enumerate(rows):
                assert r["idx"] == i and r["label"] == y and r["chunk"] == 5
                if y >= 3 and not eligible:
                    continue
                if y == 4 and a.rack != "resume-control":
                    assert z["stable"][4] == z["steps"]
                    with np.load(q.with_suffix(".npz")) as w, np.load(p / "3.npz") as v:
                        k = z["fork"]
                        assert k == int(np.flatnonzero(v["checks"][:, 3])[0]) + 1
                        np.testing.assert_array_equal(v["init"], w["init"])
                        for field in ("states", "hand", "actions", "rgb", "checks"):
                            j = k + int(field in ("states", "hand"))
                            assert np.array_equal(v[field][:j], w[field][:j])
                    items.append((q.with_suffix(".npz"), y, z["steps"]))
                    count += 1
                elif r["success"]:
                    assert r["stable"][y] == r["steps"]
                    items.append((p / f"{y}.npz", y, r["steps"]))
    return items, count


def data(a):
    rows, alternate = sources(a)
    shared = {}
    if getattr(a, "add", None):
        assert not a.shared_with and a.add.resolve() != a.root.resolve()
        other = copy.copy(a)
        other.root = a.add
        second, cnt = sources(other)
        shared["subsets"] = [len(rows), len(second)]
        rows += second
        alternate += cnt
    if a.shared_with:
        from scene import frozen

        other = copy.copy(a)
        other.root = a.shared_with
        secondary, _ = sources(other)

        def key(r):
            path, label, _ = r
            return int(path.parent.name), label

        overlap = {key(v) for v in secondary}
        assert len(overlap) == len(secondary)
        rows = [row for row in rows if key(row) in overlap]
        assert len(rows) == len(set(map(key, rows)))
        ds = {}
        for r in rows:
            i, _ = key(r)
            if i not in ds:
                name = "teach" if i < 200 else "jitter"
                signature = []
                for root in [a.root, other.root]:
                    f = next((root / name / f"{i:05d}").glob("[01234].npz"))
                    with np.load(f) as d:
                        signature.append(d["init"])
                x, y = signature
                np.testing.assert_array_equal(x[8:], y[8:])
                assert x[0] == y[0] and not np.array_equal(x[1:8], y[1:8])
                ds[i] = frozen(x[8:])[:16]
        shared = {
            "paired_layouts": len(ds),
            "paired_keys": frozen(np.array(sorted(map(key, rows)), dtype="<i4"))[:16],
        }
        alternate = sum(y == 3 for _, y, _ in rows) if a.rack == "route" else 0
    regular = total = sum(n for _, _, n in rows)
    extra = []
    if getattr(a, "corrections", None):
        from recovery_data import manifest, subset

        extra, stats = manifest(
            a.corrections, a.first_case, a.train_cases, a.span, a.require_replay
        )
        shared.update(stats)
        assert 0 < a.corrective <= 1.0 - a.masked and stats["recovery_samples"] > 0
        total += stats["recovery_samples"]
    pixels = torch.empty((total, 2, 128, 128, 3), dtype=torch.uint8, device="cuda")
    all_ = []
    left = 0
    for f, y, n in rows:
        with np.load(f) as z:
            if "plans" in z:
                assert np.array_equal(z["actions"], z["plans"].reshape(-1, 7)[:n])
            else:
                assert (y == 3 and a.rack == "route") or (
                    y == 4 and a.rack in ("resumed", "resume-all")
                )
            image = z["rgb"]
            pixels[left : left + n].copy_(torch.from_numpy(image))
            hand = z["hand"]
            act = z["actions"].astype("f")
            traj = z["states"][:-1]
            flags = z["checks"]
            assert np.isfinite(traj).all() and np.isfinite(act).all()
        obj = int(y >= 3)
        assert flags[-1, 9 + y]
        xyz = np.concatenate((traj[:, 10:13], traj[:, 24:27], traj[:, 31:34]), axis=-1)
        xyz = (xyz - OBJECT) / SIZE
        x = proprio(
            hand, np.vstack((hand[0], hand[:-1])), np.vstack((NEUTRAL, act[:-1]))
        )
        frame = np.arange(n)
        ind = frame[:, None] + np.arange(LENGTH)
        grip = act[:, 6] > 0
        norm = np.c_[act[:, :6] / GAIN, grip]
        lookup = ind.clip(0, n - 1)
        # Pickup is defined on physical progress, not a language length.
        lifted = flags[:, 2 + obj]
        hold = int(np.flatnonzero(lifted)[0]) + 1
        assert grip[hold - 1] and hold < n
        c = np.tile(known(y), (n, 1))
        phase = np.stack((flags[:, obj], lifted, grip), axis=1)
        item = {
            "x": x,
            "c": c,
            "action": norm[lookup],
            "mask": ind < n,
            "xyz": xyz,
            "phase": phase,
            "until": hold - frame,
            "early": (frame < hold + 4),
        }
        all_.append(item)
        left += n
    assert left == regular
    for f, r, n in extra:
        sample, view = subset(f, r, n)
        pixels[left : left + n].copy_(torch.from_numpy(view))
        all_.append(sample)
        left += n
    assert left == total
    meta = {
        **shared,
        "samples": total,
        "episodes": len(rows),
        "alternate": alternate,
        "rack": a.rack,
        "intersection": a.intersection,
        "only_pairs": a.only_pairs,
        "route_limit": a.route_limit,
        "labels": np.bincount([y for _, y, _ in rows], minlength=5).tolist(),
    }
    out = {
        k: torch.as_tensor(
            np.concatenate([z[k] for z in all_]), dtype=torch.float32, device="cuda"
        )
        for k in all_[0]
    }
    out["pixels"] = pixels
    out["early_index"] = torch.where(out["early"] > 0)[0]
    if extra:
        assert int(out["early_index"].max()) < regular < total
        out["regular_size"] = regular
        out["correction_weight"] = a.corrective
        meta["corrective"] = a.corrective
    return out, meta


def loss(net, z, b, masked):
    size = z.get("regular_size", len(z["x"]))
    u = torch.randint(size, (b,), device="cuda")
    n = round(b * masked)
    if size < len(z["x"]):
        take = round(b * z["correction_weight"])
        assert 0 < take <= b - n
        u[-take:] = torch.randint(size, len(z["x"]), (take,), device="cuda")
    early = z["early_index"]
    u[:n] = early[torch.randint(len(early), (n,), device="cuda")]
    mask = z["mask"][u]
    label = z["action"][u]
    x = z["x"][u]
    cond = z["c"][u]
    xyz = z["xyz"][u].clamp(-6, 6)
    phase = z["phase"][u]
    im = z["pixels"][u]
    cond[:n, 2:] = 0.0
    if "vectors" in z:
        # Pair a trajectory with a random language activation of the same
        # meaning. These integer indices exist exclusively inside the sampler.
        bucket = cond[:, 2:].argmax(-1) + 2
        bucket[:n] = cond[:n, :2].argmax(-1)
        row = (torch.rand(b, device="cuda") * z["lengths"][bucket]).long()
        cond = z["vectors"][row + z["offsets"][bucket]].float()
    # When destination evidence is absent, stop imitating after pickup.
    # The unresolved examples do not see future destination-specific motion.
    # Maintain the grasp if the demonstration already reached lift height.
    stop = torch.arange(LENGTH, device="cuda")[None, :] >= z["until"][u[:n], None]
    label[:n, :, :6].masked_fill_(stop[:, :, None], 0.0)
    label[:n, :, 6].masked_fill_(stop, 1.0)
    if z.get("blind_count", 0):
        # The item has changed but its destination still requires reasoning.
        # Same random indices and same supervision budget as the full-target run.
        count = z["blind_count"]
        assert count <= take and "vectors" not in z
        left = z["until"][u[-count:]]
        active = left > 0
        cond[-count:, 2:].masked_fill_(active[:, None], 0.0)
        future = (
            torch.arange(LENGTH, device="cuda")[None, :] >= left[:, None]
        ) & active[:, None]
        label[-count:, :, :6].masked_fill_(future[:, :, None], 0.0)
        label[-count:, :, 6].masked_fill_(future, 1.0)
    dx = torch.rand(b, 1, device="cuda") < 0.22
    x[:, 9:18].masked_fill_(dx, 0.0)
    x[:, 18:].masked_fill_(torch.rand(b, 1, device="cuda") < 0.35, 0.0)
    x[:, :9] += torch.randn_like(x[:, :9]) * 0.005
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, coords, flag = net(im, x, cond)
    pred = pred.float()
    time_weight = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.8, 0.7, 0.55, 0.4], device="cuda")
    w = mask * time_weight
    move = F.smooth_l1_loss(pred[:, :, :6], label[:, :, :6], beta=0.2, reduction="none")
    move = move[:, :, :3].mean(2) + 0.35 * move[:, :, 3:].mean(2)
    grip = F.binary_cross_entropy_with_logits(
        pred[:, :, 6], label[:, :, 6], reduction="none"
    )
    geom = F.smooth_l1_loss(coords.float(), xyz, beta=0.1)
    aux = F.binary_cross_entropy_with_logits(flag.float(), phase)
    e = torch.stack(((move * w).mean(), (grip * w).mean(), geom, aux))
    return e @ torch.tensor([1.0, 0.35, 0.8, 0.05], device="cuda"), e.detach()


def train(a, preloaded=None):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    a.dest.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    z, meta = data(a) if preloaded is None else preloaded
    z, meta = dict(z), dict(meta)
    if getattr(a, "blind_count", 0):
        assert (
            a.corrections
            and not a.language_samples
            and 0 < a.blind_count <= round(a.bs * a.corrective)
        )
        z["blind_count"] = meta["blind_count"] = a.blind_count
    width = 7
    if a.language_samples:
        from alignment import bank

        stats, center, inv = bank(a.language_samples, z, a.pickup, a.include_cards)
        meta.update(stats)
        width = len(center)
    model = (
        Policy(a.width, a.blocks, width)
        .to(device="cuda", memory_format=torch.channels_last)
        .train()
    )
    if a.language_samples:
        model.semantic.center.copy_(center)
        model.semantic.inv.copy_(inv)
    if getattr(a, "initial", None):
        import hashlib

        model.load_state_dict(
            torch.load(a.initial, map_location="cpu", weights_only=True)
        )
        meta["initial"] = hashlib.sha256(a.initial.read_bytes()).hexdigest()[:20]
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=a.lr, betas=(0.9, 0.96), weight_decay=0.001, fused=True
    )
    params = sum(w.numel() for w in model.parameters())
    meta.update(
        params=params,
        width=a.width,
        blocks=a.blocks,
        lr=a.lr,
        bs=a.bs,
        seed=a.seed,
        steps=a.steps,
        masked=a.masked,
        nominal=a.nominal,
        jitter=a.jitter,
    )
    print(meta, "load", time.monotonic() - start, flush=True)
    names = ["move", "grip", "position", "contact"]
    ticks = []
    updates = []
    start = time.monotonic()
    for j in range(1, a.steps + 1):
        scale = min(1.0, j / 200) * (
            0.05 + 0.95 * (1 + math.cos(math.pi * (j - 1) / a.steps)) * 0.5
        )
        optimizer.param_groups[0]["lr"] = scale * a.lr
        optimizer.zero_grad(set_to_none=True)
        objective, detail = loss(model, z, a.bs, a.masked)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if j % 5 == 0:
            with torch.no_grad():
                tau = max(0.05, 5.0 / j)
                torch._foreach_lerp_(
                    list(ema.parameters()),
                    [p.detach() for p in model.parameters()],
                    tau,
                )
                for k, v in zip(ema.buffers(), model.buffers(), strict=True):
                    if k.is_floating_point():
                        k.lerp_(v, tau)
                    else:
                        k.copy_(v)
        ticks.append(detail)
        if j % 100 == 0 or j == a.steps:
            metrics = torch.stack(ticks).mean(0).tolist()
            assert all(math.isfinite(v) for v in metrics)
            row = dict(
                step=j,
                **dict(zip(names, metrics, strict=True)),
                secs=round(time.monotonic() - start, 3),
                mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            )
            print(json.dumps(row), flush=True)
            ticks = []
            updates.append(row)
        if j in {500, 1000, a.steps // 2, a.steps}:
            file = a.dest / f"{j}.pt"
            temp = file.with_suffix(".tmp")
            torch.save(ema.state_dict(), temp)
            temp.replace(file)
            (a.dest / "fit.json").write_text(
                json.dumps(dict(**meta, history=updates), allow_nan=False)
            )


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--nominal", type=int, default=32)
    p.add_argument("--jitter", type=int, default=56)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--seed", type=int, default=63195)
    p.add_argument("--steps", type=int, default=6500)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--masked", type=float, default=0.32)
    p.add_argument("--initial", type=Path)
    p.add_argument("--corrections", type=Path)
    p.add_argument("--first-case", type=int, default=13100)
    p.add_argument("--train-cases", type=int, default=288)
    p.add_argument("--span", type=int, default=28)
    p.add_argument("--corrective", type=float, default=0.25)
    p.add_argument("--blind-count", type=int, default=0)
    p.add_argument("--require-replay", action="store_true")
    p.add_argument(
        "--rack",
        choices=[
            "teacher",
            "route",
            "matched",
            "resumed",
            "resume-control",
            "resume-all",
        ],
        default="teacher",
    )
    p.add_argument("--continuations", default="polibranch")
    p.add_argument("--routes", default="routes")
    p.add_argument("--route-limit", type=int, default=3)
    p.add_argument("--only-pairs", action="store_true")
    p.add_argument("--shared-with", type=Path)
    p.add_argument("--add", type=Path)
    p.add_argument("--language-samples", type=Path)
    p.add_argument("--pickup", default="mean32")
    p.add_argument("--include-cards", action="store_true")
    p.add_argument("--intersection", action="store_true")
    return p


if __name__ == "__main__":
    train(arguments().parse_args())
