"""Causal proprioception, training-only composition, full physical replay required."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from bag_model import HISTORY, INDEX, XYZ_MEAN, XYZ_SPAN, M, intent, state
from bag_tasks import TRAIN
from bag_world import N
from scene import NEUTRAL, frozen
from student import GAIN, LENGTH


def load(f):
    return json.loads(f.with_suffix(".json").read_bytes())


def verified(f):
    r = load(f)
    a = load(Path("baudit") / f)
    assert (
        a["verified"]
        and a["success"] == r["success"]
        and a["steps"] == r["steps"]
        and a["targets"] == r["targets"]
        and a["begin"] == r["begin"]
    )
    assert f.parent.name == str(r["j"]) and f.stem == "".join(map(str, r["targets"]))
    return r


def sequence(major, early, start, limit):
    present = {}
    occupied = {}
    for name, leg in [(major, "one"), (major, "two")] + (
        [(early, "one")] if early else []
    ):
        for f in sorted((name / leg).glob("*/*.json")):
            j = int(f.parent.name)
            if not start <= j < limit:
                continue
            r = verified(f)
            demo = r["targets"]
            assert len(demo) == (1 if leg == "one" else 2)
            if len(demo) == 2:
                assert f.stem in TRAIN
            assert present.setdefault(j, r["initial"]) == r["initial"]
            n = r["steps"]
            if not r["success"]:
                continue
            assert r.get("render", True)
            kind = "prefix" if name == early else leg
            if kind == "prefix":
                # Additional independent singles are used up to pickup only,
                # not for a task-dependent choice of basket corner.
                with np.load(f.with_suffix(".npz")) as z:
                    grip = np.flatnonzero(z["actions"][:, 6] > 0)
                    assert len(grip) > 0
                    n = min(n, int(grip[0]) + 6)
            if leg == "one" and name == major:
                occupied[(j, demo[0])] = True
            if leg == "two":
                assert occupied[j, demo[0]]
            yield (f, kind, demo, n)
    assert set(present) == set(range(start, limit)) and len(
        set(present.values())
    ) == len(present)


def current(f, n, interval=None):
    with np.load(f.with_suffix(".npz")) as z:
        u = z["actions"].astype("f")
        h = z["hand"]
        rgb = z["rgb"][:n]
        if "rgb_first" in z:
            lo = int(z["rgb_first"])
            assert interval == (lo, len(rgb)) and lo + len(rgb) <= n
            # Only the training slice was rendered to disk.
            restored = np.zeros((n, *rgb.shape[1:]), dtype=rgb.dtype)
            restored[lo : lo + len(rgb)] = rgb
            rgb = restored
        obs = z["states"][:-1][:n]
        checks = z["checks"][:n]
        assert rgb.shape == (n, 2, 128, 128, 3) and rgb.dtype == np.uint8
        assert len(h) == len(u) and n <= len(h) and obs.shape == (n, 123)
        assert np.isfinite(u).all() and np.isfinite(h).all()
        assert frozen(obs[0]) == load(f)["start"]
    if f.parent.parent.name == "two":
        left = f.parents[2] / "one" / f.parent.name / f.stem[0]
        with np.load(left.with_suffix(".npz")) as z:
            np.testing.assert_array_equal(z["states"][-1], obs[0])
            keep = max(HISTORY) + 2
            h = np.vstack((z["hand"][-keep:], h))
            u = np.vstack((z["actions"][-keep:].astype("f"), u))
            assert len(h) > n
    return rgb, h, u, obs, checks


def example(f, kind, labels, n, interval=None):
    rgb, h, u, obs, check = current(f, n, interval)
    off = 0 if kind != "two" else len(h) - n
    s = state(h, np.vstack([h[0], h[:-1]]), np.vstack([NEUTRAL, u[:-1]]))
    idx = np.arange(n)
    history = np.concatenate([s[(idx + off - j).clip(0)] for j in HISTORY], axis=-1)
    arm = u[off : off + n]
    close = arm[:, 6] > 0
    windows = idx[:, None] + np.arange(LENGTH)
    teacher = np.c_[arm[:, :6] / GAIN, close][windows.clip(0, n - 1)]
    y = labels[-1]
    flag = np.c_[check[:, y], check[:, N + y], close]
    done = np.zeros((n, M), "f")
    who = INDEX.index(labels[0])
    if kind == "two":
        done[:, who] = 1.0
    if kind == "one":
        done[:, who] = np.clip((idx - n + 5) / 6.0, 0.0, 1.0)
    geometry = obs[:, 10:66].reshape(n, 8, 7)[:, INDEX, :3].astype("f")
    valid = geometry[:, :, 2] < 0.80
    xyz = (geometry - XYZ_MEAN) / XYZ_SPAN
    return rgb, {
        "x": history,
        "goal": np.tile(intent(labels), (n, 1)),
        "action": teacher,
        "mask": windows < n,
        "xyz": xyz.reshape(n, -1),
        "valid": np.repeat(valid, 3, -1),
        "done": done,
        "touch": flag,
        "route": np.full(n, kind == "two"),
        "first": np.full(n, who),
    }


def paths(root, start, count):
    dirs = {}
    for leg in ("one", "two"):
        for f in sorted((root / leg).glob("*/*.json")):
            if start <= int(f.parent.name) < start + count:
                dirs[f] = verified(f)
    return dirs


def prepare(a, extra=()):
    all_rows = list(sequence(a.root, a.earlier, a.start, a.start + a.count))
    n = sum(x[-1] for x in all_rows)
    assert n > 0
    if n > a.max_frames:
        rng = np.random.default_rng(a.seed + 11)
        rng.shuffle(all_rows)
        length = np.cumsum([x[-1] for x in all_rows])
        all_rows = sorted(all_rows[: int((length <= a.max_frames).sum())])
        n = sum(x[-1] for x in all_rows)
    # Optional training-only intervals. Keep these out of both regular draws.
    base_n = n
    n += sum(t[5] for t in extra)
    space = n * (2 * 128 * 128 * 3 + 940)
    assert torch.cuda.mem_get_info()[0] > space + 1900 * 2**20
    images = torch.empty(n, 2, 128, 128, 3, dtype=torch.uint8, device="cuda")
    records = []
    start = 0
    for i, t in enumerate([*all_rows, *extra]):
        rgb, x = example(*t[:4], interval=t[4:] or None)
        if len(t) == 6:
            lo, length = t[4:]
            segment = slice(lo, lo + length)
            rgb = np.ascontiguousarray(rgb[segment])
            x = {name: v[segment].copy() for name, v in x.items()}
            assert len(rgb) == length
        k = len(rgb)
        images[start : start + k].copy_(torch.from_numpy(rgb))
        start += k
        records.append(x)
        if (i + 1) % 250 == 0:
            print("read", i + 1, len(all_rows), start, flush=True)
    assert start == n
    z = {
        name: torch.as_tensor(
            np.concatenate([v[name] for v in records]),
            device="cuda",
            dtype=torch.float32,
        )
        for name in records[0]
    }
    z["im"] = images
    z["first"] = z["first"].long()
    z["one"] = torch.where(z["route"][:base_n] == 0)[0]
    z["two"] = torch.where(z["route"][:base_n] > 0)[0]
    if extra:
        z["focus"] = torch.arange(base_n, n, device="cuda")
        assert not torch.count_nonzero(z["route"][base_n:])
    assert min(len(z["one"]), len(z["two"])) > 0
    choices = [[INDEX.index(int(v[1])) for v in TRAIN if int(v[0]) == k] for k in INDEX]
    assert all(len(x) == 3 for x in choices)
    z["others"] = torch.as_tensor(choices, dtype=torch.long, device="cuda")
    z["identity"] = torch.eye(M, device="cuda")
    meta = {
        "samples": base_n,
        "one": len(z["one"]),
        "two": len(z["two"]),
        "episodes": len(all_rows),
        "counts": dict(Counter(f"{kind}/{f.stem}" for f, kind, _, _ in all_rows)),
        "cases": a.count,
        "start": a.start,
        "end": a.start + a.count - 1,
        "early": bool(a.earlier),
    }
    return z, meta
