"""Open loop only: send clean labels or replace individual components of the recorded command."""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read, save

WEIGHTS = ("s2", "w8", "repair")
PARTS = {
    "all": slice(None),
    "arm": slice(6),
    "xyz": slice(3),
    "rot": slice(3, 6),
    "grip": slice(6, 7),
}
SEED = 20261219
NOISE_SLOT = 0


def load(c):
    root = c / "offline"
    ids = read(root / "id.json")
    assert len(set(ids)) == len(ids) == 58
    with np.load(root / "reference.npz", allow_pickle=False) as f:
        y, n, t = (f[k] for k in ("target", "steps", "times"))
    pred = {}
    for tag in WEIGHTS:
        with np.load(root / f"{tag}_{SEED}.npz", allow_pickle=False) as f:
            pred[tag] = f["roll"][NOISE_SLOT]
        assert pred[tag].shape == y.shape and np.isfinite(pred[tag]).all()
    return ids, y, n, t, pred


def schedule(bank, row, pair):
    ids, labels, lengths, times, preds = bank
    i = ids.index(row["id"])
    for b, name in enumerate(("stay", "go")):
        actual = pair[f"a{b}"]
        n = len(actual)
        assert n == lengths[i, b]
        label = labels[i, b, :n].astype(float)
        assert np.array_equal(label[:, 6], actual[:, 6])
        assert np.isfinite(label).all() and np.max(abs(label)) <= 1.000001
        close = int(times[i, b, 1]) if b else None
        if b:
            assert close > 0 and actual[close - 1, 6] < 0 and actual[close, 6] > 0
        yield "label_" + name, b, close, actual, label, label
        if not b:
            continue
        for tag in WEIGHTS:
            x = preds[tag][i, b, :n]
            for key, sl in PARTS.items():
                p = actual.copy()
                p[:, sl] = x[:, sl]
                assert np.isfinite(p).all() and np.max(abs(p)) <= 1.000001
                yield tag + "_" + key, b, close, actual, label, p


def evaluate(env, c, row, pair, key, b, close, actual, label, p):
    from contact import free_joints
    from grip_later import score_one
    from tail_replay import replay

    i = row["i"]
    stem = f"{i:03d}"
    f = c / "trace" / stem / key
    f.mkdir(parents=True, exist_ok=True)
    replay(env, pair["sim"][-1], pair["pre"][-10:], p, f / "sim.npz")
    np.save(f / "command.npy", p, allow_pickle=False)
    result = score_one(env, row, row["target"], f, len(p), demonstration=True)
    with np.load(f / "sim.npz", allow_pickle=False) as z:
        poses, path = z["poses"], z["motion"]
    with np.load(
        c / "demos" / stem / ("demogo" if b else "demostay") / "sim.npz",
        allow_pickle=False,
    ) as z:
        ref = z["poses"]
        assert np.array_equal(path[0], z["motion"][0])
    assert np.array_equal(poses[0], ref[0])
    gap = 1000 * np.linalg.norm(ref[:, :3] - poses[:, :3], axis=1)
    x = free_joints(env)[row["object"] + "_joint0"]
    with np.load(c / "origins" / (stem + ".npz"), allow_pickle=False) as z:
        home = z["state"][0, x]
    ends = float(np.linalg.norm(path[-1, x][:2] - home[:2]) * 1000)
    land = result["first"]["outcome"]
    item = {
        "steps": len(p),
        "first": land,
        "second": result["second"]["outcome"],
        "hit": bool(result["contact_ms"]),
        "raised": bool(result["contact_off_floor_ms"]),
        "success": bool(land == "out" and result["second"]["outcome"] == "in")
        if b
        else land == "in",
        "at_close_mm": round(float(gap[close]), 4) if b else None,
        "at_second_mm": round(float(gap[10]), 4),
        "end_gap_mm": round(ends, 4),
        "max_mm": round(float(gap.max()), 4),
        "rms_cmd_xyz": round(
            float(np.sqrt(np.mean((actual[:, :3] - p[:, :3]) ** 2))), 8
        ),
        "rms_label_xyz": round(
            float(np.sqrt(np.mean((label[:, :3] - p[:, :3]) ** 2))), 8
        ),
        "grip_disagrees": int((np.sign(p[:, 6]) != np.sign(actual[:, 6])).sum()),
    }
    temp = f / "output.tmp"
    save(temp, item)
    temp.rename(f / "scores.json")
    print(i, key, land, item["second"], item["at_close_mm"], flush=True)


def compact(c, rows):
    bank = load(c)
    out = []
    for row in rows:
        stem = f"{row['i']:03d}"
        r = {"i": row["i"]}
        with np.load(c / f"input/pairs/{stem}.npz", allow_pickle=False) as q:
            for k, b, _close, actual, label, p in schedule(bank, row, q):
                folder = c / "trace" / stem / k
                assert np.array_equal(
                    np.load(folder / "command.npy", allow_pickle=False), p
                )
                s = r[k] = read(folder / "scores.json")
                assert s["steps"] == len(actual)
                assert s["grip_disagrees"] == int(
                    (np.sign(p[:, 6]) != np.sign(actual[:, 6])).sum()
                )
                assert s["rms_label_xyz"] == round(
                    float(np.sqrt(np.mean((label[:, :3] - p[:, :3]) ** 2))), 8
                )
                assert s["success"] == (
                    s["first"] == "out" and s["second"] == "in"
                    if b
                    else s["first"] == "in"
                )
        assert len(r) == 18
        out.append(r)
    return out


def main(a):
    from world import make_env

    c = a.root
    bank = load(c)
    env = task = None
    try:
        rows = sorted(read(c / "input/pairs.json"), key=lambda r: (r["task"], r["i"]))
        for row in rows[a.worker - 1 :: a.workers]:
            i = row["i"]
            with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as q:
                for data in schedule(bank, row, q):
                    key = data[0]
                    if (a.group == "labels" and not key.startswith("label")) or (
                        a.group == "pred" and key.startswith("label")
                    ):
                        continue
                    folder = c / f"trace/{i:03d}" / key
                    if (folder / "scores.json").is_file():
                        assert np.array_equal(
                            np.load(folder / "command.npy", allow_pickle=False),
                            data[-1],
                        )
                        continue
                    if task != row["task"]:
                        if env is not None:
                            env.close()
                        task = row["task"]
                        env = make_env(task, 10, False)
                    evaluate(env, c, row, q, *data)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=1)
    p.add_argument("--group", choices=("all", "labels", "pred"), default="all")
    a = p.parse_args()
    if not __debug__ or not 1 <= a.worker <= a.workers:
        raise ValueError("Enable assertions and specify a valid worker.")
    main(a)
