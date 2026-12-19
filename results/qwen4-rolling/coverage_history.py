"""Change the ten pre-switch camera frames without changing the hand or past commands."""

import argparse
from pathlib import Path

import numpy as np

from coverage_cases import read, save
from coverage_confirm import IDS, TARGET, path
from coverage_relocate import TASK, area, evaluate, name, other
from coverage_route import captured


def folder(c, i, w, swap):
    return c / "history" / f"{i:03d}x{w}" / ("keep" if swap else "return")


def label(s, w, swap):
    return f"earlier{s}n{w}a{int(swap)}go"


def initial(c):
    from contact import free_joints
    from coverage_swap import modified
    from tail_goals import restore, touches
    from world import make_env

    env = make_env(TASK, 10, False)
    try:
        joints = free_joints(env)
        for i in IDS:
            with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as z:
                src = dict(z)
            original = src["sim"]
            assert len(original) == 11
            for w in range(1, 5):
                objs = [TARGET, other(w)]
                slices = [joints[x + "_joint0"] for x in objs]
                swapped = np.stack([modified(x, slices, True) for x in original])
                with np.load(area(c, i, w) / "init.npz", allow_pickle=False) as prior:
                    assert np.array_equal(swapped[-1], prior["sim"][-1])
                for k, v in enumerate(swapped):
                    restore(env, v)
                    for u, obj in enumerate(objs):
                        assert np.array_equal(
                            v[slices[u]][:2], original[k, slices[1 - u]][:2]
                        )
                        assert not (touches(env, obj) - {"floor"}), (i, w, k, obj)
                for flip in (True, False):
                    sim = swapped.copy()
                    if not flip:
                        sim[-1] = original[-1]
                    out = folder(c, i, w, flip)
                    (out / "pairs").mkdir(exist_ok=True, parents=True)
                    np.savez_compressed(
                        out / f"pairs/{i:03d}.npz", **{**src, "sim": sim}
                    )
                    np.savez_compressed(
                        out / "init.npz", sim=sim, pre_actions=src["pre"]
                    )
                print("checked", i, w, flush=True)
    finally:
        env.close()


def altered(a, conn, i, w, row):
    from PIL import Image

    from coverage_run import assignment
    from encode import pack_unfiltered
    from grip_query import Observe

    base = folder(a.root, i, w, True)
    out = base.parent / "past"
    out.mkdir(exist_ok=True)
    obs = Observe(a.model, a.capture)
    owners = assignment(read(a.root / "input/pairs.json"))
    original = a.root / f"worker{owners[i]}/capture"
    try:
        for prev in (False, True):
            if not prev and w > 1:
                continue
            src = base / "init.npz" if prev else area(a.root, i, w) / "init.npz"
            conn.send(("history", TASK, str(src)))
            op, images = conn.recv()
            assert op == "history" and len(images) == 10
            for n, raw in enumerate(images):
                f = f"linear{i:03d}_past{n}.npy"
                old = np.load(original / f, allow_pickle=False)
                key = f"before{i:03d}x{w if prev else 0}x{n}"
                file = a.capture / (key + ".npy")
                if not file.exists():
                    rgb = Image.frombuffer("RGB", (400, 200), raw, "raw", "RGB", 0, 1)
                    obs.request(key, pack_unfiltered(rgb), row["initial"], "")
                z = np.load(file, allow_pickle=False)
                assert z.shape == old.shape == (9, 2048) and np.isfinite(z).all()
                if prev:
                    np.save(out / f, z, allow_pickle=False)
                else:
                    assert np.array_equal(z, old)
    finally:
        obs.s.close()
    return out


def live(a):
    import torch

    from coverage_focus import SEEDS, get_focus
    from coverage_light import launch
    from grip_live import run
    from replay_action import Captured

    torch.backends.cuda.matmul.allow_tf32 = True
    c = a.root
    items = {v["i"]: v for v in read(c / "input/pairs.json")}
    nets = [Captured(get_focus(c / "fit/ticked", "only8", s)) for s in SEEDS]
    conn, proc = launch(a.simulator)
    try:
        for i in IDS:
            for w in range(1, 5):
                row = items[i]
                past = altered(a, conn, i, w, row)
                for swap in (True, False):
                    a.inp = a.dest = folder(c, i, w, swap)
                    for s in range(3):
                        tag = label(s, w, swap)
                        target = a.dest / tag
                        if not (target / "complete.json").exists():
                            a.names = [tag]
                            run(
                                a,
                                conn,
                                {**row, "original": None},
                                nets[s],
                                {tag: row["new"]},
                                series_steps=140,
                                linear_png=True,
                                image_every=10,
                                history_dir=past,
                                elapsed=True,
                            )
                        src = reference(c, i, s, w, swap)
                        for key in ("digests", "states", "last"):
                            with (
                                np.load(target / "policy.npz", allow_pickle=False) as p,
                                np.load(src / "policy.npz", allow_pickle=False) as q,
                            ):
                                assert np.array_equal(p[key][0], q[key][0])
                        h = captured(c, f"linear{i:03d}_{tag}_000")
                        assert np.array_equal(
                            h, captured(c, f"linear{i:03d}_{src.name}_000")
                        )
        conn.send(("close",))
        assert proc.wait(timeout=60) == 0
        print("done history", flush=True)
    finally:
        conn.close()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=60)


def reference(c, i, s, w, swap):
    return (
        area(c, i, w) / name("ticked", s, w, 0)
        if swap
        else path(c, i, "ticked", s, 0, "go")
    )


def score(c):
    from world import make_env

    env = make_env(TASK, 10, False)
    try:
        for i in IDS:
            for w in range(1, 5):
                sites = np.array(read(area(c, i, w) / "ready.json")["sites_mm"])
                for swap in (True, False):
                    for s in range(3):
                        dest = folder(c, i, w, swap) / label(s, w, swap)
                        if (
                            not (dest / "complete.json").exists()
                            or (dest / "position.json").exists()
                        ):
                            continue
                        save(
                            dest / "position.json", evaluate(env, dest, w, swap, sites)
                        )
                        print(i, w, swap, s, flush=True)
    finally:
        env.close()


def compact(c, earlier):
    """Compare four combinations of past and current layout at matched control times."""
    from coverage_handoff import cutoffs

    base = {
        (r["i"], r["seed"], r["alternative"]): r
        for r in earlier
        if r["arm"] == "ticked" and not r["ask_other"]
    }
    assert len(base) == 36
    result = []
    for (i, s, w), r in sorted(base.items()):
        sites = np.array(read(area(c, i, w) / "ready.json")["sites_mm"])
        axis = sites[1] - sites[0]
        gap2 = axis @ axis
        assert gap2 > 0
        with np.load(c / f"input/pairs/{i:03d}.npz", allow_pickle=False) as src:
            tick = cutoffs(src)["reach"]
            assert tick * 100 == r["close_ms"]
            orig = src["sim"].copy()
            past = src["pre"].copy()
        changed = []
        for k in range(10):
            og = captured(c, f"linear{i:03d}_past{k}")
            assert np.array_equal(og, captured(c, f"before{i:03d}x0x{k}"))
            cur = captured(c, f"before{i:03d}x{w}x{k}")
            assert np.array_equal(
                cur,
                np.load(
                    folder(c, i, w, True).parent
                    / "past"
                    / f"linear{i:03d}_past{k}.npy",
                    allow_pickle=False,
                ),
            )
            changed.append(not np.array_equal(og, cur))
        z = {
            "i": i,
            "seed": s,
            "alternative": w,
            "changed": sum(changed),
            "gap_mm": float(np.sqrt(gap2)),
        }
        with np.load(
            reference(c, i, s, w, False) / "sim.npz", allow_pickle=False
        ) as sim:
            p0 = sim["poses"][tick, :2] * 1000
            xy0 = sim["poses"][0, :2] * 1000
        z["initial_mm"] = np.linalg.norm(xy0 - sites, axis=1).round(5).tolist()
        histories = []
        for swap in (True, False):
            tag = label(s, w, swap)
            dest = folder(c, i, w, swap) / tag
            prior = reference(c, i, s, w, swap)
            with (
                np.load(dest.parent / "init.npz", allow_pickle=False) as src,
                np.load(area(c, i, w) / "init.npz", allow_pickle=False) as a,
            ):
                sims = src["sim"]
                assert np.array_equal(src["pre_actions"], past)
                assert np.array_equal(sims[-1], a["sim"][-1] if swap else orig[-1])
                histories.append(sims[:-1])
                assert np.isin((sims[:-1] != orig[:-1]).sum(1), [2, 4]).all()
            pos = read(dest / "position.json")
            with (
                np.load(dest / "policy.npz", allow_pickle=False) as x,
                np.load(prior / "policy.npz", allow_pickle=False) as ref,
                np.load(dest / "sim.npz", allow_pickle=False) as sim,
                np.load(prior / "sim.npz", allow_pickle=False) as refsim,
            ):
                assert len(x["actions"]) == 140 and np.array_equal(
                    x["actions"], x["predictions"]
                )
                assert np.array_equal(sim["motion"][0], refsim["motion"][0])
                assert np.array_equal(x["states"], sim["poses"][:-1])
                for k in ("states", "last", "digests"):
                    assert np.array_equal(x[k][0], ref[k][0])
                h = np.stack(
                    [
                        captured(c, f"linear{i:03d}_{tag}_{t:03d}")
                        for t in range(0, 140, 10)
                    ]
                )
                assert np.array_equal(
                    h[0], captured(c, f"linear{i:03d}_{prior.name}_000")
                )
                assert np.array_equal(x["last"], h[:, 0].repeat(10, axis=0))
                xy = sim["poses"][tick, :2] * 1000
                p1 = refsim["poses"][tick, :2] * 1000
                assert np.allclose(
                    np.linalg.norm(p1 - sites, axis=1),
                    r["swapped" if swap else "original"]["at_demo_close_mm"],
                    atol=1e-5,
                    rtol=0,
                )
                pos.update(
                    {
                        "at_demo_close_mm": np.linalg.norm(xy - sites, axis=1)
                        .round(5)
                        .tolist(),
                        "translation_change": float(
                            np.linalg.norm(x["actions"][0, :3] - ref["actions"][0, :3])
                        ),
                        "shift_ratio": float((xy - p0) @ axis / gap2),
                        "prior_ratio": float((p1 - p0) @ axis / gap2),
                        "separation_mm": float(np.linalg.norm(xy - p1)),
                    }
                )
                z["keep" if swap else "return"] = pos
        assert np.array_equal(*histories)
        result.append(z)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("initial", "live", "score"))
    for k in ("root", "capture", "model", "simulator"):
        p.add_argument("--" + k, type=Path, required=k == "root")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if a.mode == "initial":
        initial(a.root)
    elif a.mode == "live":
        live(a)
    else:
        score(a.root)
