"""Cross-check fixed language decisions and the learned grasping controls on 50 resets."""

import argparse
from pathlib import Path

import numpy as np
from pro_stats import key
from report import get
from scene import frozen

from extract import read, save

MODES = ("aligned", "moved", "local", "world_moved", "world")


def collect(root, live, src, folder, group="swap", methods=MODES):
    out = {}
    g = [x for x in live if x["mode"] == "aligned" and x["group"] == group]
    assert len(g) == 50 and all(r["who"] == "qwen" for r in g)
    for mode in methods:
        batch = []
        for r in sorted(g, key=key):
            name = r["family"] + "/" + f"{r['case']:03d}"
            original = root / src / name
            raw = read(original.with_suffix(".json"))
            f = folder / mode / name
            row = read((root / f).with_suffix(".json"))
            a = read((root / "audit" / f).with_suffix(".json"))
            assert row["method"] == "fixed" and row["mode"] == mode
            assert a["verified"] and all(
                a[k] == row[k] for k in ["goal", "steps", "success"]
            )
            assert all(
                row[k] == raw[k]
                for k in (
                    "case",
                    "family",
                    "goal",
                    "init",
                    "start",
                    "question",
                    "signals",
                )
            )
            assert row["init"][:16] == r["init"] and row["start"][:16] == r["reset"]
            final = [s for s in row["signals"] if s["active"] and s["stage"] == "dest"]
            assert bool(final) == ("choice" in r)
            if final:
                v = final[0]["value"]
                assert [int(np.argmax(v[:2])), int(np.argmax(v[2:6]))] == r["choice"]
            with np.load(original.with_suffix(".npz")) as z:
                old, img = z["actions"], z["motor_rgb"]
                old_requests = z["calls"][:, :2]
            assert frozen(old)[:16] == row["source_control"]
            assert row["first_image"] == (frozen(img[0])[:16] if len(img) else None)
            with np.load((root / f).with_suffix(".npz")) as z:
                u, b, used, curve, plans = (
                    z["actions"],
                    z["checks"],
                    z["used"],
                    z["curve"],
                    z["plans"],
                )
                assert len(b) == len(used) == row["steps"] == len(u)
                assert np.isfinite(u).all() and np.isfinite(z["states"]).all()
                if mode == "aligned":
                    np.testing.assert_array_equal(u, old)
                    np.testing.assert_array_equal(
                        z["requests"].reshape(-1, 4)[:, :2], old_requests
                    )
                elif len(plans):
                    assert len(plans) == len(curve) == len(z["requests"])
                    ref = used[:, 0] >= 0
                    rows, idx = used[ref].T
                    np.testing.assert_array_equal(plans[rows, idx], u[ref])
                    first = np.flatnonzero(old_requests[:, 0] < 240)
                    assert first.size
                    assert z["requests"][0, 0] == old_requests[0, 0]
                    off = z["requests"]
                    # The request log counts distinct delivery ticks.
                    stages = {s["tick"]: s for s in raw["signals"] if s["active"]}
                    ids = sorted(stages)
                    assert np.array_equal(
                        np.searchsorted(ids, off[:, 0], side="right") - 1, off[:, 2]
                    )
                    assert np.array_equal(
                        np.searchsorted(ids, np.flatnonzero(ref), side="right") - 1,
                        off[rows, 2],
                    )
                c = np.flatnonzero(curve[:, 3]) if len(curve) else []
                if "transport" in row:
                    assert row["transport"] == (
                        int(z["requests"][c[0], 0]) if len(c) else None
                    )
                    length = len(old) if not len(c) else row["transport"]
                    np.testing.assert_array_equal(old[:length], u[:length])
                g0 = row["goal"]
                assert row["success"] == (row["stable"][g0] > 0)
                assert row["steps"] <= 240
                assert row["success"] == bool(b[-1, 12 + g0])
                assert bool(row["lift"][r["item"]]) == bool(b[:, 2 + r["item"]].any())
                batch.append(
                    {
                        "family": r["family"],
                        "case": r["case"],
                        "goal": r["goal"],
                        "mode": mode,
                        "init": r["init"],
                        "reset": r["reset"],
                        "image": row["first_image"],
                        "control": frozen(u)[:16],
                        "orig": row["source_control"],
                        "ok": row["success"],
                        "first": row["first"][g0],
                        "held": a["still"],
                        "steps": row["steps"],
                        "restored": len(row["restored"]),
                        "lifted": row["lift"][r["item"]],
                        "carried": bool(len(c)),
                        "error": row["pickup_error"],
                        "correct": r.get("choice") == [r["item"], r["site"]],
                        **(
                            {
                                "prefix": frozen(u[:length])[:16],
                                "handoff": row["transport"],
                                "weight": row["device"]["digest"],
                            }
                            if "transport" in row
                            else {}
                        ),
                    }
                )
        out[mode] = batch
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--live", type=Path, default=Path("pro-q.gz"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--src", type=Path, default=Path("proQ/aligned"))
    p.add_argument("--folder", type=Path, default=Path("reachFork"))
    a = p.parse_args()
    data = collect(a.root, get(a.live), a.src, a.folder)
    print(sum(map(len, data.values())), flush=True)
    save(a.out, data)
