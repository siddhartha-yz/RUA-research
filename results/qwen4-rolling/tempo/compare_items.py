"""Keep exactly the same stream. Change which states predict the item, never the place."""

import argparse
import json
from pathlib import Path

import numpy as np
from motor_map import Latent
from report import get, key

from extract import read, save


def paired(data, root, dirs):
    out = []
    for source, version, alt in dirs:
        old = Latent(root / (alt + ".npz"), 32, True)
        new = Latent(root / (version + ".npz"), 32, True)
        assert old.history == 1 and new.history == 16
        for w in ("u", "bu", "p", "d"):
            np.testing.assert_array_equal(getattr(new, w), getattr(old, w))
        for r in data["runs"][source]:
            folder = (
                root
                / source
                / r["kind"]
                / r["family"]
                / f"{r['case']:03d}"
                / str(r["pair"])
            )
            info = read(folder.with_suffix(".json"))
            if not r.get("choice_live") or r["kind"] != "parallel":
                continue
            with np.load(folder.with_suffix(".npz")) as zz:
                h = zz["activations"][
                    next(
                        i for i, u in enumerate(info["signals"]) if u["stage"] == "dest"
                    )
                ]
            a = h[: old.width]
            b = h[old.width :]
            assert a.shape == b.shape

            def scores(t, h, x):
                z, _ = t("dest", h)
                item = int((t.i @ x + t.bi).argmax())
                return [int(z[2:].argmax()), item]

            x = scores(old, a, a)
            y = scores(new, h, b)
            assert y[0] == r["choice"]
            out.append(
                {
                    "source": source,
                    "family": r["family"],
                    "case": r["case"],
                    "pair": r["pair"],
                    "goal": r["goal"],
                    "last": x,
                    "window": y,
                    "site": int((new.u @ a + new.bu).argmax()),
                }
            )
    return out


def total(rows):
    out = {}
    for src in sorted({r["source"] for r in rows}):
        for fam in ["all", "quote", "dispatch"]:
            z = [
                r
                for r in rows
                if r["source"] == src and (r["family"] == fam or fam == "all")
            ]
            assert len(z) == len({key(r) for r in z})

            def hit(k, z=z):
                return sum(r[k][0] == r["goal"] for r in z)

            def good(k, z=z):
                return sum(r[k][1] == int(r["goal"] >= 3) for r in z)

            out[src + "/" + fam] = {
                "n": len(z),
                "last": hit("last"),
                "window": hit("window"),
                "item_last": good("last"),
                "item_window": good("window"),
                "site": sum(r["site"] == [0, 1, 2, 3, 2][r["goal"]] for r in z),
                "gain": sum(r["last"][0] != r["goal"] == r["window"][0] for r in z),
                "loss": sum(r["last"][0] == r["goal"] != r["window"][0] for r in z),
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--runs", type=Path)
    p.add_argument("--spec", nargs=3, action="append")
    a = p.parse_args()
    if a.root:
        inp = get(a.runs)
        s = a.spec or [
            ("hsmooth", "depth/smooth", "depth/deep16"),
            ("lsmooth", "no_menu/smooth", "no_menu/v16"),
        ]
        save(a.file, paired(inp, a.root, s))
    else:
        print(json.dumps(total(get(a.file)), allow_nan=False, sort_keys=True, indent=2))
