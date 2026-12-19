"""Export / recheck anonymous aggregate moments and contrasts with NumPy only."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from switch_summary import GROUPS, group_report, report

KEYS = ("pairs", "pooled", "byseed", "sums")
NAMES = ("archived", "serial", "shared")
FILES = ("switch_archived.json", "switch_serial.json", "switch_shared.json")


def validate(name, z):
    groups = ["two_requests"] if name == "shared" else list(GROUPS)
    assert set(z) == {f"{g}_{k}" for g in groups for k in KEYS}
    for g in groups:
        n = z[g + "_pairs"]
        assert n.ndim == 1 and int(n.sum()) == GROUPS[g] and (n >= 1).all()
        L = len(n)
        shapes = {
            "pairs": (L,),
            "pooled": (2, 2, 11, L),
            "byseed": (2, 3, 2, 11, L),
            "sums": (2, 3, 2, 11, L, 6),
        }
        for k, shape in shapes.items():
            a = z[g + "_" + k]
            assert (
                a.shape == shape and a.dtype.kind in ("f", "i") and np.isfinite(a).all()
            )


def pack(paths, out):
    obj = {}
    for name, path in zip(NAMES, paths, strict=True):
        with np.load(path, allow_pickle=False) as z:
            validate(name, z)
            obj[name] = {k: z[k].tolist() for k in sorted(z.files)}
    blob = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    out.write_bytes(gzip.compress(blob, mtime=0))


def paired(data):
    n = data["two_requests_pairs"]
    L = len(n)
    w = np.random.default_rng(4049).multinomial(L, np.full(L, 1 / L), size=5000)

    def stat(delta):
        q = (w @ delta) / (w @ n)
        return {
            "net_pairs": int(delta.sum()),
            "change": round(float(delta.sum() / n.sum()), 9),
            "ci95": np.quantile(q, [0.025, 0.975]).round(9).tolist(),
        }

    wins = data["two_requests_pooled"]
    return {
        side: {
            mode: stat(wins[j, 0, b] - wins[j, 0, a])
            for mode, a, b in [
                ("10_minus_1", 0, 9),
                ("consistent_minus_10", 9, 10),
                ("consistent_minus_1", 0, 10),
            ]
        }
        for j, side in enumerate(["early", "full"])
    }


def assert_close(v, w):
    if isinstance(v, dict):
        assert set(v) == set(w)
        for k in v:
            assert_close(v[k], w[k])
    elif isinstance(v, list) and v and isinstance(v[0], str):
        assert v == list(w)
    else:
        np.testing.assert_allclose(v, w, atol=2e-8, rtol=2e-8)


def check(path, folder, export):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    assert set(obj) == set(NAMES)
    for name, f in zip(NAMES, FILES, strict=True):
        d = {k: np.asarray(v) for k, v in obj[name].items()}
        validate(name, d)
        stored = json.loads((folder / f).read_text())
        if name == "shared":
            calculated = group_report(d, "two_requests")
            assert_close(stored["shared"], calculated)
            delta = paired(d)
            if export:
                (folder / "switch_differences.json").write_text(
                    json.dumps(delta, indent=2) + "\n"
                )
            assert_close(
                json.loads((folder / "switch_differences.json").read_text()), delta
            )
            print("shared differences", delta["full"])
        else:
            computed = report(d)
            assert_close(stored, computed)
            calculated = computed["two_requests"]
        r = calculated["all7"]["full"]
        print(
            name,
            "P at m=1 and 10",
            r["value"][0][0],
            r["value"][9][0],
            "wins",
            r["wins"][0],
            r["wins"][9],
            r["wins"][10],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("."))
    p.add_argument(
        "--pack", type=Path, nargs=3, metavar=("ARCHIVED", "SERIAL", "SHARED")
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    path = args.folder / "switch_moments.json.gz"
    if args.pack:
        pack(args.pack, path)
    check(path, args.folder, bool(args.pack))
