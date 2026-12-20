"""Read two ordered pickup slots from the same causal stream of column vectors."""

import argparse
import json
from pathlib import Path

import numpy as np
from state_fit import fit

ITEMS = "012456"


def phase(rows, mark):
    tag = mark[0]
    if mark == "last":
        return rows[-1]
    n = int(mark[1:])
    assert tag in ("m", "z")
    return np.mean(rows[:n] if tag == "m" else rows[-n:], axis=0, dtype="f")


def prob(z, scale):
    z = np.asarray(z, "f")
    p = np.exp((z - z.max()) * scale)
    return p / p.sum()


class Slots:
    def __init__(self, file):
        with np.load(file) as z:
            self.width = int(z["width"])
            self.first = str(z["early"])
            self.second = str(z["late"])
            self.effort = str(z["effort"])
            self.style = str(z["style"])
            self.temp = float(z["temp"])
            self.wp, self.bp = z["wp"], z["bp"]
            self.wb, self.bb = z["wb"], z["bb"]
            self.wf, self.bf = z["wf"], z["bf"]
        assert self.first[0] == "m"
        self.depth = int(self.first[1:])
        assert self.wp.shape == self.wb.shape == self.wf.shape == (6, self.width)
        assert self.effort != "off" or self.depth == 1

    def __call__(self, first, second=None, short=False):
        assert first.shape == (self.width,)
        p = (self.wf @ first + self.bf) if short else (self.wp @ first + self.bp)
        gap = float(np.diff(np.sort(p)[-2:])[0])
        a = prob(p, self.temp)
        if second is None:
            return np.r_[a, np.zeros_like(a)], gap
        assert second.shape == first.shape
        b = prob(self.wb @ second + self.bb, self.temp)
        return np.r_[a, b], gap


def load(root):
    result = []
    for file in sorted(root.glob("*.json")):
        v = json.loads(file.read_bytes())
        with np.load(file.with_suffix(".npz")) as z:
            h = {k: z[k].astype("f") for k in z.files}
        assert ("last" in h) == (v["answer_at"] > 0)
        assert "m1" in h and h["m1"].shape == (v["width"],)
        result.append((v, h))
    assert len(result) == {"train": 432, "dev": 48, "initial": 360}[root.name] and all(
        v["split"] == root.name for v, h in result
    )
    return result


def matrices(data, key, slot):
    f = [(x[key], ITEMS.index(r["code"][slot])) for r, x in data if key in x]
    x, y = zip(*f, strict=True)
    return np.array(x, dtype="d"), np.array(y, dtype=int)


def evaluate(train, dev, key, slot, reg):
    x, y = matrices(train, key, slot)
    assert set(y) == set(range(6))
    w, b = fit(x, y, reg)
    row = [(ITEMS.index(r["code"][slot]), h.get(key)) for r, h in dev]
    correct = np.array(
        [(int(v is not None and np.argmax(w @ v + b) == c)) for c, v in row]
    )
    seen = np.array([v is not None for c, v in row])
    gaps = [float(np.diff(np.sort(w @ v + b)[-2:])[0]) for c, v in row if v is not None]
    info = {
        "n": len(x),
        "key": key,
        "reg": reg,
        "slot": slot,
        "count": len(row),
        "seen": int(seen.sum()),
        "ok": int(correct.sum()),
        "median": round(float(np.median(gaps)), 5) if gaps else 0.0,
    }
    return (w, b), info


def run(a):
    output = {}
    for mode in a.modes:
        root = a.root / a.style / mode
        tr = load(root / "train")
        dev = load(root / "dev")
        assert len({z["code"] for z, x in tr}) == 18 and {z["code"] for z, x in tr} >= {
            z["code"] for z, x in dev
        }
        widths = {z["width"] for z, x in tr + dev}
        assert len(widths) == 1 and {z["style"] for z, x in tr + dev} == {a.style}
        primary = "m1" if mode == "off" else a.primary
        final = "last" if mode == "off" else a.final
        ext = tr
        if a.initial and mode != "off":
            add = load(a.initial / a.style / mode / "initial")
            assert len({z["code"] for z, h in add}) == 6 and all(
                len(z["code"]) == 1 for z, h in add
            )
            ext = tr + add
        (wp, bp), front = evaluate(ext, dev, primary, 0, a.first_reg or a.reg)
        (wf, bf), fallback = evaluate(ext, dev, "m1", 0, a.first_reg or a.reg)
        (wb, bb), back = evaluate(tr, dev, final, 1, a.reg)
        out = a.dest / (mode + ".npz")
        out.parent.mkdir(exist_ok=True, parents=True)
        np.savez(
            out,
            width=int(next(iter(widths))),
            early=primary,
            late=final,
            effort=mode,
            style=a.style,
            temp=a.temp,
            reg=a.reg,
            first_reg=a.first_reg or a.reg,
            first_train=len(ext),
            wp=wp,
            bp=bp,
            wb=wb,
            bb=bb,
            wf=wf,
            bf=bf,
        )
        slots = Slots(out)

        def judge(seq, primary=primary, final=final, slots=slots):
            results = []
            for v, h in seq:
                f = primary in h
                p, g = slots(h[primary if f else "m1"], h.get(final), not f)
                x, y = np.split(p, 2)
                code = ITEMS[np.argmax(x)] + (ITEMS[np.argmax(y)] if y.sum() else "?")
                results.append(
                    (
                        code[0] == v["code"][0],
                        code[1] == v["code"][1],
                        code == v["code"],
                        v["monitor"] == v["code"],
                        v["answer_at"] > 0,
                        g,
                        min(x.max(), y.max()),
                    )
                )
            cols = list(zip(*results, strict=True))
            return {
                "n": len(seq),
                "first": sum(cols[0]),
                "second": sum(cols[1]),
                "both": sum(cols[2]),
                "text": sum(cols[3]),
                "ready": sum(cols[4]),
                "firstgap": np.round(np.quantile(cols[5], [0.05, 0.5]), 4).tolist(),
                "min_weight": np.round(np.quantile(cols[6], [0.05, 0.5]), 4).tolist(),
            }

        report = {
            "first": front,
            "second": back,
            "fallback": fallback,
            "train": judge(tr),
            "dev": judge(dev),
        }
        if a.sweep:
            table = []
            for slot, keys in enumerate(
                [
                    ["m1", "m4", "m8", "m16", "m32", "m64"],
                    ["last", "z8", "z16", "z32", "z64"],
                ]
            ):
                if mode == "off":
                    keys = keys[:1]
                for k in keys:
                    for reg in (0.01, 0.1, 1.0):
                        if not any(k in x for z, x in tr):
                            continue
                        table.append(
                            evaluate(tr if slot else ext, dev, k, slot, reg)[1]
                        )
            report["sweep"] = table
        output[mode] = report
        print(a.dest, mode, report["train"], report["dev"])
    (a.dest / "quality.json").write_text(
        json.dumps(output, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--modes", nargs="+", default=["high", "off"])
    p.add_argument("--style", default="reverse")
    p.add_argument("--primary", default="m16")
    p.add_argument("--final", default="last")
    p.add_argument("--reg", type=float, default=0.1)
    p.add_argument("--temp", type=float, default=48.0)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--initial", type=Path)
    p.add_argument("--first-reg", type=float)
    run(p.parse_args())
