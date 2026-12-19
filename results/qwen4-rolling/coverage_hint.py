"""Training diagnostics only. True object identity and position MUST NOT reach autonomous runs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coverage_cases import read, save
from coverage_change import model
from coverage_contrast import PAIRS, SEEDS, evaluate, fit, load
from policy import CONTEXT, Expert

TYPES = (
    "alphabet_soup",
    "bbq_sauce",
    "butter",
    "chocolate_pudding",
    "cream_cheese",
    "ketchup",
    "milk",
    "orange_juice",
    "salad_dressing",
    "tomato_sauce",
)
MODES = ("blank", "category", "xy")


class Hint(Expert):
    def __init__(self, original):
        super().__init__()
        self.load_state_dict(original.state_dict(), strict=True)
        self.extra = nn.Linear(len(TYPES), self.tags.shape[-1], bias=False)
        nn.init.zeros_(self.extra.weight)

    def project(self, c):
        h = super().project(c[..., :CONTEXT].contiguous())
        q = c[:, :1, CONTEXT:].contiguous()
        return h + self.extra(q)


def add_input(root, data, tr):
    h, x, age, y = data
    cases = read(root / "place_in/index.json")
    place = read(root / "places/points.json")
    label = np.array(
        [[TYPES.index(name.removesuffix("_1")) for name in q["objects"]] for q in cases]
    )
    category = np.eye(10, dtype=np.float32)[label]
    xyz = np.array([q["xyz"] for q in place])
    assert xyz.shape == (30, 3, 3) and np.isfinite(xyz).all()
    assert all(
        r["i"] == p["i"] == i for i, (r, p) in enumerate(zip(cases, place, strict=True))
    )
    delta = np.zeros_like(category)
    delta[:, :, :2] = xyz[:, :, :2] - x.cpu().numpy()[:, None, :2]
    ix = tr.cpu().numpy()
    seen = np.isin(label, label[ix].ravel())
    flags = [[bool(row[u] and row[v]) for u, v in PAIRS] for row in seen]

    def center(code):
        code = code.astype(float)
        shift = code[ix].mean((0, 1))
        scale = np.sqrt(((code[ix] - shift) ** 2).mean())
        assert scale > 0
        norm = (code - shift) / scale
        assert np.isclose(np.mean(norm[ix] ** 2), 1)
        return norm.astype(np.float32)

    extra = {
        "blank": np.zeros_like(category),
        "category": center(category),
        "xy": center(delta),
    }

    def encode(z):
        code = torch.as_tensor(z, device="cuda")[:, None, :, None, :].expand(
            *h.shape[:-1], len(TYPES)
        )
        return torch.cat([h, code], -1), x, age, y

    return {k: encode(v) for k, v in extra.items()}, flags


def swap_test(net, data):
    h, x, age, y = data
    results = []
    for m, (a, b) in enumerate(PAIRS):
        c = h.clone()
        c[:, :, [a, b], :, CONTEXT:] = h[:, :, [b, a], :, CONTEXT:]
        assert torch.equal(c[..., :CONTEXT], h[..., :CONTEXT])
        results.append(evaluate(net, (c, x, age, y))[:, :, m])
    return np.stack(results, 2)


def main(a):
    torch.backends.cuda.matmul.allow_tf32 = True
    c = a.root
    _meta, data, tr = load(c / "names_in", c / "conditions")
    states, flags = add_input(c, data, tr)
    out = c / "hint"
    out.mkdir(exist_ok=False)
    save(out / "flags.json", flags)
    results = {k: [] for k in (*MODES, "swapped")}
    history = {k: [] for k in MODES}
    fingerprint = {}
    for j, seed in enumerate(SEEDS):
        original = model(c / "fit", "repair", seed)
        for k in MODES:
            net = Hint(original).cuda()
            assert sum(q.numel() for q in net.parameters()) == 1163687 + 1600
            history_j = fit(net, "three", states[k], tr, j)
            bits = history_j.pop("random")
            assert bits == fingerprint.setdefault(seed, bits)
            history[k].append(history_j)
            torch.save(net.state_dict(), out / f"{k}_{seed}.pt")
            torch.backends.cuda.matmul.allow_tf32 = False
            values = evaluate(net, states[k])
            results[k].append(values)
            if k == "xy":
                results["swapped"].append(swap_test(net, states[k]))
            torch.backends.cuda.matmul.allow_tf32 = True
            print(j, k, history_j, flush=True)
    res = {k: np.stack(v, 1) for k, v in results.items()}
    with np.load(c / "contrast/contrasts.npz", allow_pickle=False) as z:
        difference = float(abs(res["blank"] - z["three"]).max())
    np.savez_compressed(out / "scores.npz", **res)
    save(out / "log.json", {"training": history, "blank_max_change": difference})
    print("Max scores change in blank", difference)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(p.parse_args())
