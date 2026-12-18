"""Order information at Qwen4's first linear patch projection.

Measure exact differences with the stored BF16 weights in float64. The ratios
are insensitive to common brightness offsets, the projection bias, and patch
ordering. No claim here about downstream behavior or latency.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def metric(dw, sw, change):
    """Use one row per 3 x 16 x 16 image patch. All three terms are differences."""
    delta = change @ sw.T  # E(y,y) - E(x,x)
    order = change @ dw.T  # E(x,y) - E(y,x)
    new = 0.5 * (delta + order)  # E(x,y) - E(x,x)
    scale = (delta * delta).sum()
    if scale == 0:
        return None
    along = (new * delta).sum() / scale
    normal = new - along * delta
    ratio = np.sqrt((order * order).sum() / scale)
    off = np.sqrt((normal * normal).sum() / scale)
    assert np.isclose((2 * along - 1) ** 2 + 4 * off**2, ratio**2, atol=1e-10)
    return {
        "swap": float(ratio),
        "fraction_along": float(along),
        "off_line": float(off),
    }


def compute(a):
    import torch
    from PIL import Image
    from safetensors import safe_open

    torch.set_num_threads(1)
    key = "model.visual.patch_embed.proj.weight"
    weights = json.loads((a.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    cfg = json.loads((a.model / "preprocessor_config.json").read_text())
    assert cfg["image_mean"] == cfg["image_std"] == [0.5] * 3
    with safe_open(a.model / weights[key], framework="pt", device="cpu") as f:
        raw = f.get_tensor(key)
    assert raw.shape == (1152, 3, 2, 16, 16) and raw.dtype == torch.bfloat16
    digest = hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()
    w = raw.double().numpy()
    old, new = [w[:, :, t].reshape(1152, -1) for t in range(2)]
    dw, sw = new - old, new + old
    norm = np.linalg.norm
    filtered = {
        "sha256": digest,
        "shape": list(raw.shape),
        "storage_dtype": "bfloat16",
        "old_norm": float(norm(old)),
        "new_norm": float(norm(new)),
        "same_norm": float(norm(sw)),
        "difference_norm": float(norm(dw)),
        "cosine": float((new * old).sum() / norm(new) / norm(old)),
        "ratio": float(norm(dw) / norm(sw)),
        "per_output_ratio_percentiles": np.percentile(
            norm(dw, axis=1) / norm(sw, axis=1), [5, 50, 95, 100]
        ).tolist(),
    }
    table = []
    check = None
    for f in sorted(a.images.glob("???_p2_?.npz")):
        with np.load(f, allow_pickle=False) as z:
            frames = z["rgb"]
            error = float(z["max_state_error"])
        assert frames.shape == (6, 200, 400, 3) and error <= 1e-8
        rgb = np.array(
            [
                np.asarray(
                    Image.fromarray(pic).resize((384, 192), Image.Resampling.BICUBIC)
                )
                for pic in frames
            ],
            dtype=np.float64,
        )
        pixels = rgb / 127.5 - 1
        # Time, height patch, width patch, channel, local row, local col.
        patches = pixels.reshape(6, 12, 16, 24, 16, 3).transpose(0, 1, 3, 5, 2, 4)
        for j in (0, 2, 4):
            change = patches[j + 1] - patches[j]
            if check is None:
                # Independent convolution with actual 3-D patch weights, no bias.
                from torch.nn.functional import conv3d

                def conv(first, second, pixels=pixels):
                    x = torch.from_numpy(
                        pixels[[first, second]].transpose(3, 0, 1, 2).copy()
                    )[None]
                    return (
                        conv3d(x, torch.from_numpy(w), stride=(2, 16, 16))[0, :, 0]
                        .permute(1, 2, 0)
                        .reshape(-1, 1152)
                        .numpy()
                    )

                check = float(
                    max(
                        np.abs(
                            conv(0, 1) - conv(1, 0) - change.reshape(-1, 768) @ dw.T
                        ).max(),
                        np.abs(
                            conv(1, 1) - conv(0, 0) - change.reshape(-1, 768) @ sw.T
                        ).max(),
                    )
                )
                assert check < 1e-10
            row = {
                "index": int(f.name[:3]),
                "branch": int(f.stem[-1]),
                "new_tick": j + 2,
                "max_state_error": error,
            }
            for tag, data in (
                ("both", change),
                ("external", change[:, :12]),
                ("wrist", change[:, 12:]),
            ):
                row[tag] = metric(dw, sw, data.reshape(-1, 768))
            table.append(row)
    return {"weight": filtered, "conv3d_max_abs_diff": check, "rows": table}


def summarize(z):
    items = z["rows"]
    assert [(r["index"], r["branch"], r["new_tick"]) for r in items] == [
        (i, b, t) for i in range(24) for b in (0, 1) for t in (2, 4, 6)
    ]
    assert z["conv3d_max_abs_diff"] < 1e-10
    assert max(r["max_state_error"] for r in items) <= 1e-8
    summary = {}
    for tag in ("both", "external", "wrist"):
        values = [r[tag] for r in items if r[tag] is not None]
        for r in values:
            assert np.isclose(
                (2 * r["fraction_along"] - 1) ** 2 + 4 * r["off_line"] ** 2,
                r["swap"] ** 2,
                atol=1e-10,
            )
        summary[tag] = dict(
            n=len(values),
            degenerate=len(items) - len(values),
            **{
                key: dict(
                    zip(
                        ("p05", "p25", "p50", "p75", "p95"),
                        np.percentile([r[key] for r in values], [5, 25, 50, 75, 95])
                        .round(8)
                        .tolist(),
                        strict=True,
                    )
                )
                for key in ("swap", "fraction_along", "off_line")
            },
        )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--out", type=Path, default=Path("order_signal.json"))
    a = ap.parse_args()
    if a.model:
        assert a.images and not a.out.exists()
        z = compute(a)
        z["summary"] = summarize(z)
        a.out.write_text(json.dumps(z, indent=2, allow_nan=False) + "\n")
    else:
        z = json.loads(a.out.read_text())
        assert summarize(z) == z["summary"]
    print(
        "Order ratio P05/P50/P95",
        *[z["summary"]["both"]["swap"][p] for p in ("p05", "p50", "p95")],
    )


if __name__ == "__main__":
    main()
