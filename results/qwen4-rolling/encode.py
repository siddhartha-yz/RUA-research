"""Frozen, headless Qwen4 prefill. The only inputs are completed words and RGB."""

import argparse
import base64
import io
import json
import os
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests
from PIL import Image

TLS = threading.local()


def now():
    return time.perf_counter_ns() * 1e-6


def resized(image):
    return image.convert("RGB").resize((384, 192), Image.Resampling.BICUBIC)


def pack_rgb(image, compression=1):
    output = io.BytesIO()
    resized(image).save(output, format="PNG", compress_level=compression)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode(
        "ascii"
    )


def pack_unfiltered(image, previous=None):
    """Same RGB pixels, PNG filter 0 per row. Avoid searching filters at level zero."""
    image = resized(image)
    assert image.size == (384, 192)
    pixels = np.asarray(image)
    if previous is not None:
        pixels = np.concatenate((np.asarray(resized(previous)), pixels), axis=0)
    height = pixels.shape[0]

    def chunk(tag, b):
        return (
            struct.pack(">I", len(b)) + tag + b + struct.pack(">I", zlib.crc32(tag + b))
        )

    scan = np.empty((height, 1 + 384 * 3), dtype=np.uint8)
    scan[:, 0] = 0
    scan[:, 1:] = pixels.reshape(height, -1)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 384, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scan.tobytes(), level=0))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def load_image(path):
    with Image.open(path) as img:
        a = np.array(img.convert("RGB"))
    assert a.shape == (200, 400, 3)
    return a


class Encoder:
    def __init__(self, model, url="http://127.0.0.1:19384/encode"):
        from transformers import AutoTokenizer

        self.compact = os.getenv("Q4_COMPACT_TRANSPORT") == "1"
        self.unfiltered = os.getenv("Q4_PNG_FILTER_ZERO") == "1"
        if self.compact:
            if not url.endswith("/encode"):
                raise ValueError("Expected original /encode path")
            url = url[:-7] + "/compact-encode"
        self.url = url
        if urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Use a local endpoint or local tunnel")
        self.tok = AutoTokenizer.from_pretrained(
            model, trust_remote_code=True, local_files_only=True
        )
        self.key = os.environ.get("SGLANG_API_KEY", "")
        self.chars = self.tok.tokenize_segment
        self.start = self.chars("<|im_start|>user\n", allow_special=True)
        self.end = self.chars(
            "<|vision_start|><|image_pad|><|vision_end|><|im_end|>", allow_special=True
        )
        assert self.end == [248053, 248056, 248054, 248046]

    def ids(self, initial, new):
        text = (
            "Robot manipulation. Follow the latest user instruction.\nUser: " + initial
        )
        if new:
            text += "\nUser: " + new
        text += "\nCurrent views: left external, right wrist.\n"
        return self.start + self.chars(text, allow_special=False) + self.end

    def get(self, rgb, initial, new):
        t0 = now()
        if not hasattr(TLS, "session"):
            s = requests.Session()
            s.trust_env = False
            if self.key:
                s.headers["Authorization"] = "Bearer " + self.key
            TLS.session = s
        ids = self.ids(initial, new)
        if isinstance(rgb, tuple):
            assert self.unfiltered and len(rgb) == 2
            previous, current = rgb
            image = pack_unfiltered(
                Image.fromarray(current), previous=Image.fromarray(previous)
            )
        else:
            image = (
                pack_unfiltered(Image.fromarray(rgb))
                if self.unfiltered
                else pack_rgb(Image.fromarray(rgb), 0 if self.compact else 1)
            )
        t1 = now()
        r = TLS.session.post(
            self.url, json={"input_ids": ids, "image_data": [image]}, timeout=(5, 120)
        )
        t2 = now()
        if not r.ok:
            raise RuntimeError(f"encoder HTTP {r.status_code}")
        if self.compact:
            if r.headers.get("Content-Type") != "application/octet-stream":
                raise ValueError("Wrong format")
            v = np.frombuffer(r.content, dtype="<f4").copy()
            m = {
                "prompt_tokens": int(r.headers["X-Feature-Positions"]),
                "e2e_latency": float(r.headers["X-Feature-Time"]),
            }
        else:
            d = r.json()
            v = np.asarray(d["embedding"], dtype=np.float32)
            m = d["meta_info"]
        if (
            v.shape != (18434,)
            or v[0] != 1
            or v[1] != len(ids) + 71
            or m["prompt_tokens"] != v[1]
            or not np.isfinite(v).all()
        ):
            raise ValueError(
                f"Unexpected token layout: {v.shape}, {v[:2]}, expected {len(ids) + 71} positions"
            )
        h = v[2:].reshape(9, 2048)
        t3 = now()
        return h, {
            "n": int(v[1]),
            "pre": t1 - t0,
            "http": t2 - t1,
            "reported": 1000 * m.get("e2e_latency", 0),
            "unpack": t3 - t2,
            "total": t3 - t0,
            "bytes": len(r.content),
        }


def records(root, start=0, end=24):
    for i in range(start, end):
        obs = root / f"train-{i:05d}" / "observations"
        for row in json.loads((obs / "inputs.json").read_text()):
            yield row, obs


def sample(row, obs, mode):
    tag = "prior" if mode == "prior" else "current"
    arr = load_image(obs / (row["id"] + "_" + tag + ".png"))
    new = row["new"] if mode == "switch" else ""
    return arr, row["initial"], new


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("prepared"))
    ap.add_argument("--dest", type=Path, default=Path("embeddings"))
    ap.add_argument("--url", default="http://127.0.0.1:19384/encode")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=24)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit("Use assertions")
    client = Encoder(args.model, args.url)
    args.dest.mkdir(exist_ok=True, parents=True)
    todo = [
        (r, o)
        for r, o in records(args.data, args.start, args.end)
        if not (args.dest / (r["id"] + ".npz")).exists()
    ]
    if args.limit is not None:
        todo = todo[: args.limit]
    print("families", len(todo), "jobs", args.jobs, flush=True)

    def encode_one(pair):
        row, obs = pair
        features = []
        times = []
        for mode in ("prior", "keep", "switch"):
            h, m = client.get(*sample(row, obs, mode))
            features.append(h)
            times.append(m["total"])
        x = np.stack(features)
        if np.array_equal(x[1], x[2]) or np.array_equal(x[0], x[1]):
            raise ValueError("Identical representations across interventions")
        path = args.dest / (row["id"] + ".npz")
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, features=x.astype(np.float16))
        path.with_suffix(".tmp").replace(path)
        return times

    start = now()
    durations = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, times in enumerate(pool.map(encode_one, todo), 1):
            durations.extend(times)
            if i == 1 or i % 25 == 0 or i == len(todo):
                print(
                    i,
                    "elapsed_s",
                    round((now() - start) / 1000, 1),
                    "request_p50_ms",
                    round(float(np.median(durations)), 1),
                    flush=True,
                )


if __name__ == "__main__":
    main()
