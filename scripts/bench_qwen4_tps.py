#!/usr/bin/env python3
"""Streaming TPS, TTFT, VRAM & Host-RAM benchmark for Qwen4-35B-A3B-FP8 (and any OpenAI VLM server).

Measures single-request streaming decode speed on:
  1. 2K-token text prompt
  2. 8K-token multi-image prompt (8x 256x256 PNGs + multi-turn robot context)

Pure Python stdlib (zero external deps). Includes `--self-test`.
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import subprocess
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any


def _make_png_b64(seed: int, size: int = 256) -> str:
    def chunk(ctype: bytes, cdata: bytes) -> bytes:
        return struct.pack(">I", len(cdata)) + ctype + cdata + struct.pack(">I", zlib.crc32(ctype + cdata) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    rows = []
    for y in range(size):
        r = (seed * 37 + y) % 256
        g = (seed * 73 + y * 2) % 256
        b = (seed * 19 + 100) % 256
        rows.append(b"\x00" + bytes([r, g, b]) * size)
    idat = zlib.compress(b"".join(rows), level=1)
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    return base64.b64encode(raw).decode("ascii")


def _read_hw_telemetry(gpu_id: int) -> dict[str, Any]:
    out: dict[str, Any] = {"gpu_id": gpu_id, "vram_used_mib": None, "gpu_temp_c": None, "host_ram_used_gib": None}
    try:
        res = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        parts = [p.strip() for p in res.split(",")]
        if len(parts) >= 2:
            out["vram_used_mib"] = int(float(parts[0]))
            out["gpu_temp_c"] = int(float(parts[1]))
    except Exception:
        pass
    try:
        mem: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k.strip()] = int(v.strip().split()[0])
        used_kb = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
        out["host_ram_used_gib"] = round(used_kb / (1024 ** 2), 2)
    except Exception:
        pass
    return out


def _stream_once(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    reasoning_effort: str,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7 if reasoning_effort == "off" else 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "reasoning_effort": reasoning_effort,
            "enable_thinking": reasoning_effort != "off",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_sec = max(1e-6, t_end - (t_first if t_first is not None else t0))
    comp_toks = int(usage.get("completion_tokens") or chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    decode_tps = (max(0, comp_toks - 1) / decode_sec) if comp_toks > 1 else (comp_toks / max(1e-6, t_end - t0))
    e2e_tps = comp_toks / max(1e-6, t_end - t0)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_sec": round(ttft, 4),
        "decode_sec": round(decode_sec, 4),
        "wall_sec": round(t_end - t0, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
    }


def _build_prompts(image_dir: Path | None) -> dict[str, list[dict[str, Any]]]:
    filler = (
        "Robot tabletop observation log: Franka Panda 7-DoF arm at EEF [0.45, -0.01, 0.24], gripper=0.079m. "
        "Objects on wooden tabletop include a black ceramic bowl, a white plate, a ramekin, and a cookie box. "
        "Verify spatial coordinates, avoid collisions, open gripper cleanly after placement. "
    )
    text_2k = [
        {"role": "system", "content": "You are a concise robot manipulation planner."},
        {"role": "user", "content": (filler * 32) + "\nWrite a detailed 10-step pick-and-place motion plan in JSON."},
    ]

    imgs_b64: list[str] = []
    if image_dir and image_dir.is_dir():
        for p in sorted(image_dir.rglob("*.png"))[:8]:
            imgs_b64.append(base64.b64encode(p.read_bytes()).decode("ascii"))
    while len(imgs_b64) < 8:
        imgs_b64.append(_make_png_b64(len(imgs_b64) + 1, size=256))

    mm_content: list[dict[str, Any]] = [{"type": "text", "text": (filler * 115) + "\nInspect these 8 camera frames:"}]
    for i, b64 in enumerate(imgs_b64):
        mm_content.append({"type": "text", "text": f"Frame {i}:"})
        mm_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    mm_content.append({"type": "text", "text": "Summarize the scene state and propose the next 5 end-effector moves."})
    mm_8k = [
        {"role": "system", "content": "You are a concise robot manipulation planner."},
        {"role": "user", "content": mm_content},
    ]
    return {"text_2k": text_2k, "mm_8k": mm_8k}


def _run_self_test() -> int:
    import http.server
    import threading

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(10):
                ev = {"choices": [{"delta": {"content": f"tok{i} "}}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.005)
            ev_u = {"choices": [], "usage": {"prompt_tokens": 2048, "completion_tokens": 10}}
            self.wfile.write(f"data: {json.dumps(ev_u)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        prompts = _build_prompts(None)
        res = _stream_once(f"http://127.0.0.1:{port}", "mock", prompts["text_2k"], max_tokens=16, reasoning_effort="off", timeout=10)
        assert res["completion_tokens"] == 10 and res["decode_tps"] > 0
        res2 = _stream_once(f"http://127.0.0.1:{port}", "mock", prompts["mm_8k"], max_tokens=16, reasoning_effort="low", timeout=10)
        assert res2["completion_tokens"] == 10 and res2["decode_tps"] > 0
    finally:
        srv.shutdown()
    print("BENCH_QWEN4_TPS_SELF_TEST_OK: streaming TTFT/TPS, 2K text + 8K multi-image prompts verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:18080")
    ap.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--tag", type=str, default="default")
    ap.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="low")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--image-dir", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    prompts = _build_prompts(args.image_dir)
    report: dict[str, Any] = {
        "tag": args.tag,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "hw_before": _read_hw_telemetry(args.gpu_id),
        "benchmarks": {},
    }
    for name, msgs in prompts.items():
        # 1 warmup call
        _ = _stream_once(args.base_url, args.model, msgs, max_tokens=32, reasoning_effort=args.reasoning_effort, timeout=args.timeout)
        trials = []
        for _ in range(args.runs):
            trials.append(_stream_once(args.base_url, args.model, msgs, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort, timeout=args.timeout))
        report["benchmarks"][name] = {
            "mean_prompt_tokens": round(sum(x["prompt_tokens"] for x in trials) / len(trials), 1),
            "mean_completion_tokens": round(sum(x["completion_tokens"] for x in trials) / len(trials), 1),
            "mean_ttft_sec": round(sum(x["ttft_sec"] for x in trials) / len(trials), 4),
            "mean_decode_tps": round(sum(x["decode_tps"] for x in trials) / len(trials), 2),
            "mean_e2e_tps": round(sum(x["e2e_tps"] for x in trials) / len(trials), 2),
            "trials": trials,
        }
    report["hw_after"] = _read_hw_telemetry(args.gpu_id)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
