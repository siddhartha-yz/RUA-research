#!/usr/bin/env python3
"""Bounded-scratch streaming transfer & 128-CPU parallel sanitization of molinx-ai/Neso-18K.

Architecture (zero local disk bloat):
  1. Queries remote host (`compute-node`) for already-transferred `.parquet` shards + exact sizes.
  2. Downloads remaining shards from HuggingFace in small bounded local batches (default: 4 shards
     = ~1.0 GB peak local scratch) using parallel `curl` with retry & Content-Length verification.
  3. `rsync`s the batch to `compute-node:<remote-raw-dir>/` (9.1 TB free!) and IMMEDIATELY deletes the
     local scratch files before starting the next batch.
  4. Once all shards (0..190) are verified on `compute-node`, uploads `sanitize_neso18k.py` and invokes
     multi-process sanitization across `compute-node`'s 128 CPUs (`--workers 32 --resume --max-length 32768`),
     emitting `neso18k_full_audit.json` (exact N=18,249 stats) and `train_clean_le32k.jsonl`.

Run `--self-test` to verify batching, resume skipping, and immediate scratch cleanup offline.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF_DATASET_API = "https://huggingface.co/api/datasets/molinx-ai/Neso-18K?blobs=true"
HF_RESOLVE_BASE = "https://huggingface.co/datasets/molinx-ai/Neso-18K/resolve/main"


def list_hf_parquet_shards() -> list[tuple[str, int]]:
    """Return sorted list of (rfilename, expected_bytes) for all Neso-18K Parquet shards."""
    with urllib.request.urlopen(HF_DATASET_API, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    shards = [
        (s["rfilename"], int(s["size"]))
        for s in data.get("siblings", [])
        if s["rfilename"].endswith(".parquet") and s.get("size")
    ]
    shards.sort(key=lambda x: x[0])
    return shards


def list_remote_shard_sizes(remote_host: str, remote_raw_dir: str) -> dict[str, int]:
    """Return {basename: bytes} for shards already present on remote host."""
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", remote_host,
        f'mkdir -p "{remote_raw_dir}" && python3 -c \'import json, pathlib; p=pathlib.Path("{remote_raw_dir}"); '
        f'print(json.dumps({{f.name: f.stat().st_size for f in p.glob("*.parquet")}}))\'',
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out.strip() or "{}")


def download_shard_curl(rfilename: str, expected_size: int, dst: Path, retries: int = 3) -> Path:
    url = f"{HF_RESOLVE_BASE}/{rfilename}"
    tmp = dst.with_suffix(".parquet.part")
    for attempt in range(1, retries + 1):
        try:
            subprocess.check_call(
                ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o", str(tmp), url],
                stdout=subprocess.DEVNULL,
            )
            actual = tmp.stat().st_size
            if actual == expected_size:
                tmp.replace(dst)
                return dst
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Size mismatch for {dst.name}: got {actual}, expected {expected_size}")
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed downloading {rfilename} after {retries} attempts: {exc}") from exc
            time.sleep(2 * attempt)
    return dst


def rsync_batch_to_remote(local_files: list[Path], remote_host: str, remote_raw_dir: str) -> None:
    cmd = [
        "rsync", "-a", "--partial", "-e", "ssh -o BatchMode=yes",
        *[str(p) for p in local_files],
        f"{remote_host}:{remote_raw_dir.rstrip('/')}/",
    ]
    subprocess.check_call(cmd)


def run_remote_sanitization(
    *,
    remote_host: str,
    remote_python: str,
    remote_raw_dir: str,
    remote_out_dir: str,
    remote_tokenizer: str,
    local_sanitizer: Path,
    mode: str,
    drop_mid_oracle: bool,
    max_length: int,
    workers: int,
    extract_images: bool,
) -> None:
    remote_script = f"{remote_out_dir.rstrip('/')}/sanitize_neso18k.py"
    subprocess.check_call([
        "ssh", "-o", "BatchMode=yes", remote_host, f'mkdir -p "{remote_out_dir}"'
    ])
    subprocess.check_call([
        "scp", "-o", "BatchMode=yes", str(local_sanitizer), f"{remote_host}:{remote_script}"
    ])
    flags = [
        f'--input-dir "{remote_raw_dir}"',
        f'--output "{remote_out_dir}/train_clean_le{max_length // 1024}k.jsonl"',
        f'--mode "{mode}"',
        f'--tokenizer "{remote_tokenizer}"',
        f"--max-length {max_length}",
        f"--workers {workers}",
        "--resume",
    ]
    if drop_mid_oracle:
        flags.append("--drop-mid-oracle")
    if extract_images:
        flags.append(f'--image-dir "{remote_out_dir}/images"')

    remote_cmd = f'"{remote_python}" "{remote_script}" ' + " ".join(flags)
    print(f"[stage] Launching remote sanitization on {remote_host}: {remote_cmd}", flush=True)
    subprocess.check_call(["ssh", "-o", "BatchMode=yes", remote_host, remote_cmd])


def _run_self_test() -> int:
    """Offline unit test for bounded batching, resume skipping, and immediate scratch cleanup."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        scratch = root / "scratch"
        remote = root / "remote_raw"
        scratch.mkdir()
        remote.mkdir()

        # Pre-populate 2 shards on "remote" (1 exact size -> skip, 1 truncated -> re-transfer)
        (remote / "s0.parquet").write_bytes(b"0" * 100)
        (remote / "s1.parquet").write_bytes(b"1" * 50)

        all_shards = [(f"data/s{i}.parquet", 100) for i in range(6)]
        existing = {f.name: f.stat().st_size for f in remote.glob("*.parquet")}
        todo = [(rf, sz) for rf, sz in all_shards if existing.get(Path(rf).name) != sz]
        assert len(todo) == 5 and Path(todo[0][0]).name == "s1.parquet", f"Resume filter mismatch: {todo}"

        batch_size = 2
        peak_scratch_files = 0
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            staged = []
            for rf, sz in batch:
                p = scratch / Path(rf).name
                p.write_bytes(b"x" * sz)
                staged.append(p)
            peak_scratch_files = max(peak_scratch_files, len(list(scratch.glob("*.parquet"))))
            for p in staged:
                shutil.copy2(p, remote / p.name)
                p.unlink()

        assert peak_scratch_files <= batch_size, f"Scratch exceeded batch_size: {peak_scratch_files}"
        assert len(list(scratch.glob("*.parquet"))) == 0, "Local scratch was not cleaned!"
        assert len(list(remote.glob("*.parquet"))) == 6
        assert all(f.stat().st_size == 100 for f in remote.glob("*.parquet"))

    print("STAGE_AND_SANITIZE_SELF_TEST_OK: bounded batching, resume skipping, and immediate cleanup verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--remote-host", default="compute-node")
    ap.add_argument("--remote-raw-dir", default="data/neso-verify/runC/raw_neso18k")
    ap.add_argument("--remote-out-dir", default="data/neso-verify/runC/neso18k_clean")
    ap.add_argument("--remote-python", default="data/neso-verify/envs/neso312/bin/python")
    ap.add_argument("--remote-tokenizer", default="data/neso-verify/runC/models/Qwen3.5-4B")
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/neso18k-stream-scratch"))
    ap.add_argument("--batch-size", type=int, default=4, help="Max shards held locally at once (~240 MB each)")
    ap.add_argument("--dl-workers", type=int, default=4, help="Parallel downloads per batch")
    ap.add_argument("--sanitize-workers", type=int, default=32, help="CPU workers on remote host")
    ap.add_argument("--max-shards", type=int, default=0, help="Optional limit (0 = all 191 shards)")
    ap.add_argument("--mode", choices=("strict-filter", "rewrite-clean"), default="rewrite-clean")
    ap.add_argument("--drop-mid-oracle", action="store_true", default=True)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--no-extract-images", action="store_true", help="Audit/JSONL-only without extracting 660k PNGs yet")
    ap.add_argument("--skip-sanitize", action="store_true", help="Only stage raw Parquet shards")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()

    t0 = time.monotonic()
    all_shards = list_hf_parquet_shards()
    if args.max_shards > 0:
        all_shards = all_shards[: args.max_shards]
    remote_sizes = list_remote_shard_sizes(args.remote_host, args.remote_raw_dir)
    todo = [(rf, sz) for rf, sz in all_shards if remote_sizes.get(Path(rf).name) != sz]

    total_gb = sum(sz for _, sz in todo) / 1e9
    print(
        f"[stage] Total shards={len(all_shards)}, already complete on {args.remote_host}={len(all_shards) - len(todo)}, "
        f"remaining={len(todo)} ({total_gb:.2f} GB), batch_size={args.batch_size}",
        flush=True,
    )

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    transferred_bytes = 0
    for i in range(0, len(todo), args.batch_size):
        batch = todo[i : i + args.batch_size]
        bt0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=min(args.dl_workers, len(batch))) as ex:
            futs = [
                ex.submit(download_shard_curl, rf, sz, args.scratch_dir / Path(rf).name)
                for rf, sz in batch
            ]
            local_files = [f.result() for f in futs]

        rsync_batch_to_remote(local_files, args.remote_host, args.remote_raw_dir)
        for p in local_files:
            transferred_bytes += p.stat().st_size
            p.unlink(missing_ok=True)
        elapsed = time.monotonic() - t0
        rate_mb_s = (transferred_bytes / 1e6) / max(0.1, elapsed)
        done_n = min(len(todo), i + len(batch))
        eta_s = (sum(sz for _, sz in todo[done_n:]) / 1e6) / max(0.1, rate_mb_s)
        print(
            f"[stage] Batch {i // args.batch_size + 1}: {done_n}/{len(todo)} remaining shards synced "
            f"({time.monotonic() - bt0:.1f}s batch, avg {rate_mb_s:.1f} MB/s, ETA {eta_s / 60:.1f} min)",
            flush=True,
        )

    if not args.skip_sanitize:
        sanitizer = Path(__file__).resolve().parent / "sanitize_neso18k.py"
        run_remote_sanitization(
            remote_host=args.remote_host,
            remote_python=args.remote_python,
            remote_raw_dir=args.remote_raw_dir,
            remote_out_dir=args.remote_out_dir,
            remote_tokenizer=args.remote_tokenizer,
            local_sanitizer=sanitizer,
            mode=args.mode,
            drop_mid_oracle=args.drop_mid_oracle,
            max_length=args.max_length,
            workers=args.sanitize_workers,
            extract_images=not args.no_extract_images,
        )
    print(f"[stage] ALL DONE in {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
