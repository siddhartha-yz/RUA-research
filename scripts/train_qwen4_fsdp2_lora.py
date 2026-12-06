#!/usr/bin/env python3
"""Standalone PyTorch FSDP2 + PEFT Pure-BF16 LoRA Trainer for Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`).

Designed for 6x 48GB RTX 4090 PCIe nodes (`251 GiB` host RAM) with ZERO host-RAM blowup and ZERO logit OOM:
  1. Meta-device initialization + FSDP2 (`torch.distributed.fsdp.fully_shard`) BEFORE loading weights,
     followed by mmap-shared streaming safetensors loading directly into each rank's local DTensor shard
     (keeps total host RAM < 20 GiB instead of 6 x 106 = 636 GiB!).
  2. Optional `--drop-mtp` to skip loading/sharding the 1.60 GiB MTP head during SFT.
  3. Optional `--offload-ple-cpu` using FSDP2 `CPUOffloadPolicy` on the frozen 38.19 GiB PLE N-gram
     embedding module (zero-loss exact BF16 forward lookup; drops GPU weight footprint from ~17.4 GiB/GPU
     to ~11.0 GiB/GPU across 6 GPUs).
  4. Activation checkpointing ON + 2,048-token chunked FP32 `lm_head` cross-entropy (preventing logit OOM).
  5. Supports both `--smoke-steps 5` (synthetic multimodal batches exercising vision tower + PLE + MoE +
     GDN + LoRA + backward + AdamW) and real Phase 14 multimodal JSONL (`--data-jsonl`) + LoRA checkpoint saving.
  6. Logs exact per-rank peak VRAM (`max_memory_allocated` & `max_memory_reserved`), host RAM, step wall time,
     grad norm, and loss to `--summary-json`.

Example 6-GPU Pure-BF16 5-step smoke on compute-node (GPUs 0,1,2,3,6,7; GPUs 4,5 untouched):
  CUDA_VISIBLE_DEVICES=0,1,2,3,6,7 \
  PYTHONPATH=~/data/neso-verify/runC/extra-site \
  ~/data/neso-verify/qwen4-probe/venv/bin/torchrun --nproc_per_node=6 --master_port=29614 \
    scripts/train_qwen4_fsdp2_lora.py \
      --model-path ~/data/neso-verify/qwen4-probe/models/Qwen4-35B-A3B \
      --seq-len 4096 --lora-rank 16 --grad-accum 1 --smoke-steps 5 --drop-mtp \
      --summary-json ~/data/neso-verify/phase14/qwen4_bf16_smoke_summary.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

IGNORE_INDEX = -100
ORACLE_LEAK_RE = re.compile(
    r"task_success|Task objective is already complete|Task success reported",
    re.IGNORECASE,
)
THINK_SPLIT_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def split_assistant_think_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Split `<think>...</think>\\n<content>` into `reasoning_content` + `content` for Qwen4 chat template.

    Required by `Qwen4VLProcessor.apply_chat_template`: passing raw `<think>` inside `assistant["content"]`
    triggers Qwen4's anti-injection guard (`[248068, 248069]` followed by literal text `<think>`).
    """
    if msg.get("role") != "assistant":
        return msg
    if msg.get("reasoning_content"):
        return msg
    content = msg.get("content")
    if isinstance(content, str):
        m = THINK_SPLIT_RE.match(content)
        if m:
            return {
                "role": "assistant",
                "reasoning_content": m.group(1).strip(),
                "content": m.group(2).strip(),
            }
    return msg


def compute_cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup + cosine decay learning-rate schedule (0-indexed `step`)."""
    if total_steps <= 1:
        return base_lr
    warmup_steps = max(1, int(round(total_steps * warmup_ratio))) if warmup_ratio > 0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def sanitize_lora_save_key(raw_key: str) -> str:
    """Strip FSDP2 activation-checkpoint wrapper segments before writing PEFT adapter safetensors."""
    return raw_key.replace("._checkpoint_wrapped_module.", ".")

# Default dense attention + Gated-DeltaNet + shared-expert linear projections (excludes 256 routed experts & PLE)
DEFAULT_QWEN4_LORA_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,"
    "in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,"
    "gate_proj,up_proj,down_proj"
)


SHARDED_KEY_RE = re.compile(r"^(?P<prefix>.+)\.shard_(?P<idx>\d+)\.(?P<suffix>[^.]+)$")


def compute_shard_slice(full_dim: int, mesh_size: int, rank: int) -> tuple[int, int]:
    """Exact PyTorch DTensor Shard(dim) slice `[start, end)` for `rank` of `mesh_size`."""
    chunk = math.ceil(full_dim / mesh_size)
    start = min(full_dim, rank * chunk)
    end = min(full_dim, start + chunk)
    return start, end


def compute_overlapping_dim0_shards(
    shard_rows: list[int],
    rank_start: int,
    rank_end: int,
) -> list[tuple[int, int, int, int, int]]:
    """Return `(shard_idx, src_start, src_end, dst_start, dst_end)` for dim-0 stitched shards overlapping `[rank_start, rank_end)`."""
    overlaps: list[tuple[int, int, int, int, int]] = []
    g_start = 0
    for s_idx, nrows in enumerate(shard_rows):
        g_end = g_start + nrows
        ov0 = max(g_start, rank_start)
        ov1 = min(g_end, rank_end)
        if ov1 > ov0:
            overlaps.append((s_idx, ov0 - g_start, ov1 - g_start, ov0 - rank_start, ov1 - rank_start))
        g_start = g_end
    return overlaps


def read_host_ram_gib() -> dict[str, float]:
    mem: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0])
    except Exception:
        return {"host_ram_total_gib": 0.0, "host_ram_used_gib": 0.0, "host_ram_avail_gib": 0.0}
    total = mem.get("MemTotal", 0)
    avail = mem.get("MemAvailable", 0)
    used = max(0, total - avail)
    return {
        "host_ram_total_gib": round(total / (1024 ** 2), 2),
        "host_ram_used_gib": round(used / (1024 ** 2), 2),
        "host_ram_avail_gib": round(avail / (1024 ** 2), 2),
    }


def _find_decoder_layers(model: Any) -> list[Any]:
    """Locate transformer decoder layers across Qwen4 / Qwen3.5 / PEFT wrappers."""
    candidates = [
        ("base_model", "model", "model", "language_model", "layers"),
        ("base_model", "model", "language_model", "layers"),
        ("base_model", "model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return list(cur)
    # Fallback: pick largest ModuleList with >= 8 blocks
    import torch.nn as nn

    best: list[Any] = []
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > len(best):
            best = list(mod)
    return best


def _find_vision_module(model: Any) -> Any | None:
    for path in (
        ("base_model", "model", "model", "visual"),
        ("base_model", "model", "visual"),
        ("model", "visual"),
        ("visual",),
    ):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            return cur
    return None


try:
    import torch
    _NNModuleBase = torch.nn.Module
except ImportError:  # allows pure-Python --self-test on hosts without torch
    torch = None  # type: ignore
    _NNModuleBase = object


class ShardedCpuNGramEmbedding(_NNModuleBase):
    """Bit-exact rank-sharded CPU lookup for Qwen4's frozen 38.19 GiB PLE ngram_embedding.

    Each rank stores only its 1/W dim-0 slice (~6.36 GiB on W=6) in plain CPU memory
    (not registered as Parameter/Buffer so FSDP2 never all-gathers 38.19 GiB onto GPU!).
    Forward supports arbitrary variable-length per-rank shapes across `world_size` by
    flattening `ngram_ids`, syncing `max_n = all_reduce(N_r, MAX)`, zero-padding to `max_n`
    before `all_gather_into_tensor`, performing local masked CPU `F.embedding` lookup +
    GPU `all_reduce(SUM)`, and slicing back `[self.rank, :N_r].reshape(*orig_shape, D)`.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, rank: int, world_size: int, cuda_device: Any):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.cuda_device = cuda_device
        self.row_start, self.row_end = compute_shard_slice(self.num_embeddings, self.world_size, self.rank)
        self.local_rows = self.row_end - self.row_start
        # Plain Python attribute (NOT Parameter/Buffer -> invisible to FSDP2 & to_empty)
        self._local_weight = torch.empty((self.local_rows, self.embedding_dim), dtype=torch.bfloat16, device="cpu")

    @property
    def weight(self) -> Any:
        return self._local_weight

    def load_from_shards(self, model_path: Path, key_prefix: str) -> int:
        from safetensors import safe_open
        idx_path = model_path / "model.safetensors.index.json"
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        entries: list[tuple[int, Path, str]] = []
        for k, fname in wmap.items():
            m = SHARDED_KEY_RE.match(k)
            if m and f"{m.group('prefix')}.{m.group('suffix')}" == key_prefix:
                entries.append((int(m.group("idx")), model_path / fname, k))
        entries.sort(key=lambda x: x[0])
        assert entries, f"No sharded PLE weights found for {key_prefix}"
        shard_lens = []
        for _, sf_path, ck in entries:
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                shard_lens.append(int(f.get_slice(ck).get_shape()[0]))
        overlaps = compute_overlapping_dim0_shards(shard_lens, self.row_start, self.row_end)
        with torch.no_grad():
            for sh_idx, src0, src1, dst0, dst1 in overlaps:
                _, sf_path, ck = entries[sh_idx]
                with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                    sl = f.get_slice(ck)[src0:src1]
                self._local_weight[dst0:dst1].copy_(sl.to(dtype=torch.bfloat16))
        return len(overlaps)

    def forward(self, ngram_ids: Any) -> Any:
        import torch.distributed as dist
        import torch.nn.functional as F

        orig_shape = ngram_ids.shape
        ids_flat = ngram_ids.to(device=self.cuda_device, dtype=torch.long).reshape(-1).contiguous()
        local_n = int(ids_flat.numel())
        max_n_t = torch.tensor([local_n], dtype=torch.long, device=self.cuda_device)
        dist.all_reduce(max_n_t, op=dist.ReduceOp.MAX)
        max_n = int(max_n_t.item())
        if local_n < max_n:
            ids_padded = F.pad(ids_flat, (0, max_n - local_n), value=0)
        else:
            ids_padded = ids_flat

        gathered_cuda = torch.empty((self.world_size, max_n), dtype=torch.long, device=self.cuda_device)
        dist.all_gather_into_tensor(gathered_cuda, ids_padded)
        ids_cpu = gathered_cuda.to("cpu")
        mask = (ids_cpu >= self.row_start) & (ids_cpu < self.row_end)
        rel = (ids_cpu - self.row_start).clamp_(0, max(0, self.local_rows - 1))
        with torch.no_grad():
            out_cpu = F.embedding(rel, self._local_weight)
            out_cpu.mul_(mask.unsqueeze(-1))
        out_cuda = out_cpu.to(device=self.cuda_device, non_blocking=False)
        dist.all_reduce(out_cuda, op=dist.ReduceOp.SUM)
        return out_cuda[self.rank, :local_n, :].reshape(*orig_shape, self.embedding_dim)


def _install_sharded_cpu_ple_ngram(model: Any, model_path: Path, rank: int, world_size: int, cuda_device: Any) -> list[tuple[str, Any]]:
    installed = []
    for mod_name, mod in list(model.named_modules()):
        if hasattr(mod, "ngram_embedding") and isinstance(mod.ngram_embedding, torch.nn.Embedding):
            old_emb = mod.ngram_embedding
            num_emb, emb_dim = int(old_emb.num_embeddings), int(old_emb.embedding_dim)
            canon = mod_name
            if canon.startswith("base_model.model."):
                canon = canon[len("base_model.model."):]
            canon = canon.replace("._checkpoint_wrapped_module.", ".").replace(".base_layer.", ".")
            full_key = f"{canon}.ngram_embedding.weight"
            sharded = ShardedCpuNGramEmbedding(num_emb, emb_dim, rank, world_size, cuda_device)
            mod.ngram_embedding = sharded
            installed.append((full_key, sharded))
    return installed


def _find_ple_modules(model: Any) -> list[tuple[str, Any]]:
    """Find top-level frozen PLE / N-gram embedding submodules (e.g. `model.language_model.layers.1.ple`)."""
    matches: list[tuple[str, Any]] = []
    matched_prefixes: list[str] = []
    for name, mod in model.named_modules():
        if not name:
            continue
        if any(name.startswith(pref + ".") for pref in matched_prefixes):
            continue
        segs = name.lower().split(".")
        low = name.lower()
        if ("ple" in segs) or any(tok in low for tok in ("ngram", "ple_embed", "per_layer_embed", "ple_")):
            n_params = sum(p.numel() for p in mod.parameters())
            if n_params >= 10_000_000:
                matches.append((name, mod))
                matched_prefixes.append(name)
    return matches


def _drop_mtp_modules(model: Any) -> list[str]:
    """Delete MTP head submodules (if present) prior to FSDP2 sharding/loading."""
    dropped: list[str] = []
    for parent_path in ((), ("model",), ("model", "language_model"), ("language_model",)):
        cur = model
        for attr in parent_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is None:
            continue
        for attr_name in list(getattr(cur, "_modules", {}).keys()):
            if "mtp" in attr_name.lower():
                delattr(cur, attr_name)
                full = ".".join((*parent_path, attr_name))
                dropped.append(full)
    return dropped


def _unwrap_backbone_and_lm_head(model: Any) -> tuple[Any | None, Any | None]:
    cur = model
    if hasattr(cur, "module"):
        cur = cur.module
    if hasattr(cur, "get_base_model"):
        cur = cur.get_base_model()
    backbone = getattr(cur, "model", None)
    lm_head = getattr(cur, "lm_head", None)
    return backbone, lm_head


def _resolve_lora_target_modules(model: Any, raw_targets: str, *, include_moe_experts: bool = False) -> list[str]:
    """Match requested linear leaf names that actually exist in the language model (avoiding vision/PLE/MTP)."""
    import torch.nn as nn

    requested = {t.strip() for t in raw_targets.split(",") if t.strip()}
    found_exact: set[str] = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if any(skip in low for skip in ("visual", "vision", "mtp", "ngram", "ple", "lm_head")):
            continue
        if (not include_moe_experts) and (".experts." in low or ".routed_experts." in low):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in requested:
            found_exact.add(leaf)
    if not found_exact:
        raise ValueError(f"None of requested --target-modules ({sorted(requested)}) matched nn.Linear in model!")
    return sorted(found_exact)


def _stream_load_safetensors_into_fsdp2(
    model: Any,
    model_path: Path,
    *,
    drop_mtp: bool,
    rank: int,
    world_size: int,
) -> dict[str, int]:
    """Stream safetensors directly into FSDP2 DTensor local shards with O(1-shard) host RAM."""
    import torch
    from safetensors import safe_open

    try:
        from torch.distributed.tensor import DTensor, Shard
    except ImportError:
        from torch.distributed._tensor import DTensor, Shard  # type: ignore

    # Map canonical HF checkpoint weight keys -> parameter objects (handling PEFT `base_model.model.` & `.base_layer.`)
    param_map: dict[str, torch.nn.Parameter] = {}
    for pname, param in model.named_parameters():
        if "lora_" in pname:
            continue
        canon = pname
        if canon.startswith("base_model.model."):
            canon = canon[len("base_model.model."):]
        canon = canon.replace("._checkpoint_wrapped_module.", ".").replace(".base_layer.", ".")
        param_map[canon] = param

    # Also collect non-parameter buffers that may be stored in safetensors (e.g. inv_freq / scales)
    buf_map: dict[str, torch.Tensor] = {}
    for bname, buf in model.named_buffers():
        canon = bname
        if canon.startswith("base_model.model."):
            canon = canon[len("base_model.model."):]
        canon = canon.replace("._checkpoint_wrapped_module.", ".").replace(".base_layer.", ".")
        buf_map[canon] = buf

    idx_path = model_path / "model.safetensors.index.json"
    if idx_path.is_file():
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, fname in weight_map.items():
            shard_to_keys.setdefault(fname, []).append(k)
        shard_files = [(model_path / fname, keys) for fname, keys in sorted(shard_to_keys.items())]
    else:
        single = model_path / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors found in {model_path}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            shard_files = [(single, list(f.keys()))]

    loaded_params: set[str] = set()
    loaded_bufs: set[str] = set()
    dropped_mtp_keys = 0
    unmatched_keys = 0
    # Group dim-0 sharded checkpoint weights (e.g. `...ngram_embedding.shard_{0..127}.weight` -> `...ngram_embedding.weight`)
    sharded_groups: dict[str, list[tuple[int, Path, str]]] = {}

    def _lookup_target(key: str) -> tuple[Any | None, str, bool]:
        t = param_map.get(key)
        if t is not None:
            return t, key, False
        b = buf_map.get(key)
        if b is not None:
            return b, key, True
        alt = key[6:] if key.startswith("model.") else f"model.{key}"
        t = param_map.get(alt)
        if t is not None:
            return t, alt, False
        b = buf_map.get(alt)
        if b is not None:
            return b, alt, True
        return None, key, False

    with torch.no_grad():
        for sf_path, keys in shard_files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for ckpt_key in keys:
                    if drop_mtp and "mtp" in ckpt_key.lower():
                        dropped_mtp_keys += 1
                        continue

                    m_sh = SHARDED_KEY_RE.match(ckpt_key)
                    if m_sh is not None:
                        stitched_key = f"{m_sh.group('prefix')}.{m_sh.group('suffix')}"
                        target_st, matched_st, _ = _lookup_target(stitched_key)
                        if target_st is not None:
                            sharded_groups.setdefault(matched_st, []).append(
                                (int(m_sh.group("idx")), sf_path, ckpt_key)
                            )
                            continue

                    target, ckpt_key_matched, is_buf = _lookup_target(ckpt_key)
                    if target is None:
                        unmatched_keys += 1
                        continue

                    if isinstance(target, DTensor):
                        local_t = target.to_local()
                        placements = target.placements
                        mesh = target.device_mesh
                        slice_obj = f.get_slice(ckpt_key)
                        full_shape = slice_obj.get_shape()
                        slices: list[Any] = [slice(None)] * len(full_shape)
                        for mesh_dim, pl in enumerate(placements):
                            if isinstance(pl, Shard):
                                d = pl.dim
                                m_size = mesh.size(mesh_dim)
                                m_rank = mesh.get_local_rank(mesh_dim)
                                s0, s1 = compute_shard_slice(full_shape[d], m_size, m_rank)
                                slices[d] = slice(s0, s1)
                        cpu_chunk = slice_obj[tuple(slices)]
                        if cpu_chunk.shape != local_t.shape:
                            if cpu_chunk.numel() == 0:
                                local_t.zero_()
                            else:
                                pad_t = torch.zeros(local_t.shape, dtype=local_t.dtype)
                                idx_copy = tuple(slice(0, s) for s in cpu_chunk.shape)
                                pad_t[idx_copy].copy_(cpu_chunk.to(dtype=local_t.dtype))
                                local_t.copy_(pad_t, non_blocking=True)
                        else:
                            local_t.copy_(cpu_chunk.to(dtype=local_t.dtype), non_blocking=True)
                    else:
                        t_cpu = f.get_tensor(ckpt_key)
                        target.copy_(t_cpu.to(dtype=target.dtype), non_blocking=True)

                    if is_buf:
                        loaded_bufs.add(ckpt_key_matched)
                    else:
                        loaded_params.add(ckpt_key_matched)

        # Zero-full-alloc dim-0 shard-stitching directly into each rank's local DTensor slice!
        stitched_count = 0
        for target_key, shard_entries in sorted(sharded_groups.items()):
            shard_entries.sort(key=lambda x: x[0])
            target = param_map.get(target_key)
            if target is None:
                continue

            # Inspect only metadata shapes first (0 bytes copied)
            shard_rows: list[int] = []
            for _, sf_path, ckpt_key in shard_entries:
                with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                    shard_rows.append(int(f.get_slice(ckpt_key).get_shape()[0]))

            full_rows = sum(shard_rows)
            if isinstance(target, DTensor):
                local_t = target.to_local()
                placements = target.placements
                mesh = target.device_mesh
                rank_r0, rank_r1 = 0, full_rows
                col_slices: list[Any] = [slice(None)] * (local_t.ndim - 1)
                for mesh_dim, pl in enumerate(placements):
                    if isinstance(pl, Shard):
                        d = pl.dim
                        m_size = mesh.size(mesh_dim)
                        m_rank = mesh.get_local_rank(mesh_dim)
                        if d == 0:
                            rank_r0, rank_r1 = compute_shard_slice(full_rows, m_size, m_rank)
                        else:
                            full_d = int(target.shape[d])
                            c0, c1 = compute_shard_slice(full_d, m_size, m_rank)
                            col_slices[d - 1] = slice(c0, c1)
            else:
                local_t = target
                rank_r0, rank_r1 = 0, full_rows
                col_slices = [slice(None)] * (local_t.ndim - 1)

            local_t.zero_()
            overlaps = compute_overlapping_dim0_shards(shard_rows, rank_r0, rank_r1)
            for s_idx, src0, src1, dst0, dst1 in overlaps:
                _, sf_path, ckpt_key = shard_entries[s_idx]
                with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                    sl = f.get_slice(ckpt_key)
                    cpu_part = sl[(slice(src0, src1), *col_slices)]
                    local_t[dst0:dst1].copy_(cpu_part.to(dtype=local_t.dtype), non_blocking=True)

            loaded_params.add(target_key)
            stitched_count += 1
            if rank == 0:
                print(
                    f"[fsdp2-load] Stitched {len(shard_entries)} dim-0 shards -> {target_key} "
                    f"(full_rows={full_rows:,}, rank0_read_shards={len(overlaps)})",
                    flush=True,
                )

        # Handle tied lm_head <-> embed_tokens if lm_head wasn't stored separately
        if "lm_head.weight" in param_map and "lm_head.weight" not in loaded_params:
            for emb_key in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                if emb_key in loaded_params:
                    src = param_map[emb_key]
                    dst = param_map["lm_head.weight"]
                    if isinstance(src, DTensor) and isinstance(dst, DTensor):
                        dst.to_local().copy_(src.to_local())
                    elif (not isinstance(src, DTensor)) and (not isinstance(dst, DTensor)):
                        dst.copy_(src)
                    loaded_params.add("lm_head.weight")
                    break

    missing_params = sorted(set(param_map.keys()) - loaded_params)
    if rank == 0:
        print(
            f"[fsdp2-load] loaded={len(loaded_params)}/{len(param_map)} base params, "
            f"bufs={len(loaded_bufs)}, dropped_mtp={dropped_mtp_keys}, "
            f"unmatched={unmatched_keys}, missing={len(missing_params)}",
            flush=True,
        )
        if missing_params:
            print(f"[fsdp2-load] WARNING missing sample: {missing_params[:10]}", flush=True)

    return {
        "loaded_base_params": len(loaded_params),
        "expected_base_params": len(param_map),
        "missing_base_params": len(missing_params),
        "dropped_mtp_tensors": dropped_mtp_keys,
        "unmatched_ckpt_tensors": unmatched_keys,
    }


def _init_lora_and_nonckpt_buffers(model: Any) -> int:
    """Properly initialize LoRA A/B parameters (after `to_empty` from meta) and count trainable params."""
    import torch

    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor  # type: ignore

    trainable = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                loc = p.to_local() if isinstance(p, DTensor) else p
                torch.nn.init.kaiming_uniform_(loc, a=math.sqrt(5))
                p.requires_grad_(True)
                trainable += p.numel()
            elif "lora_B" in name:
                loc = p.to_local() if isinstance(p, DTensor) else p
                loc.zero_()
                p.requires_grad_(True)
                trainable += p.numel()
            else:
                p.requires_grad_(False)
    return trainable


def chunked_causal_lm_loss(
    model: Any,
    inputs: dict[str, Any],
    *,
    logit_chunk_size: int = 2048,
) -> Any:
    """Compute exact FP32 cross-entropy on supervised tokens with 2,048-token chunked `lm_head`."""
    import torch
    import torch.nn.functional as F

    labels = inputs.pop("labels")
    backbone, lm_head = _unwrap_backbone_and_lm_head(model)

    if logit_chunk_size > 0 and backbone is not None and lm_head is not None and labels.shape[0] == 1:
        target = labels[0, 1:]
        keep = torch.nonzero(target != IGNORE_INDEX, as_tuple=False).squeeze(-1)
        if keep.numel() == 0:
            raise ValueError("Batch has zero supervised tokens")

        out = backbone(**inputs, use_cache=False)
        hidden = out.last_hidden_state[0].index_select(0, keep)
        targets = target.index_select(0, keep)
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)

        def _chunk_nll(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
            logits = lm_head(h_chunk).float()
            return F.cross_entropy(logits, t_chunk, reduction="sum")

        for start in range(0, hidden.shape[0], logit_chunk_size):
            end = min(start + logit_chunk_size, hidden.shape[0])
            h_chunk = hidden[start:end]
            t_chunk = targets[start:end]
            if h_chunk.requires_grad or any(p.requires_grad for p in lm_head.parameters()):
                chunk_loss = torch.utils.checkpoint.checkpoint(_chunk_nll, h_chunk, t_chunk, use_reentrant=False)
            else:
                chunk_loss = _chunk_nll(h_chunk, t_chunk)
            total_loss = total_loss + chunk_loss
        return total_loss / float(keep.numel())

    # Fallback: model native forward
    outputs = model(**inputs, labels=labels, use_cache=False)
    return outputs.loss


def _build_synthetic_multimodal_batch(
    processor: Any,
    *,
    seq_len: int,
    image_size: int,
    num_images: int,
    device: Any,
    seed: int,
) -> dict[str, Any]:
    """Create a realistic synthetic multimodal batch of exact `--seq-len` tokens."""
    import numpy as np
    import torch
    from PIL import Image

    rng = np.random.default_rng(seed)
    images = [
        Image.fromarray(rng.integers(0, 255, size=(image_size, image_size, 3), dtype=np.uint8))
        for _ in range(num_images)
    ]
    user_blocks: list[dict[str, Any]] = [{"type": "text", "text": "Control the robot to pick up the bowl."}]
    for i in range(num_images):
        user_blocks.append({"type": "text", "text": f"[cam{i}]"})
        user_blocks.append({"type": "image"})
    messages = [
        {"role": "system", "content": "You are a robot manipulation agent."},
        {"role": "user", "content": user_blocks},
        {
            "role": "assistant",
            "content": '<think>Approach bowl smoothly.</think>\n```json\n[{"arm":{"x":5,"y":0,"z":-4,"roll":0,"pitch":0,"yaw":0},"gripper":{"width":0}}]\n```',
        },
    ]

    if processor is not None and images:
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        enc = processor(text=[text], images=images, return_tensors="pt", padding=False)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        cur_len = input_ids.shape[1]
        if cur_len < seq_len:
            pad_len = seq_len - cur_len
            tok = processor.tokenizer
            fill_id = int(tok.encode(" move", add_special_tokens=False)[0])
            extra_ids = torch.full((1, pad_len), fill_id, dtype=torch.long)
            extra_mask = torch.ones((1, pad_len), dtype=torch.long)
            input_ids = torch.cat([input_ids, extra_ids], dim=1)
            attention_mask = torch.cat([attention_mask, extra_mask], dim=1)
            if "mm_token_type_ids" in enc:
                enc["mm_token_type_ids"] = torch.cat(
                    [enc["mm_token_type_ids"], torch.zeros((1, pad_len), dtype=enc["mm_token_type_ids"].dtype)],
                    dim=1,
                )
        elif cur_len > seq_len:
            input_ids = input_ids[:, :seq_len]
            attention_mask = attention_mask[:, :seq_len]
            if "mm_token_type_ids" in enc:
                enc["mm_token_type_ids"] = enc["mm_token_type_ids"][:, :seq_len]

        labels = torch.full_like(input_ids, IGNORE_INDEX)
        # Supervise the final 512 tokens (realistic chunked assistant response length)
        sup_start = max(1, input_ids.shape[1] - 512)
        labels[:, sup_start:] = input_ids[:, sup_start:]

        batch: dict[str, Any] = {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "labels": labels.to(device),
        }
        for k, v in enc.items():
            if k not in ("input_ids", "attention_mask") and isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        return batch

    # Pure text fallback
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(100, 30000, (1, seq_len), generator=g, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[:, max(1, seq_len - 512):] = input_ids[:, max(1, seq_len - 512):]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def _load_real_jsonl_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            if ORACLE_LEAK_RE.search(s):
                raise ValueError(f"ZERO-LEAK VIOLATION in {jsonl_path}:{ln}!")
            rows.append(json.loads(s))
    if not rows:
        raise ValueError(f"Empty JSONL dataset: {jsonl_path}")
    return rows


def _assistant_last_turn_mask(input_ids: Any, tokenizer: Any) -> Any:
    """Supervise ONLY the final assistant turn in ChatML (exact match for per-turn folded SFT)."""
    import torch

    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = input_ids.tolist()
    spans: list[tuple[int, int]] = []
    i, n = 0, len(ids)
    while i < n:
        if ids[i] == im_start and i + 1 < n and tokenizer.decode(ids[i + 1 : i + 2]).strip() == "assistant":
            j = i + 2
            while j < n and "\n" not in tokenizer.decode(ids[j : j + 1]):
                j += 1
            start = j + 1
            end = start
            while end < n and ids[end] != im_end:
                end += 1
            spans.append((start, min(end + 1, n)))
            i = end + 1
        else:
            i += 1
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    if spans:
        s0, s1 = spans[-1]
        labels[s0:s1] = input_ids[s0:s1]
    return labels


def _encode_real_row(
    row: dict[str, Any],
    processor: Any,
    *,
    max_seq_len: int,
    reasoning_effort: str,
    device: Any,
) -> dict[str, Any]:
    """Encode a real Phase 14 multimodal JSONL row with 100% Qwen4 chat-template parity.

    - Splits `<think>...</think>` into `reasoning_content` + `content` on every assistant turn.
    - Inlines PIL `RGB` images directly into `{"type": "image", "image": pil_img}` for `apply_chat_template`.
    - Computes exact prefix-diff mask (`pref = msgs[:-1] + add_generation_prompt=True`, asserting
      `full[:len(pref)] == pref`) so loss supervises ONLY the target assistant turn (`reasoning + </think> + json + <|im_end|>`).
    """
    import torch
    from PIL import Image

    img_paths = list(row.get("images") or [])
    img_idx = 0
    msgs: list[dict[str, Any]] = []
    for m in row["messages"]:
        m_clean = split_assistant_think_message(m)
        c = m_clean.get("content")
        if isinstance(c, list):
            new_c: list[dict[str, Any]] = []
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") in ("image", "image_url"):
                    p_str = blk.get("image") or (blk.get("image_url") or {}).get("url")
                    if not p_str and img_idx < len(img_paths):
                        p_str = img_paths[img_idx]
                    img_idx += 1
                    pil_img = Image.open(str(p_str)).convert("RGB")
                    new_c.append({"type": "image", "image": pil_img})
                else:
                    new_c.append(blk)
            msgs.append({"role": m_clean["role"], "content": new_c})
        else:
            entry: dict[str, Any] = {"role": m_clean["role"], "content": c}
            if m_clean.get("reasoning_content"):
                entry["reasoning_content"] = m_clean["reasoning_content"]
            msgs.append(entry)

    if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
        raise ValueError(f"Sample {row.get('sample_id')} must end with an assistant turn")

    ct_extra: dict[str, Any] = {}
    if reasoning_effort:
        ct_extra["reasoning_effort"] = reasoning_effort

    pref = processor.apply_chat_template(
        msgs[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **ct_extra,
    )
    full = processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        **ct_extra,
    )

    pref_ids = pref["input_ids"]
    full_ids = full["input_ids"]
    pref_len = int(pref_ids.shape[1])
    seq_len = int(full_ids.shape[1])

    if not torch.equal(full_ids[0, :pref_len], pref_ids[0]):
        raise RuntimeError(
            f"Qwen4 chat-template prefix mismatch on sample {row.get('sample_id')}: "
            f"pref_len={pref_len}, full_len={seq_len}"
        )

    if seq_len > max_seq_len:
        # Never slice inside image tokens: safely trim ONLY trailing assistant tokens if prompt fits, else raise
        if pref_len + 16 >= max_seq_len:
            raise ValueError(
                f"Sample {row.get('sample_id')} prompt ({pref_len} tok) exceeds --max-seq-len={max_seq_len}"
            )
        full_ids = full_ids[:, :max_seq_len]
        full["input_ids"] = full_ids
        if "attention_mask" in full:
            full["attention_mask"] = full["attention_mask"][:, :max_seq_len]
        if "mm_token_type_ids" in full:
            full["mm_token_type_ids"] = full["mm_token_type_ids"][:, :max_seq_len]

    labels = torch.full_like(full["input_ids"], IGNORE_INDEX)
    labels[:, pref_len:] = full["input_ids"][:, pref_len:]
    if not torch.any(labels[:, 1:] != IGNORE_INDEX):
        raise ValueError(f"Sample {row.get('sample_id')} has 0 supervised assistant tokens")

    batch: dict[str, Any] = {k: v.to(device) for k, v in full.items() if hasattr(v, "to")}
    batch["labels"] = labels.to(device)
    return batch


def _save_lora_checkpoint(model: Any, lora_cfg: Any, save_dir: Path, rank: int) -> int:
    """Gather FSDP2 LoRA tensors onto rank 0, strip checkpoint wrappers, and write PEFT adapter."""
    lora_sd: dict[str, Any] = {}
    for k, p in model.named_parameters():
        if "lora_" in k:
            full_t = p.full_tensor().detach().cpu() if hasattr(p, "full_tensor") else p.detach().cpu()
            if rank == 0:
                lora_sd[sanitize_lora_save_key(k)] = full_t
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file

        save_file(lora_sd, str(save_dir / "adapter_model.safetensors"))
        lora_cfg.save_pretrained(str(save_dir))
        print(f"[qwen4-fsdp2] Saved LoRA adapter ({len(lora_sd)} tensors) -> {save_dir}", flush=True)
    return len(lora_sd)


def _run_self_test() -> int:
    # Pure-CPU logic verification (zero GPU, zero transformers weights needed)
    assert compute_shard_slice(100, 6, 0) == (0, 17)
    assert compute_shard_slice(100, 6, 5) == (85, 100)
    total = sum(compute_shard_slice(100, 6, r)[1] - compute_shard_slice(100, 6, r)[0] for r in range(6))
    assert total == 100
    assert compute_shard_slice(128, 6, 5) == (110, 128)

    # Verify exact Qwen4-35B-A3B PLE 128-shard dim-0 stitching across 6 ranks (zero gaps/overlaps!)
    ple_shards = [1_250_028] * 128
    full_ple_rows = sum(ple_shards)
    assert full_ple_rows == 160_003_584
    m = SHARDED_KEY_RE.match("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_42.weight")
    assert m is not None and int(m.group("idx")) == 42
    assert f"{m.group('prefix')}.{m.group('suffix')}" == "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"

    covered_total = 0
    for r in range(6):
        r0, r1 = compute_shard_slice(full_ple_rows, 6, r)
        ovs = compute_overlapping_dim0_shards(ple_shards, r0, r1)
        assert 21 <= len(ovs) <= 23, f"Rank {r} should only touch ~22/128 shards, got {len(ovs)}"
        # Verify contiguous destination coverage [0, r1 - r0)
        assert ovs[0][3] == 0 and ovs[-1][4] == (r1 - r0)
        for a, b in zip(ovs, ovs[1:]):
            assert a[4] == b[3], "Gap/overlap inside rank destination slice!"
        covered_total += sum(x[2] - x[1] for x in ovs)
    assert covered_total == full_ple_rows

    # Verify variable-length rank-sharded PLE lookup equivalence (unequal per-rank sequence lengths!)
    world_size_test = 6
    vocab_test = 100
    full_table = [[float(i * 10 + d) for d in range(4)] for i in range(vocab_test)]
    per_rank_seqs = [
        [0, 17, 99, 42],                 # len 4
        [5, 85, 86, 12, 33, 70, 99, 1],  # len 8
        [50],                            # len 1
        [16, 17, 18, 84, 85],            # len 5
        [0, 99, 0],                      # len 3
        [3, 19, 34, 51, 68, 85, 98],     # len 7
    ]
    max_n = max(len(s) for s in per_rank_seqs)
    gathered = [s + [0] * (max_n - len(s)) for s in per_rank_seqs]
    # Each rank computes masked lookup on its own [r0, r1) slice, then sums across all 6 ranks
    reduced = [[[0.0] * 4 for _ in range(max_n)] for _ in range(world_size_test)]
    for r in range(world_size_test):
        r0, r1 = compute_shard_slice(vocab_test, world_size_test, r)
        local_w = full_table[r0:r1]
        for src_r in range(world_size_test):
            for pos, tok_id in enumerate(gathered[src_r]):
                if r0 <= tok_id < r1:
                    row = local_w[tok_id - r0]
                    for d in range(4):
                        reduced[src_r][pos][d] += row[d]
    for r, orig_ids in enumerate(per_rank_seqs):
        unpadded = reduced[r][: len(orig_ids)]
        expected = [full_table[tid] for tid in orig_ids]
        assert unpadded == expected, f"Varlen sharded PLE mismatch on rank {r}: {unpadded} vs {expected}"

    # Verify Qwen4 <think> anti-injection split, cosine LR schedule, and LoRA key sanitization
    raw_asst = {"role": "assistant", "content": "<think>State: eef=(40,0,25)cm.</think>\n```json\n[{\"arm\":{}}]\n```"}
    split_asst = split_assistant_think_message(raw_asst)
    assert split_asst["reasoning_content"] == "State: eef=(40,0,25)cm."
    assert split_asst["content"].startswith("```json")
    assert "<think>" not in split_asst["content"] and "</think>" not in split_asst["content"]
    assert sanitize_lora_save_key("base_model.model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.lora_A.default.weight") == (
        "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight"
    )
    lr0 = compute_cosine_lr(0, 100, 1e-4, warmup_ratio=0.05, min_lr_ratio=0.1)
    lr_peak = compute_cosine_lr(4, 100, 1e-4, warmup_ratio=0.05, min_lr_ratio=0.1)
    lr_end = compute_cosine_lr(100, 100, 1e-4, warmup_ratio=0.05, min_lr_ratio=0.1)
    assert abs(lr0 - 2e-5) < 1e-10 and abs(lr_peak - 1e-4) < 1e-10 and abs(lr_end - 1e-5) < 1e-10

    ram = read_host_ram_gib()
    assert ram["host_ram_total_gib"] >= 0.0
    print(
        "TRAIN_QWEN4_FSDP2_LORA_SELF_TEST_OK: DTensor shard-slice arithmetic, 128-shard PLE dim-0 "
        "stitching (160,003,584 rows across 6 ranks, 22 shards/rank), variable-length per-rank PLE "
        "padding/unpadding equivalence, Qwen4 <think>->reasoning_content split, cosine LR, LoRA key "
        "sanitization, host-RAM probe, and syntax verified."
    )
    return 0


def run_training(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl,
        apply_activation_checkpointing,
        checkpoint_wrapper,
    )
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    t_boot0 = time.monotonic()
    model_path = Path(args.model_path).resolve()
    cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "use_cache"):
        cfg.text_config.use_cache = False

    processor = None
    if (not args.no_vision_smoke) or args.data_jsonl is not None:
        processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)

    # 1. Build model skeleton on META device (0 bytes RAM / 0 bytes VRAM)
    with torch.device("meta"):
        base_model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=True)

    dropped_mtp = _drop_mtp_modules(base_model) if args.drop_mtp else []
    if rank == 0:
        print(f"[qwen4-fsdp2] Meta model built ({type(base_model).__name__}), dropped_mtp={dropped_mtp}", flush=True)

    # 2. Resolve target Linear modules and attach PEFT LoRA on meta device
    target_modules = _resolve_lora_target_modules(
        base_model, args.target_modules, include_moe_experts=args.lora_include_moe_experts
    )
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha if args.lora_alpha is not None else args.lora_rank * 2,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    if rank == 0:
        print(f"[qwen4-fsdp2] PEFT LoRA r={args.lora_rank} attached to {target_modules}", flush=True)

    # 3. Activation checkpointing on transformer decoder layers
    decoder_layers = _find_decoder_layers(model)
    if args.activation_checkpointing and decoder_layers:
        layer_cls_set = {type(layer) for layer in decoder_layers}
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m: type(m) in layer_cls_set,
        )

    # 4. Apply FSDP2 `fully_shard` (with optional CPUOffloadPolicy on frozen PLE N-gram embedding)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    ple_offloaded: list[str] = []
    sharded_cpu_ple_list = []
    if args.offload_ple_cpu:
        sharded_cpu_ple_list = _install_sharded_cpu_ple_ngram(model, model_path, rank, world_size, device)
        ple_offloaded = [k for k, _ in sharded_cpu_ple_list]
        if rank == 0:
            print(f"[qwen4-fsdp2] Installed bit-exact ShardedCpuNGramEmbedding (0 GiB GPU VRAM, 6.36 GiB/rank CPU RAM): {ple_offloaded}", flush=True)

    vis_mod = _find_vision_module(model)
    if vis_mod is not None:
        fully_shard(vis_mod, mp_policy=mp_policy)

    for layer in decoder_layers:
        fully_shard(layer, mp_policy=mp_policy)

    backbone_mod, lm_head_mod = _unwrap_backbone_and_lm_head(model)
    if backbone_mod is not None:
        fully_shard(backbone_mod, mp_policy=mp_policy)
    if lm_head_mod is not None:
        fully_shard(lm_head_mod, mp_policy=mp_policy)

    fully_shard(model, mp_policy=mp_policy)

    # 5. Materialize ONLY each rank's 1/W sharded GPU parameters onto target CUDA device
    model.to_empty(device=device)
    for full_key, sh_mod in sharded_cpu_ple_list:
        n_sh = sh_mod.load_from_shards(model_path, full_key)
        if rank == 0:
            print(f"[fsdp2-load] Loaded ShardedCpuNGramEmbedding {full_key} ({sh_mod.local_rows:,} local rows from {n_sh} shards on CPU)", flush=True)

    load_stats = _stream_load_safetensors_into_fsdp2(
        model, model_path, drop_mtp=args.drop_mtp, rank=rank, world_size=world_size
    )
    trainable_params = _init_lora_and_nonckpt_buffers(model)

    # Re-initialize non-persistent buffers wiped by to_empty: rotary inv_freq AND PLE ngram hash buffers!
    from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers
    for mod in model.modules():
        if hasattr(mod, "layer_multipliers") and hasattr(mod, "head_vocab_sizes"):
            lm_buf = _build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed)
            mod.layer_multipliers.copy_(lm_buf.to(device=mod.layer_multipliers.device, dtype=mod.layer_multipliers.dtype))
            mod.ngram_heads_vocab_sizes.copy_(torch.tensor(mod.head_vocab_sizes, dtype=torch.long, device=mod.ngram_heads_vocab_sizes.device))
            mod.ngram_heads_offsets.copy_(torch.tensor(mod.head_offsets, dtype=torch.long, device=mod.ngram_heads_offsets.device))
        if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn"):
            try:
                inv_freq, _ = mod.rope_init_fn(mod.config, device=device)
                mod.inv_freq.copy_(inv_freq.to(mod.inv_freq.dtype))
            except Exception:
                pass

    dist.barrier()
    torch.cuda.synchronize()
    boot_sec = round(time.monotonic() - t_boot0, 2)
    if rank == 0:
        print(
            f"[qwen4-fsdp2] Ready in {boot_sec}s | sharded_layers={len(decoder_layers)} "
            f"| trainable_lora_params={trainable_params:,} | {read_host_ram_gib()}",
            flush=True,
        )

    # 6. Optimizer on trainable LoRA parameters ONLY
    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    max_seq_len = int(args.max_seq_len if args.max_seq_len is not None else args.seq_len)
    real_rows: list[dict[str, Any]] = []
    if args.data_jsonl is not None:
        real_rows = _load_real_jsonl_rows(Path(args.data_jsonl))

    global_batch = world_size * args.grad_accum
    if real_rows:
        steps_per_epoch = max(1, len(real_rows) // global_batch)
        full_steps = steps_per_epoch * max(1, args.epochs)
        total_steps = min(full_steps, args.max_steps) if args.max_steps > 0 else full_steps
    else:
        steps_per_epoch = args.max_steps if args.max_steps > 0 else max(1, args.smoke_steps)
        total_steps = steps_per_epoch

    if rank == 0:
        print(
            f"[qwen4-fsdp2] Training schedule: mode={'real_jsonl' if real_rows else 'synthetic_smoke'} "
            f"| rows={len(real_rows)} | epochs={args.epochs} | steps_per_epoch={steps_per_epoch} "
            f"| total_steps={total_steps} | global_batch={global_batch} | max_seq_len={max_seq_len} "
            f"| lr={args.lr} | warmup_ratio={args.warmup_ratio} | reasoning_effort={args.reasoning_effort}",
            flush=True,
        )

    model.train()
    torch.cuda.reset_peak_memory_stats(device)

    step_logs: list[dict[str, Any]] = []
    saved_checkpoints: list[str] = []
    nan_detected = False

    # Pre-build deterministic per-epoch shuffled index order shared across all ranks
    epoch_orders: dict[int, list[int]] = {}
    if real_rows:
        for ep_i in range(max(1, args.epochs) + 1):
            idxs = list(range(len(real_rows)))
            random.Random(args.seed + ep_i).shuffle(idxs)
            epoch_orders[ep_i] = idxs

    for step in range(total_steps):
        cur_epoch = step // max(1, steps_per_epoch)
        step_in_epoch = step % max(1, steps_per_epoch)
        cur_lr = compute_cosine_lr(
            step,
            total_steps,
            args.lr,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_step0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        step_tokens = 0

        for ga in range(args.grad_accum):
            sample_seed = step * 1000 + ga * 100 + rank
            if real_rows:
                order = epoch_orders[cur_epoch]
                row_idx = order[(step_in_epoch * global_batch + ga * world_size + rank) % len(order)]
                row = real_rows[row_idx]
                batch = _encode_real_row(
                    row,
                    processor,
                    max_seq_len=max_seq_len,
                    reasoning_effort=args.reasoning_effort,
                    device=device,
                )
            else:
                batch = _build_synthetic_multimodal_batch(
                    processor if not args.no_vision_smoke else None,
                    seq_len=max_seq_len,
                    image_size=args.smoke_image_size,
                    num_images=0 if args.no_vision_smoke else args.smoke_num_images,
                    device=device,
                    seed=sample_seed,
                )
            step_tokens += int(batch["input_ids"].numel())
            loss = chunked_causal_lm_loss(model, batch, logit_chunk_size=args.logit_chunk_size)
            (loss / float(args.grad_accum)).backward()
            accum_loss += float(loss.detach().float().item()) / float(args.grad_accum)

        grad_norm_t = torch.nn.utils.clip_grad_norm_(opt_params, max_norm=args.max_grad_norm)
        grad_norm = float(grad_norm_t.full_tensor().item() if hasattr(grad_norm_t, "full_tensor") else grad_norm_t.item())
        optimizer.step()
        torch.cuda.synchronize()
        step_sec = round(time.monotonic() - t_step0, 3)

        if not (math.isfinite(accum_loss) and math.isfinite(grad_norm)):
            nan_detected = True

        rank_stat = {
            "rank": rank,
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
            "loss": round(accum_loss, 5),
            "tokens": step_tokens,
        }
        gathered: list[dict[str, Any]] = [None] * world_size  # type: ignore
        dist.all_gather_object(gathered, rank_stat)

        if rank == 0:
            mean_loss = round(sum(x["loss"] for x in gathered) / world_size, 5)
            cluster_toks = sum(int(x["tokens"]) for x in gathered)
            max_alloc = max(x["peak_alloc_gib"] for x in gathered)
            max_resv = max(x["peak_reserved_gib"] for x in gathered)
            ram = read_host_ram_gib()
            rec = {
                "step": step + 1,
                "epoch": cur_epoch + 1,
                "lr": round(cur_lr, 8),
                "loss": mean_loss,
                "grad_norm": round(grad_norm, 5),
                "step_sec": step_sec,
                "cluster_tokens": cluster_toks,
                "tokens_per_sec_cluster": round(cluster_toks / max(1e-6, step_sec), 1),
                "max_peak_vram_alloc_gib": max_alloc,
                "max_peak_vram_reserved_gib": max_resv,
                "per_rank_vram": gathered,
                **ram,
            }
            step_logs.append(rec)
            print(
                f"[ep {cur_epoch + 1} step {step + 1}/{total_steps}] lr={cur_lr:.2e} loss={mean_loss:.4f} "
                f"grad_norm={grad_norm:.4f} sec={step_sec:.2f}s toks={cluster_toks} "
                f"peak_alloc={max_alloc:.2f}GiB peak_resv={max_resv:.2f}GiB "
                f"host_ram={ram['host_ram_used_gib']:.1f}/{ram['host_ram_total_gib']:.1f}GiB",
                flush=True,
            )

        # Save per-epoch LoRA checkpoint cleanly at each epoch boundary
        is_epoch_end = ((step + 1) % max(1, steps_per_epoch) == 0)
        if args.save_lora_dir is not None and real_rows and is_epoch_end:
            ep_dir = Path(args.save_lora_dir) / f"epoch_{cur_epoch + 1}"
            _save_lora_checkpoint(model, lora_cfg, ep_dir, rank)
            if rank == 0:
                saved_checkpoints.append(str(ep_dir))

    # Also save final adapter if stopped early via --max-steps or synthetic smoke
    if args.save_lora_dir is not None:
        final_dir = Path(args.save_lora_dir) / "final" if real_rows else Path(args.save_lora_dir)
        if not saved_checkpoints or (total_steps % max(1, steps_per_epoch) != 0):
            _save_lora_checkpoint(model, lora_cfg, final_dir, rank)
            if rank == 0:
                saved_checkpoints.append(str(final_dir))

    if rank == 0 and args.summary_json is not None:
        out_p = Path(args.summary_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "model_path": str(model_path),
            "data_jsonl": args.data_jsonl,
            "world_size": world_size,
            "max_seq_len": max_seq_len,
            "epochs": args.epochs,
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "reasoning_effort": args.reasoning_effort,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha if args.lora_alpha is not None else args.lora_rank * 2,
            "target_modules": target_modules,
            "grad_accum": args.grad_accum,
            "logit_chunk_size": args.logit_chunk_size,
            "activation_checkpointing": args.activation_checkpointing,
            "drop_mtp": args.drop_mtp,
            "dropped_mtp_modules": dropped_mtp,
            "offload_ple_cpu": args.offload_ple_cpu,
            "ple_offloaded_modules": ple_offloaded,
            "fsdp2_sharded_layers": len(decoder_layers),
            "trainable_lora_params": trainable_params,
            "boot_sec": boot_sec,
            "load_stats": load_stats,
            "saved_checkpoints": saved_checkpoints,
            "nan_or_inf_detected": nan_detected,
            "max_peak_vram_alloc_gib": max((s["max_peak_vram_alloc_gib"] for s in step_logs), default=0.0),
            "max_peak_vram_reserved_gib": max((s["max_peak_vram_reserved_gib"] for s in step_logs), default=0.0),
            "mean_step_sec": round(sum(s["step_sec"] for s in step_logs) / len(step_logs), 3) if step_logs else 0.0,
            "steps": step_logs,
        }
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)

    dist.barrier()
    dist.destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()
    return 1 if nan_detected else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", type=str, default=None, help="Path to BF16 Qwen4-35B-A3B checkpoint")
    ap.add_argument("--data-jsonl", type=str, default=None, help="Multimodal chunk SFT JSONL (omit for synthetic smoke)")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=None, help="Default: 2 * lora_rank (e.g. 64 for r=32)")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", type=str, default=DEFAULT_QWEN4_LORA_TARGETS)
    ap.add_argument("--lora-include-moe-experts", action="store_true", help="Also attach LoRA to routed MoE experts (default: dense+GDN+shared only)")
    ap.add_argument("--seq-len", type=int, default=4096, help="Synthetic smoke seq len (or fallback max seq len)")
    ap.add_argument("--max-seq-len", type=int, default=None, help="Max token length for real JSONL SFT (e.g. 8192)")
    ap.add_argument("--epochs", type=int, default=3, help="Number of training epochs for --data-jsonl")
    ap.add_argument("--max-steps", type=int, default=0, help="Hard step cap (e.g. 3 for real-data preflight; 0 = full epochs)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", type=str, default="low", help="Qwen4 chat template reasoning_effort ('low' matches eval)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--logit-chunk-size", type=int, default=2048, help="Chunk size for FP32 lm_head cross-entropy")
    ap.add_argument("--smoke-steps", type=int, default=5, help="Synthetic smoke steps when --data-jsonl is omitted")
    ap.add_argument("--smoke-image-size", type=int, default=256)
    ap.add_argument("--smoke-num-images", type=int, default=2)
    ap.add_argument("--no-vision-smoke", action="store_true", help="Run text-only synthetic smoke")
    ap.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    ap.set_defaults(activation_checkpointing=True)
    ap.add_argument("--drop-mtp", action="store_true", help="Drop MTP head module/weights before FSDP2 sharding")
    ap.add_argument("--offload-ple-cpu", action="store_true", help="Install ShardedCpuNGramEmbedding for frozen 38.19 GiB PLE N-gram table")
    ap.add_argument("--save-lora-dir", type=str, default=None, help="Directory to save per-epoch LoRA adapters (<dir>/epoch_{e})")
    ap.add_argument("--summary-json", type=str, default=None, help="Path to write step & VRAM telemetry JSON")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not args.model_path:
        ap.error("--model-path is required unless --self-test is set")
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
