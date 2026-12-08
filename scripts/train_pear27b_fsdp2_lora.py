#!/usr/bin/env python3
"""Standalone 6-GPU PyTorch FSDP2 + PEFT Pure-BF16 LoRA Trainer for Qwen3.8-27B-PEAR (`Qwen3_5ForConditionalGeneration`).

Designed for 6x 48GB RTX 4090 PCIe nodes (`51.83 GiB` dense BF16 -> only `8.64 GiB/GPU` weights!):
  1. Meta-device init -> regex PEFT LoRA (`r=32, alpha=64`, targeting exact 496 LM linear layers and
     optionally `--include-projector` for ONLY the 2 `model.visual.merger.linear_fc[12]` modules without
     colliding with the 27 ViT `visual.blocks.*.mlp.linear_fc[12]` modules!).
  2. Activation checkpointing (`NO_REENTRANT`) on all 64 `Qwen3_5DecoderLayer`s + disjoint FSDP2 `fully_shard`
     (`visual`, 64 decoder layers, `backbone`, `lm_head`, root) with `MixedPrecisionPolicy(bf16, fp32)`.
  3. Mmap-shared streaming safetensors slice loader directly into each rank's 1/6 DTensor shard
     (loads all 1,184/1,184 base params with `0` missing and <15 GiB host RAM), followed by exact re-init
     and finiteness verification of all 4 RoPE buffers (`visual.rotary_emb` & `language_model.rotary_emb`).
  4. Exact `Qwen3_5` chat-template parity: splits `<think>...</think>` into `reasoning_content` + `content`
     (avoiding Qwen3.5/3.8 anti-injection prefix corruption), inlines PIL RGB images, asserts exact prefix match
     `full[:pref_len] == pref`, and computes 2,048-token chunked FP32 `lm_head` cross-entropy ONLY on the target
     assistant turn.
  5. Cosine LR with warmup (`--lr 1e-4`, `--warmup-ratio 0.05`, `--epochs 3`, `--grad-accum 2`, `--max-steps`
     for 3-step real-data preflight) + clean per-epoch LoRA saving (`<save_lora_dir>/epoch_{e}` with
     `._checkpoint_wrapped_module.` stripped) + full per-rank VRAM/loss/gnorm telemetry JSON.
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

LM_LINEAR_LEAVES = (
    "q_proj|k_proj|v_proj|o_proj|"
    "in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|"
    "gate_proj|up_proj|down_proj"
)


def build_pear27b_lora_regex(*, include_projector: bool = False) -> str:
    """Exact PEFT regex matching 496 LM linear modules (+2 visual.merger projector modules if requested).

    Avoids matching the 27 ViT `model.visual.blocks.*.mlp.linear_fc{1,2}` modules!
    """
    lm_pat = rf"\.language_model\.layers\.\d+\..*\.({LM_LINEAR_LEAVES})"
    if include_projector:
        return rf".*({lm_pat}|\.visual\.merger\.linear_fc[12])$"
    return rf".*{lm_pat}$"


def compute_shard_slice(full_dim: int, mesh_size: int, rank: int) -> tuple[int, int]:
    """Exact PyTorch DTensor Shard(dim) slice `[start, end)` for `rank` of `mesh_size`."""
    chunk = math.ceil(full_dim / mesh_size)
    start = min(full_dim, rank * chunk)
    end = min(full_dim, start + chunk)
    return start, end


def split_assistant_think_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Split `<think>...</think>\\n<content>` into `reasoning_content` + `content` for Qwen3.5/3.8 template."""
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


def compute_resume_step_range(
    *,
    steps_per_epoch: int,
    epochs: int,
    start_epoch: int = 1,
    max_steps: int = 0,
) -> tuple[int, int, int]:
    """Return `(start_step, end_step, global_total_steps)` for seamless epoch-boundary continuation.

    Example: `steps_per_epoch=98, epochs=3, start_epoch=2` -> `(98, 294, 294)` so cosine LR and
    per-epoch shuffle seeds continue seamlessly from epoch 2 without re-running epoch 1 or resetting warmup.
    """
    if start_epoch < 1:
        raise ValueError(f"--start-epoch must be >= 1, got {start_epoch}")
    global_total_steps = max(1, steps_per_epoch) * max(1, epochs)
    start_step = (start_epoch - 1) * max(1, steps_per_epoch)
    if start_step >= global_total_steps:
        raise ValueError(f"--start-epoch={start_epoch} exceeds --epochs={epochs}")
    end_step = min(global_total_steps, start_step + max_steps) if max_steps > 0 else global_total_steps
    return start_step, end_step, global_total_steps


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


def _unwrap_base_hf_model(model: Any) -> Any:
    cur = model
    for _ in range(5):
        if hasattr(cur, "module"):
            cur = cur.module
        elif hasattr(cur, "get_base_model"):
            cur = cur.get_base_model()
        elif hasattr(cur, "base_model") and hasattr(cur.base_model, "model") and not hasattr(cur, "lm_head"):
            cur = cur.base_model.model
        else:
            break
    return cur


def _find_decoder_layers(model: Any) -> list[Any]:
    base = _unwrap_base_hf_model(model)
    for path in (("model", "language_model", "layers"), ("language_model", "layers"), ("model", "layers")):
        cur = base
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) > 0:
            return list(cur)
    raise RuntimeError(f"Could not locate decoder layers inside {type(base).__name__}")


def _find_vision_module(model: Any) -> Any | None:
    base = _unwrap_base_hf_model(model)
    for path in (("model", "visual"), ("visual",)):
        cur = base
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            return cur
    return None


def _reinit_rope_buffers(model: Any, device: Any) -> list[str]:
    """Re-initialize all non-persistent RoPE buffers (both language_model.rotary_emb & visual.rotary_emb)."""
    import torch

    reinitialized: list[str] = []
    for mod_name, mod in model.named_modules():
        if not hasattr(mod, "inv_freq"):
            continue
        inv_freq = None
        if hasattr(mod, "rope_init_fn") and hasattr(mod, "config"):
            inv_freq, _ = mod.rope_init_fn(mod.config, device=device)
        else:
            # Qwen3_5VisionRotaryEmbedding: dim = 2 * len(inv_freq), default theta = 10000.0
            dim = int(mod.inv_freq.numel()) * 2
            theta = float(getattr(mod, "theta", getattr(mod, "base", 10000.0)))
            inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / float(dim)))
        with torch.no_grad():
            mod.inv_freq.copy_(inv_freq.to(device=mod.inv_freq.device, dtype=mod.inv_freq.dtype))
            reinitialized.append(f"{mod_name}.inv_freq")
            if hasattr(mod, "original_inv_freq") and mod.original_inv_freq is not None:
                mod.original_inv_freq.copy_(
                    inv_freq.to(device=mod.original_inv_freq.device, dtype=mod.original_inv_freq.dtype)
                )
                reinitialized.append(f"{mod_name}.original_inv_freq")

    # Sanity-check finiteness of ALL model buffers after to_empty + reinit
    for bname, buf in model.named_buffers():
        if buf.is_floating_point() and not torch.isfinite(buf).all():
            raise RuntimeError(f"Non-finite buffer after to_empty/reinit: {bname}")
    return reinitialized


def _stream_load_safetensors_into_fsdp2(
    model: Any,
    model_path: Path,
    *,
    rank: int,
) -> dict[str, int]:
    """Stream safetensors slices directly into FSDP2 DTensor local shards with O(1-shard) host RAM."""
    import torch
    from safetensors import safe_open

    try:
        from torch.distributed.tensor import DTensor, Shard
    except ImportError:
        from torch.distributed._tensor import DTensor, Shard  # type: ignore

    param_map: dict[str, torch.nn.Parameter] = {}
    for pname, param in model.named_parameters():
        if "lora_" in pname:
            continue
        canon = pname
        if canon.startswith("base_model.model."):
            canon = canon[len("base_model.model."):]
        canon = canon.replace("._checkpoint_wrapped_module.", ".").replace(".base_layer.", ".")
        param_map[canon] = param

    idx_path = model_path / "model.safetensors.index.json"
    if idx_path.is_file():
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, fname in weight_map.items():
            shard_to_keys.setdefault(fname, []).append(k)
        shard_files = [(model_path / fname, keys) for fname, keys in sorted(shard_to_keys.items())]
    else:
        single = model_path / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            shard_files = [(single, list(f.keys()))]

    loaded_params: set[str] = set()
    unmatched_keys = 0

    with torch.no_grad():
        for sf_path, keys in shard_files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                for ckpt_key in keys:
                    target = param_map.get(ckpt_key)
                    matched_key = ckpt_key
                    if target is None:
                        alt = ckpt_key[6:] if ckpt_key.startswith("model.") else f"model.{ckpt_key}"
                        target = param_map.get(alt)
                        matched_key = alt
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
                                s0, s1 = compute_shard_slice(full_shape[d], mesh.size(mesh_dim), mesh.get_local_rank(mesh_dim))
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

                    loaded_params.add(matched_key)

    missing_params = sorted(set(param_map.keys()) - loaded_params)
    if rank == 0:
        print(
            f"[pear27b-load] loaded={len(loaded_params)}/{len(param_map)} base params, "
            f"unmatched={unmatched_keys}, missing={len(missing_params)}",
            flush=True,
        )
        if missing_params:
            print(f"[pear27b-load] ERROR missing sample: {missing_params[:10]}", flush=True)
    if missing_params:
        raise RuntimeError(f"Missing {len(missing_params)} base params during safetensors load: {missing_params[:5]}")

    return {
        "loaded_base_params": len(loaded_params),
        "expected_base_params": len(param_map),
        "missing_base_params": 0,
        "unmatched_ckpt_tensors": unmatched_keys,
    }


def _init_lora_params(model: Any) -> tuple[int, int]:
    import torch

    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor  # type: ignore

    trainable = 0
    lora_tensor_count = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                loc = p.to_local() if isinstance(p, DTensor) else p
                torch.nn.init.kaiming_uniform_(loc, a=math.sqrt(5))
                p.requires_grad_(True)
                trainable += p.numel()
                lora_tensor_count += 1
            elif "lora_B" in name:
                loc = p.to_local() if isinstance(p, DTensor) else p
                loc.zero_()
                p.requires_grad_(True)
                trainable += p.numel()
                lora_tensor_count += 1
            else:
                p.requires_grad_(False)
    return trainable, lora_tensor_count


def _load_init_lora_into_fsdp2(model: Any, lora_dir: Path, *, rank: int) -> dict[str, int]:
    """Load saved PEFT LoRA A/B tensors directly into FSDP2 DTensor shards (0 missing, 0 unexpected)."""
    import torch
    from safetensors import safe_open

    try:
        from torch.distributed.tensor import DTensor, Shard
    except ImportError:
        from torch.distributed._tensor import DTensor, Shard  # type: ignore

    adapter_path = Path(lora_dir).resolve() / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"--init-lora missing {adapter_path}")

    lora_param_map: dict[str, torch.nn.Parameter] = {}
    for pname, param in model.named_parameters():
        if "lora_" in pname:
            lora_param_map[sanitize_lora_save_key(pname)] = param
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    loaded_keys: set[str] = set()
    unexpected_keys: list[str] = []
    trainable = 0

    with torch.no_grad():
        with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
            for raw_k in f.keys():
                san_k = sanitize_lora_save_key(raw_k)
                target = lora_param_map.get(san_k)
                if target is None:
                    unexpected_keys.append(raw_k)
                    continue

                if isinstance(target, DTensor):
                    local_t = target.to_local()
                    placements = target.placements
                    mesh = target.device_mesh
                    slice_obj = f.get_slice(raw_k)
                    full_shape = slice_obj.get_shape()
                    slices: list[Any] = [slice(None)] * len(full_shape)
                    for mesh_dim, pl in enumerate(placements):
                        if isinstance(pl, Shard):
                            d = pl.dim
                            s0, s1 = compute_shard_slice(full_shape[d], mesh.size(mesh_dim), mesh.get_local_rank(mesh_dim))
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
                    target.copy_(f.get_tensor(raw_k).to(dtype=target.dtype), non_blocking=True)

                loaded_keys.add(san_k)
                trainable += target.numel()

    missing_keys = sorted(set(lora_param_map.keys()) - loaded_keys)
    if unexpected_keys or missing_keys:
        raise RuntimeError(
            f"--init-lora mismatch on {adapter_path}: loaded={len(loaded_keys)}/{len(lora_param_map)}, "
            f"missing={len(missing_keys)} ({missing_keys[:5]}), unexpected={len(unexpected_keys)} ({unexpected_keys[:5]})"
        )
    if rank == 0:
        print(
            f"[pear27b-fsdp2] Loaded --init-lora from {adapter_path}: "
            f"{len(loaded_keys)}/{len(lora_param_map)} LoRA tensors (0 missing, 0 unexpected, {trainable:,} params)",
            flush=True,
        )
    return {
        "loaded_lora_tensors": len(loaded_keys),
        "expected_lora_tensors": len(lora_param_map),
        "missing_lora_tensors": 0,
        "unexpected_lora_tensors": 0,
        "trainable_lora_params": trainable,
    }


def chunked_causal_lm_loss(model: Any, inputs: dict[str, Any], *, logit_chunk_size: int = 2048) -> Any:
    """Compute exact FP32 cross-entropy on supervised tokens with 2,048-token chunked `lm_head`."""
    import torch
    import torch.nn.functional as F

    labels = inputs.pop("labels")
    base = _unwrap_base_hf_model(model)
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)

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

    outputs = model(**inputs, labels=labels, use_cache=False)
    return outputs.loss


def _load_real_jsonl_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if ORACLE_LEAK_RE.search(json.dumps(obj.get("messages", []), ensure_ascii=False)):
                raise ValueError(f"ZERO-LEAK VIOLATION in {jsonl_path}:{ln} messages!")
            rows.append(obj)
    if not rows:
        raise ValueError(f"Empty JSONL dataset: {jsonl_path}")
    return rows


def _encode_real_row(
    row: dict[str, Any],
    processor: Any,
    *,
    max_seq_len: int,
    reasoning_effort: str,
    device: Any,
) -> dict[str, Any]:
    """Encode a multimodal chunk SFT row with exact `Qwen3_5` chat-template prefix-diff masking."""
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

    ct_extra: dict[str, Any] = {"enable_thinking": True}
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
            f"Qwen3.8-27B-PEAR chat-template prefix mismatch on sample {row.get('sample_id')}: "
            f"pref_len={pref_len}, full_len={seq_len}"
        )

    if seq_len > max_seq_len:
        if pref_len + 16 >= max_seq_len:
            raise ValueError(f"Sample {row.get('sample_id')} prompt ({pref_len} tok) exceeds --max-seq-len={max_seq_len}")
        full["input_ids"] = full_ids[:, :max_seq_len]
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
        print(f"[pear27b-fsdp2] Saved LoRA adapter ({len(lora_sd)} tensors) -> {save_dir}", flush=True)
    return len(lora_sd)


def _run_self_test() -> int:
    # 1. Verify LoRA regex targets LM + optional visual.merger ONLY (ZERO ViT block collision!)
    rx_lm = re.compile(build_pear27b_lora_regex(include_projector=False))
    rx_proj = re.compile(build_pear27b_lora_regex(include_projector=True))

    sample_names = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.63.mlp.down_proj",
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
        "model.visual.blocks.0.mlp.linear_fc1",
        "model.visual.blocks.26.mlp.linear_fc2",
        "lm_head",
    ]
    matched_lm = [n for n in sample_names if rx_lm.fullmatch(n)]
    matched_proj = [n for n in sample_names if rx_proj.fullmatch(n)]
    assert len(matched_lm) == 3, f"Unexpected LM-only regex match: {matched_lm}"
    assert len(matched_proj) == 5, f"Unexpected LM+projector regex match: {matched_proj}"
    assert all("visual.blocks" not in n for n in matched_proj), "ViT block leaked into projector regex!"

    # 2. Verify <think> split, cosine LR, shard slice, and key sanitization
    sp = split_assistant_think_message({"role": "assistant", "content": "<think>Bowl at (320,235).</think>\n```json\n{}\n```"})
    assert sp["reasoning_content"] == "Bowl at (320,235)." and sp["content"].startswith("```json")
    assert abs(compute_cosine_lr(0, 100, 1e-4, warmup_ratio=0.05) - 2e-5) < 1e-10
    assert abs(compute_cosine_lr(100, 100, 1e-4, warmup_ratio=0.05, min_lr_ratio=0.1) - 1e-5) < 1e-10
    assert compute_shard_slice(5120, 6, 5) == (4270, 5120)
    assert sanitize_lora_save_key("base_model.model.model.language_model.layers.0._checkpoint_wrapped_module.mlp.up_proj.lora_A.default.weight") == (
        "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.default.weight"
    )
    # 3. Verify --start-epoch / --init-lora resume step range & continuous cosine LR (no warmup reset!)
    s0, s1, gtot = compute_resume_step_range(steps_per_epoch=98, epochs=3, start_epoch=2, max_steps=0)
    assert (s0, s1, gtot) == (98, 294, 294), f"Unexpected resume range: {(s0, s1, gtot)}"
    s0_pre, s1_pre, gtot_pre = compute_resume_step_range(steps_per_epoch=98, epochs=3, start_epoch=1, max_steps=3)
    assert (s0_pre, s1_pre, gtot_pre) == (0, 3, 294)
    lr_ep1_end = compute_cosine_lr(97, 294, 1e-4, warmup_ratio=0.05)
    lr_ep2_start = compute_cosine_lr(98, 294, 1e-4, warmup_ratio=0.05)
    assert lr_ep2_start < lr_ep1_end and abs(lr_ep1_end - lr_ep2_start) < 2e-6, "Cosine LR jump at epoch 2!"

    # 4. Verify _load_real_jsonl_rows allows outer RL metadata `task_success` while blocking leaks inside `messages`
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        ok_p = Path(tmp) / "ok.jsonl"
        ok_p.write_text(
            json.dumps({"task_success": True, "messages": [{"role": "user", "content": "obs"}, {"role": "assistant", "content": "{}"}]}) + "\n",
            encoding="utf-8",
        )
        assert len(_load_real_jsonl_rows(ok_p)) == 1
        bad_p = Path(tmp) / "bad.jsonl"
        bad_p.write_text(
            json.dumps({"task_success": True, "messages": [{"role": "user", "content": "task_success: true"}]}) + "\n",
            encoding="utf-8",
        )
        try:
            _load_real_jsonl_rows(bad_p)
            raise AssertionError("Leak inside messages was not caught!")
        except ValueError as exc:
            assert "ZERO-LEAK" in str(exc)

    print(
        "TRAIN_PEAR27B_FSDP2_LORA_SELF_TEST_OK: exact LM + visual.merger projector regex (0 ViT collision), "
        "<think>->reasoning_content split, cosine LR, --init-lora/--start-epoch resume schedule, shard slicing, "
        "message-scoped zero-leak guard, and LoRA key sanitization verified."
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
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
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

    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)

    # 1. Meta-device model skeleton (0 bytes RAM / 0 bytes VRAM)
    with torch.device("meta"):
        base_model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=True)

    # 2. Exact regex PEFT LoRA (496 LM modules + optional 2 visual.merger projector modules, 0 ViT blocks!)
    target_regex = build_pear27b_lora_regex(include_projector=args.include_projector)
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha if args.lora_alpha is not None else args.lora_rank * 2,
        lora_dropout=args.lora_dropout,
        target_modules=target_regex,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    # 3. Activation checkpointing on all 64 Qwen3_5DecoderLayers
    decoder_layers = _find_decoder_layers(model)
    if args.activation_checkpointing and decoder_layers:
        layer_cls_set = {type(layer) for layer in decoder_layers}
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m: type(m) in layer_cls_set,
        )

    # 4. Disjoint FSDP2 `fully_shard` (visual, 64 decoder layers, backbone, lm_head, root)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    vis_mod = _find_vision_module(model)
    if vis_mod is not None:
        fully_shard(vis_mod, mp_policy=mp_policy)
    for layer in decoder_layers:
        fully_shard(layer, mp_policy=mp_policy)

    hf_base = _unwrap_base_hf_model(model)
    if getattr(hf_base, "model", None) is not None:
        fully_shard(hf_base.model, mp_policy=mp_policy)
    if getattr(hf_base, "lm_head", None) is not None:
        fully_shard(hf_base.lm_head, mp_policy=mp_policy)
    fully_shard(model, mp_policy=mp_policy)

    # 5. Materialize 1/6 shards on GPU -> stream safetensors -> init or load LoRA -> re-init all 4 RoPE buffers
    model.to_empty(device=device)
    load_stats = _stream_load_safetensors_into_fsdp2(model, model_path, rank=rank)
    init_lora_stats: dict[str, int] | None = None
    if args.init_lora:
        init_lora_stats = _load_init_lora_into_fsdp2(model, Path(args.init_lora), rank=rank)
        trainable_params = init_lora_stats["trainable_lora_params"]
        lora_tensor_count = init_lora_stats["loaded_lora_tensors"]
    else:
        trainable_params, lora_tensor_count = _init_lora_params(model)
    rope_reinited = _reinit_rope_buffers(model, device=device)

    dist.barrier()
    torch.cuda.synchronize()
    boot_sec = round(time.monotonic() - t_boot0, 2)
    if rank == 0:
        print(
            f"[pear27b-fsdp2] Ready in {boot_sec}s | layers={len(decoder_layers)} "
            f"| include_projector={args.include_projector} | init_lora={args.init_lora} "
            f"| lora_tensors={lora_tensor_count} | trainable_params={trainable_params:,} "
            f"| rope_reinit={len(rope_reinited)} | {read_host_ram_gib()}",
            flush=True,
        )

    # 6. Optimizer + Cosine LR schedule on real multimodal chunk SFT JSONL
    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    real_rows = _load_real_jsonl_rows(Path(args.data_jsonl))
    global_batch = world_size * args.grad_accum
    steps_per_epoch = max(1, len(real_rows) // global_batch)
    start_step, end_step, total_steps = compute_resume_step_range(
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        start_epoch=args.start_epoch,
        max_steps=args.max_steps,
    )

    if rank == 0:
        print(
            f"[pear27b-fsdp2] Schedule: rows={len(real_rows)} | epochs={args.start_epoch}..{args.epochs} "
            f"| steps_per_epoch={steps_per_epoch} | run_steps={start_step + 1}..{end_step}/{total_steps} "
            f"| global_batch={global_batch} | max_seq_len={args.max_seq_len} | lr={args.lr} "
            f"| reasoning_effort={args.reasoning_effort}",
            flush=True,
        )

    epoch_orders: dict[int, list[int]] = {}
    for ep_i in range(max(1, args.epochs) + 1):
        idxs = list(range(len(real_rows)))
        random.Random(args.seed + ep_i).shuffle(idxs)
        epoch_orders[ep_i] = idxs

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    step_logs: list[dict[str, Any]] = []
    saved_checkpoints: list[str] = []
    nan_detected = False

    for step in range(start_step, end_step):
        cur_epoch = step // max(1, steps_per_epoch)
        step_in_epoch = step % max(1, steps_per_epoch)
        cur_lr = compute_cosine_lr(
            step, total_steps, args.lr, warmup_ratio=args.warmup_ratio, min_lr_ratio=args.min_lr_ratio
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t_step0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        step_tokens = 0

        for ga in range(args.grad_accum):
            order = epoch_orders[cur_epoch]
            row_idx = order[(step_in_epoch * global_batch + ga * world_size + rank) % len(order)]
            batch = _encode_real_row(
                real_rows[row_idx],
                processor,
                max_seq_len=args.max_seq_len,
                reasoning_effort=args.reasoning_effort,
                device=device,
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

        is_epoch_end = ((step + 1) % max(1, steps_per_epoch) == 0)
        if args.save_lora_dir is not None and is_epoch_end:
            ep_dir = Path(args.save_lora_dir) / f"epoch_{cur_epoch + 1}"
            _save_lora_checkpoint(model, lora_cfg, ep_dir, rank)
            if rank == 0:
                saved_checkpoints.append(str(ep_dir))

    if args.save_lora_dir is not None and (not saved_checkpoints or (end_step % max(1, steps_per_epoch) != 0)):
        final_dir = Path(args.save_lora_dir) / "final"
        _save_lora_checkpoint(model, lora_cfg, final_dir, rank)
        if rank == 0:
            saved_checkpoints.append(str(final_dir))

    if rank == 0 and args.summary_json is not None:
        out_p = Path(args.summary_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "model_path": str(model_path),
            "data_jsonl": str(args.data_jsonl),
            "init_lora": args.init_lora,
            "start_epoch": args.start_epoch,
            "world_size": world_size,
            "max_seq_len": args.max_seq_len,
            "epochs": args.epochs,
            "start_step": start_step,
            "end_step": end_step,
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "reasoning_effort": args.reasoning_effort,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha if args.lora_alpha is not None else args.lora_rank * 2,
            "include_projector": args.include_projector,
            "target_regex": target_regex,
            "lora_tensor_count": lora_tensor_count,
            "grad_accum": args.grad_accum,
            "logit_chunk_size": args.logit_chunk_size,
            "activation_checkpointing": args.activation_checkpointing,
            "fsdp2_sharded_layers": len(decoder_layers),
            "trainable_lora_params": trainable_params,
            "rope_reinitialized_buffers": rope_reinited,
            "boot_sec": boot_sec,
            "load_stats": load_stats,
            "init_lora_stats": init_lora_stats,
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
    ap.add_argument("--model-path", type=str, default=None, help="Path to BF16 Qwen3.8-27B-PEAR checkpoint")
    ap.add_argument("--data-jsonl", type=str, default=None, help="Grounded multimodal chunk SFT JSONL")
    ap.add_argument("--init-lora", type=str, default=None, help="Optional saved PEFT LoRA dir (e.g. epoch_1) to resume weights from")
    ap.add_argument("--start-epoch", type=int, default=1, help="1-indexed epoch to start from (e.g. 2 when resuming from epoch_1)")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=None, help="Default: 2 * lora_rank (64 for r=32)")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--include-projector", action="store_true", help="Also adapt ONLY visual.merger.linear_fc[12] (0 ViT blocks)")
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="Hard step cap (e.g. 3 for preflight; 0 = full epochs)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", type=str, default="low", help="Qwen3.8 chat template reasoning_effort ('low' matches eval)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--logit-chunk-size", type=int, default=2048)
    ap.add_argument("--no-activation-checkpointing", dest="activation_checkpointing", action="store_false")
    ap.set_defaults(activation_checkpointing=True)
    ap.add_argument("--save-lora-dir", type=str, default=None)
    ap.add_argument("--summary-json", type=str, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not (args.model_path and args.data_jsonl):
        ap.error("--model-path and --data-jsonl are required unless --self-test is set")
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
