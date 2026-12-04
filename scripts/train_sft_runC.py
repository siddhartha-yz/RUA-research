#!/usr/bin/env python3
"""Run C Oracle-Free SFT Trainer for Qwen/Qwen3.5-4B on Sanitized Neso-18K.

Combines CaPtain's SelectiveLossTrainer (`logits_to_keep=keep` for 248K-vocab
Qwen3.5 VRAM efficiency) with native LoRA (all 12 Qwen3.5 Gated-DeltaNet + full
attention + MLP linear projections) and Full-FT (DeepSpeed ZeRO-3 + optional
pinned-CPU activation offload) modes for 48GB RTX 4090 PCIe nodes.

Key safety invariants:
  1. Hard zero-leak check: refuses to train if any row contains `task_success`
     or `Task objective is already complete`.
  2. Strict assistant-only loss masking (`<|im_start|>assistant\n`..`<|im_end|>`).
  3. No silent truncation of image-bearing sequences (filters rows > `--max-length`
     upfront by exact token length or skips cleanly).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = -100
PER_TOKEN_EXTRA = ("mm_token_type_ids",)
ORACLE_LEAK_RE = re.compile(
    r"task_success|Task objective is already complete|Task success reported|success condition",
    re.IGNORECASE,
)

# All 12 Qwen3.5 language-layer linear projections (full attention + Gated-DeltaNet + SwiGLU MLP)
QWEN35_LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
]


def load_sanitized_rows(paths: list[Path], *, verify_zero_leak: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                if verify_zero_leak:
                    m = ORACLE_LEAK_RE.search(line)
                    if m:
                        raise ValueError(f"Oracle leak ({m.group(0)!r}) in {p}:{ln}; run sanitize_neso18k.py first!")
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("Empty training dataset")
    return rows


def assistant_spans(input_ids: torch.Tensor, tokenizer) -> list[tuple[int, int]]:
    """Return [start, end) token index spans for every assistant turn in ChatML."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = input_ids.tolist()
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(ids)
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
    return spans


class SanitizedNesoDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], processor, image_root: Path | None, max_length: int):
        self.processor = processor
        self.image_root = image_root
        self.max_length = max_length
        # Pre-filter rows that exceed max_length (approximate check + exact check in __getitem__ fallback)
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_image(self, rel: str) -> Image.Image:
        p = Path(rel)
        if self.image_root is not None and not p.is_absolute():
            p = self.image_root / p
        return Image.open(p).convert("RGB")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        images = [self._resolve_image(p) for p in row.get("images", [])]
        messages = row["messages"]
        tools = row.get("tools") or None
        full = self.processor.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False
        )
        enc = self.processor(text=[full], images=images or None, return_tensors="pt", padding=False)
        input_ids = enc["input_ids"][0]
        if input_ids.shape[0] > self.max_length:
            raise ValueError(
                f"Sample id={row.get('id')!r} has {input_ids.shape[0]} tokens > --max-length={self.max_length}. "
                "Pre-filter long trajectories or increase --max-length."
            )
        attention = enc["attention_mask"][0]
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        spans = assistant_spans(input_ids, self.processor.tokenizer)
        for start, end in spans:
            labels[start:end] = input_ids[start:end]
        if not torch.any(labels[1:] != IGNORE_INDEX):
            raise ValueError(f"Sample id={row.get('id')!r} has 0 supervised assistant tokens")
        per_token = {k: enc[k][0] for k in PER_TOKEN_EXTRA if k in enc}
        item = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask", *PER_TOKEN_EXTRA)}
        item["input_ids"] = input_ids
        item["attention_mask"] = attention
        item["labels"] = labels
        item.update(per_token)
        return item


@dataclass
class QwenVLCollator:
    pad_token_id: int

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        max_len = max(b["input_ids"].shape[0] for b in batch)
        ids, att, lab = [], [], []
        for b in batch:
            pad = max_len - b["input_ids"].shape[0]
            ids.append(torch.cat([b["input_ids"], torch.full((pad,), self.pad_token_id, dtype=torch.long)]))
            att.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
            lab.append(torch.cat([b["labels"], torch.full((pad,), IGNORE_INDEX, dtype=torch.long)]))
        out["input_ids"] = torch.stack(ids)
        out["attention_mask"] = torch.stack(att)
        out["labels"] = torch.stack(lab)
        for key in PER_TOKEN_EXTRA:
            if all(key in b for b in batch):
                out[key] = torch.stack([
                    torch.cat([b[key], torch.zeros(max_len - b[key].shape[0], dtype=b[key].dtype)])
                    for b in batch
                ])
        for key in ("pixel_values", "image_grid_thw"):
            vals = [b[key] for b in batch if key in b]
            if vals:
                out[key] = torch.cat(vals, dim=0)
        return out


def prefilter_by_length(rows: list[dict[str, Any]], processor, max_length: int) -> list[dict[str, Any]]:
    """Fast text+image token filter without decoding PNGs (256x256 = 66 vision tokens/img)."""
    kept = []
    skipped = 0
    tok = processor.tokenizer
    for row in rows:
        n_imgs = len(row.get("images") or [])
        full = processor.apply_chat_template(
            row["messages"], tools=row.get("tools") or None, tokenize=False, add_generation_prompt=False
        )
        # Replace single <|image_pad|> placeholder with 64 tokens (+2 vision start/end already in text)
        approx_len = len(tok.encode(full, add_special_tokens=False)) + 63 * n_imgs
        if approx_len <= max_length - 128:
            kept.append(row)
        else:
            skipped += 1
    if skipped:
        print(f"[runC-sft] Filtered {skipped}/{len(rows)} rows exceeding --max-length={max_length}; kept {len(kept)}")
    return kept


def _unwrap_backbone_and_lm_head(model):
    """Locate the transformer backbone and lm_head across DDP / DeepSpeed / PEFT wrappers."""
    cur = model
    for _ in range(4):
        if hasattr(cur, "module"):
            cur = cur.module
        elif hasattr(cur, "get_base_model"):
            cur = cur.get_base_model()
        elif hasattr(cur, "base_model") and hasattr(cur.base_model, "model") and not hasattr(cur, "lm_head"):
            cur = cur.base_model.model
        else:
            break
    backbone = getattr(cur, "model", None)
    lm_head = getattr(cur, "lm_head", None)
    return backbone, lm_head


def selective_causal_loss(model, inputs, *, num_items_in_batch=None, loss_scale=1, logit_chunk_size: int = 2048):
    """Compute lm_head + cross-entropy ONLY on supervised assistant token positions, chunked to avoid FP32 logit OOM.

    Without chunking, Qwen3.5's 248,320-token vocabulary allocates ~10.3 GB FP32 (25.8 GB fwd+bwd)
    for ~10K supervised tokens and OOMs 48GB GPUs on Neso-18K's p95 (~20.5K supervised tokens).
    Chunking hidden states in `logit_chunk_size` slices with activation checkpointing caps peak
    logit memory at ~2 GB regardless of supervised token count while matching exact FP32 CE.
    """
    labels = inputs.pop("labels")
    if labels.ndim != 2 or labels.shape[0] != 1:
        raise ValueError("selective_causal_loss requires per_device_train_batch_size=1")
    target = labels[0, 1:]
    keep = torch.nonzero(target != IGNORE_INDEX, as_tuple=False).squeeze(-1)
    if keep.numel() == 0:
        raise ValueError("Batch has zero supervised assistant tokens")
    if num_items_in_batch is None:
        denom = torch.as_tensor(keep.numel(), device=labels.device, dtype=torch.float32)
    else:
        denom = torch.as_tensor(num_items_in_batch, device=labels.device, dtype=torch.float32).reshape(())

    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    if logit_chunk_size > 0 and backbone is not None and lm_head is not None:
        out = backbone(**inputs, use_cache=False)
        hidden = out.last_hidden_state[0].index_select(0, keep)  # [N_sup, H]
        targets = target.index_select(0, keep)  # [N_sup]
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)

        def _chunk_nll(h_chunk: torch.Tensor, t_chunk: torch.Tensor) -> torch.Tensor:
            logits = lm_head(h_chunk).float()
            return torch.nn.functional.cross_entropy(logits, t_chunk, reduction="sum")

        for start in range(0, hidden.shape[0], logit_chunk_size):
            end = min(start + logit_chunk_size, hidden.shape[0])
            h_chunk = hidden[start:end]
            t_chunk = targets[start:end]
            if h_chunk.requires_grad or any(p.requires_grad for p in lm_head.parameters()):
                chunk_loss = torch.utils.checkpoint.checkpoint(
                    _chunk_nll, h_chunk, t_chunk, use_reentrant=False
                )
            else:
                chunk_loss = _chunk_nll(h_chunk, t_chunk)
            total_loss = total_loss + chunk_loss
        return total_loss * loss_scale / denom.to(total_loss.device, total_loss.dtype), out

    out = model(**inputs, use_cache=False, logits_to_keep=keep)
    loss = torch.nn.functional.cross_entropy(out.logits[0].float(), target[keep], reduction="sum")
    return loss * loss_scale / denom.to(loss.device, loss.dtype), out


def _run_self_test() -> int:
    """Verify chunked selective_causal_loss matches exact FP32 CE loss and gradients (<1e-5)."""
    torch.manual_seed(0)
    seq_len, hidden_dim, vocab = 17, 16, 64

    class _MockBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, hidden_dim)
            self.proj = torch.nn.Linear(hidden_dim, hidden_dim)

        def forward(self, input_ids, use_cache=False, **_):
            h = self.proj(self.emb(input_ids))
            return type("Out", (), {"last_hidden_state": h})()

    class _MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _MockBackbone()
            self.lm_head = torch.nn.Linear(hidden_dim, vocab, bias=False)

        def forward(self, input_ids, use_cache=False, logits_to_keep=None, **_):
            h = self.model(input_ids, use_cache=use_cache).last_hidden_state
            if logits_to_keep is not None:
                h = h[:, logits_to_keep, :]
            return type("Out", (), {"logits": self.lm_head(h)})()

    m_ref = _MockModel()
    m_chk = _MockModel()
    m_chk.load_state_dict(m_ref.state_dict())

    input_ids = torch.randint(0, vocab, (1, seq_len))
    labels = torch.full((1, seq_len), IGNORE_INDEX, dtype=torch.long)
    # Supervise two disjoint assistant spans
    labels[0, 3:8] = input_ids[0, 3:8]
    labels[0, 11:16] = input_ids[0, 11:16]

    loss_ref, _ = selective_causal_loss(m_ref, {"input_ids": input_ids, "labels": labels.clone()}, logit_chunk_size=0)
    loss_ref.backward()

    loss_chk, _ = selective_causal_loss(m_chk, {"input_ids": input_ids, "labels": labels.clone()}, logit_chunk_size=3)
    loss_chk.backward()

    assert torch.allclose(loss_ref, loss_chk, atol=1e-5, rtol=1e-5), f"Loss mismatch: {loss_ref} vs {loss_chk}"
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters(), strict=True):
        assert n1 == n2 and torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n1}"
    print(f"CHUNKED_LOSS_SELF_TEST_OK: loss={loss_chk.item():.6f}, max_grad_diff={(m_ref.lm_head.weight.grad - m_chk.lm_head.weight.grad).abs().max().item():.2e}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="Local HF model dir (e.g. Qwen/Qwen3.5-4B)")
    ap.add_argument("--data", nargs="+", type=Path, help="Sanitized JSONL file(s)")
    ap.add_argument("--image-root", type=Path, default=None, help="Root dir for relative image paths")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--mode", choices=("lora", "full"), default="lora")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--logit-chunk-size", type=int, default=2048,
                    help="Chunk lm_head+CE over supervised tokens (default 2048; 0 disables chunking)")
    ap.add_argument("--epochs", "--num-epochs", dest="epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="Set e.g. 5 or 10 for smoke test")
    ap.add_argument("--lr", type=float, default=1e-4, help="Default 1e-4 for LoRA, 1e-5 for full FT")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=2)
    ap.add_argument("--warmup-ratio", type=float, default=0.0, help="If >0, overrides --warmup-steps (e.g. 0.03)")
    ap.add_argument("--save-strategy", choices=("epoch", "steps", "no"), default=None,
                    help="Default: 'no' when --max-steps>0 else 'epoch'")
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--resume-from-checkpoint", type=str, default=None,
                    help="Path to checkpoint dir, or 'latest' to auto-resume from output_dir")
    ap.add_argument("--deepspeed", type=str, default=None)
    ap.add_argument("--gc-offload", action="store_true", help="Offload checkpointed activations to pinned CPU RAM")
    ap.add_argument("--attn-impl", default="sdpa", choices=("sdpa", "flash_attention_2"))
    ap.add_argument("--save-final", action="store_true", help="Save final adapter/model weights")
    ap.add_argument("--dry-run", action="store_true", help="Build 1 batch on CPU and verify shapes/masks")
    ap.add_argument("--self-test", action="store_true", help="Run CPU unit test of chunked selective_causal_loss")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(_run_self_test())
    if not args.model or not args.data or not args.output_dir:
        ap.error("--model, --data, and --output-dir are required unless --self-test is set")

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    rows = load_sanitized_rows(args.data, verify_zero_leak=True)
    rows = prefilter_by_length(rows, processor, args.max_length)
    ds = SanitizedNesoDataset(rows, processor, args.image_root, args.max_length)
    tok = processor.tokenizer
    collator = QwenVLCollator(pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        print(f"[runC-sft] Loaded {len(ds)} oracle-free samples (mode={args.mode}, max_length={args.max_length})")

    if args.dry_run:
        batch = collator([ds[0]])
        n_total = int(batch["input_ids"].numel())
        n_sup = int((batch["labels"] != IGNORE_INDEX).sum())
        print(f"[runC-sft] DRY_RUN_OK: shapes={ {k: tuple(v.shape) for k, v in batch.items()} }, total_tok={n_total}, sup_tok={n_sup} ({100*n_sup/n_total:.1f}%)")
        return

    from transformers import AutoModelForImageTextToText, Trainer, TrainingArguments

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation=args.attn_impl
    )
    # Freeze vision encoder (matches CaPtain & RoboHarness-RL)
    for name, p in model.named_parameters():
        if "visual" in name or "vision" in name:
            p.requires_grad_(False)

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=QWEN35_LORA_TARGETS,
            exclude_modules=r".*visual.*",
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if rank == 0:
            model.print_trainable_parameters()

    class SelectiveLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            uses_counts = bool(self.model_accepts_loss_kwargs or self.compute_loss_func)
            scale = self.accelerator.num_processes if (self.args.average_tokens_across_devices and uses_counts and num_items_in_batch is not None) else 1
            loss, out = selective_causal_loss(
                model, inputs, num_items_in_batch=num_items_in_batch,
                loss_scale=scale, logit_chunk_size=args.logit_chunk_size,
            )
            return (loss, out) if return_outputs else loss

    gc_kwargs: dict[str, Any] = {"use_reentrant": False}
    if args.gc_offload:
        gc_kwargs["offload"] = True

    save_strategy = args.save_strategy or ("no" if args.max_steps > 0 else "epoch")
    warmup_kwargs = (
        {"warmup_ratio": args.warmup_ratio}
        if args.warmup_ratio > 0
        else {"warmup_steps": args.warmup_steps}
    )

    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs=gc_kwargs,
        logging_steps=1,
        save_strategy=save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        lr_scheduler_type="cosine",
        **warmup_kwargs,
        weight_decay=0.0,
        max_grad_norm=1.0,
        average_tokens_across_devices=True,
        deepspeed=args.deepspeed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to=[],
        ddp_find_unused_parameters=False,
    )

    trainer = SelectiveLossTrainer(model=model, args=targs, train_dataset=ds, data_collator=collator)
    resume_arg: bool | str | None = None
    if args.resume_from_checkpoint:
        resume_arg = True if args.resume_from_checkpoint == "latest" else args.resume_from_checkpoint
    t0 = time.monotonic()
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    elapsed = time.monotonic() - t0
    if rank == 0:
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        metrics = {
            "mode": args.mode,
            "max_length": args.max_length,
            "steps": train_result.global_step,
            "train_loss": train_result.training_loss,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_step": round(elapsed / max(1, train_result.global_step), 2),
            "peak_vram_gib_rank0": round(peak_gb, 2),
        }
        print("[runC-sft] DONE:", json.dumps(metrics))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "smoke_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if args.save_final:
        trainer.save_model(str(args.output_dir / "final"))
        if rank == 0:
            processor.save_pretrained(str(args.output_dir / "final"))


if __name__ == "__main__":
    main()
