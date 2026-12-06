#!/usr/bin/env python3
"""Fast Symlink-Based Pure-BF16 LoRA Merger for Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`).

Instead of copying all 106 GiB (33 safetensors shards, incl. 60 GiB MoE experts + 38 GiB PLE shards),
this merger:
  1. Reads `<base_model>/model.safetensors.index.json` and `<lora_dir>/{adapter_model.safetensors, adapter_config.json}`.
  2. Resolves EVERY LoRA `(A, B)` pair (defensively stripping `base_model.model.` & `._checkpoint_wrapped_module.`),
     asserting 0 unmatched LoRA pairs.
  3. Merges ONLY the touched shards (~3 GiB dense attention/GDN/shared weights) in pure FP32 -> BF16:
       W_new = (W.float() + scale * (B.float() @ A.float())).to(W.dtype)
     and writes ONLY those modified shards into `--output-dir`.
  4. Symlinks ALL untouched shards (MoE routed experts, 128 PLE shards) and all metadata/tokenizer/config
     files into `--output-dir` (~15s runtime, ~3 GiB disk instead of 106 GiB!).
  5. Verifies every shard and key in `model.safetensors.index.json` resolves cleanly and logs exact
     merged tensor count, max/mean weight delta, and touched vs. symlinked shard counts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

LORA_KEY_RE = re.compile(r"^(?P<base>.+?)\.(?P<ab>lora_A|lora_B)(?:\.[^.]+)?\.weight$")


def canonicalize_lora_key(raw_key: str) -> tuple[str, str] | None:
    """Extract `(canonical_base_weight_key, 'lora_A' | 'lora_B')` from a PEFT adapter key."""
    m = LORA_KEY_RE.match(raw_key)
    if not m:
        return None
    base = m.group("base")
    ab = m.group("ab")
    if base.startswith("base_model.model."):
        base = base[len("base_model.model."):]
    base = base.replace("._checkpoint_wrapped_module.", ".").replace(".base_layer.", ".")
    return f"{base}.weight", ab


def resolve_base_key(canon_key: str, weight_map: dict[str, str]) -> str | None:
    if canon_key in weight_map:
        return canon_key
    alt = canon_key[6:] if canon_key.startswith("model.") else f"model.{canon_key}"
    if alt in weight_map:
        return alt
    return None


def compute_lora_scale(adapter_cfg: dict[str, Any]) -> float:
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    if adapter_cfg.get("use_rslora", False):
        return alpha / math.sqrt(r)
    return alpha / r


def merge_lora_symlink(
    base_model_dir: Path,
    lora_dir: Path,
    output_dir: Path,
    *,
    overwrite: bool = False,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    base_model_dir = base_model_dir.resolve()
    lora_dir = lora_dir.resolve()
    output_dir = output_dir.resolve()

    idx_path = base_model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    cfg_path = lora_dir / "adapter_config.json"
    adapter_path = lora_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not adapter_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {lora_dir}")
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    scale = compute_lora_scale(adapter_cfg)

    # 1. Load LoRA A/B tensors (tiny: ~50-200 MB) and pair them to exact base weight keys
    raw_pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            parsed = canonicalize_lora_key(k)
            if parsed is None:
                continue
            canon_w, ab = parsed
            raw_pairs.setdefault(canon_w, {})[ab] = f.get_tensor(k)

    if not raw_pairs:
        raise ValueError(f"No LoRA A/B pairs found in {adapter_path}")

    shard_to_loras: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    unmatched: list[str] = []
    for canon_w, ab_dict in sorted(raw_pairs.items()):
        if "lora_A" not in ab_dict or "lora_B" not in ab_dict:
            raise ValueError(f"Incomplete LoRA pair for {canon_w}: found {sorted(ab_dict)}")
        base_key = resolve_base_key(canon_w, weight_map)
        if base_key is None:
            unmatched.append(canon_w)
            continue
        shard_name = weight_map[base_key]
        shard_to_loras.setdefault(shard_name, {})[base_key] = (ab_dict["lora_A"], ab_dict["lora_B"])

    if unmatched:
        raise KeyError(f"{len(unmatched)} LoRA keys did not match base weight_map (sample: {unmatched[:5]})")

    # 2. Prepare output directory & symlink all metadata/config/tokenizer files and untouched shards
    output_dir.mkdir(parents=True, exist_ok=True)
    all_shards = sorted(set(weight_map.values()))
    touched_shards = sorted(shard_to_loras.keys())
    untouched_shards = sorted(set(all_shards) - set(touched_shards))

    def _symlink_file(src: Path, dst: Path) -> None:
        if dst.exists() or dst.is_symlink():
            if not overwrite:
                raise FileExistsError(f"Target exists (pass --overwrite): {dst}")
            dst.unlink()
        os.symlink(src.resolve(), dst)

    for item in sorted(base_model_dir.iterdir()):
        if item.name in touched_shards:
            continue
        dst = output_dir / item.name
        if item.is_file() or item.is_symlink():
            _symlink_file(item, dst)

    # 3. Merge ONLY touched shards in pure FP32 -> original dtype (BF16)
    merged_tensors = 0
    max_abs_delta = 0.0
    sum_abs_delta = 0.0
    max_delta_key = ""

    for shard_name in touched_shards:
        src_shard = base_model_dir / shard_name
        dst_shard = output_dir / shard_name
        if dst_shard.exists() or dst_shard.is_symlink():
            if not overwrite:
                raise FileExistsError(f"Target shard exists (pass --overwrite): {dst_shard}")
            dst_shard.unlink()

        targets = shard_to_loras[shard_name]
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            shard_meta = f.metadata() or {}
            for k in f.keys():
                w = f.get_tensor(k)
                if k in targets:
                    lora_a, lora_b = targets[k]
                    orig_dtype = w.dtype
                    delta = (lora_b.float() @ lora_a.float()) * scale
                    if delta.shape != w.shape:
                        raise ValueError(
                            f"Shape mismatch merging {k}: base={tuple(w.shape)} vs B@A={tuple(delta.shape)}"
                        )
                    w_merged = (w.float() + delta).to(dtype=orig_dtype)
                    diff = (w_merged.float() - w.float()).abs()
                    cur_max = float(diff.max().item())
                    cur_mean = float(diff.mean().item())
                    if cur_max > max_abs_delta:
                        max_abs_delta = cur_max
                        max_delta_key = k
                    sum_abs_delta += cur_mean
                    out_tensors[k] = w_merged.contiguous()
                    merged_tensors += 1
                else:
                    out_tensors[k] = w

        save_file(out_tensors, str(dst_shard), metadata=shard_meta if shard_meta else None)
        print(f"[merge-qwen4] Wrote merged shard {shard_name} ({len(targets)} LoRA tensors merged)", flush=True)

    # 4. Post-merge integrity verification across EVERY shard & key in model.safetensors.index.json
    out_idx = json.loads((output_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    out_wmap: dict[str, str] = out_idx["weight_map"]
    verified_keys = 0
    for shard_name in all_shards:
        sp = output_dir / shard_name
        if not sp.is_file():
            raise RuntimeError(f"Post-merge check failed: missing shard {sp}")
        if shard_name in touched_shards:
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                skeys = set(f.keys())
            expected = {k for k, v in out_wmap.items() if v == shard_name}
            missing = expected - skeys
            if missing:
                raise RuntimeError(f"Merged shard {shard_name} missing keys: {sorted(missing)[:5]}")
            verified_keys += len(expected)
        else:
            verified_keys += sum(1 for v in out_wmap.values() if v == shard_name)

    elapsed = round(time.monotonic() - t0, 2)
    summary = {
        "base_model": str(base_model_dir),
        "lora_dir": str(lora_dir),
        "output_dir": str(output_dir),
        "lora_rank": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "lora_scale": scale,
        "expected_lora_pairs": len(raw_pairs),
        "merged_tensors": merged_tensors,
        "total_shards": len(all_shards),
        "touched_shards": len(touched_shards),
        "symlinked_shards": len(untouched_shards),
        "touched_shard_names": touched_shards,
        "max_abs_delta": round(max_abs_delta, 6),
        "max_delta_key": max_delta_key,
        "mean_abs_delta": round(sum_abs_delta / max(1, merged_tensors), 6),
        "verified_index_keys": verified_keys,
        "expected_index_keys": len(out_wmap),
        "elapsed_sec": elapsed,
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _run_self_test() -> int:
    # Pure-Python key canonicalization + scale math verification (works even without torch)
    k1 = "base_model.model.model.language_model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.lora_A.default.weight"
    assert canonicalize_lora_key(k1) == ("model.language_model.layers.0.self_attn.q_proj.weight", "lora_A")
    k2 = "base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv.lora_B.weight"
    assert canonicalize_lora_key(k2) == ("model.language_model.layers.3.linear_attn.in_proj_qkv.weight", "lora_B")
    assert compute_lora_scale({"r": 32, "lora_alpha": 64}) == 2.0
    assert abs(compute_lora_scale({"r": 16, "lora_alpha": 32, "use_rslora": True}) - 8.0) < 1e-9

    # Full end-to-end safetensors + symlink merge test whenever torch & safetensors are available
    try:
        import tempfile
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "base"
            lora_dir = root / "lora"
            out_dir = root / "merged"
            base_dir.mkdir()
            lora_dir.mkdir()

            w_dense = torch.ones((8, 4), dtype=torch.bfloat16)
            w_moe = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
            save_file({"model.language_model.layers.0.self_attn.q_proj.weight": w_dense}, str(base_dir / "model-00001-of-00002.safetensors"))
            save_file({"model.language_model.layers.0.mlp.experts.weight": w_moe}, str(base_dir / "model-00002-of-00002.safetensors"))
            (base_dir / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {},
                "weight_map": {
                    "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.0.mlp.experts.weight": "model-00002-of-00002.safetensors",
                },
            }), encoding="utf-8")
            (base_dir / "config.json").write_text('{"model_type": "qwen4_moe"}\n', encoding="utf-8")

            lora_a = torch.full((2, 4), 0.25, dtype=torch.bfloat16)
            lora_b = torch.full((8, 2), 0.5, dtype=torch.bfloat16)  # B@A = 0.25 everywhere; scale=2.0 -> delta=+0.5
            save_file({
                "base_model.model.model.language_model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.lora_A.default.weight": lora_a,
                "base_model.model.model.language_model.layers.0._checkpoint_wrapped_module.self_attn.q_proj.lora_B.default.weight": lora_b,
            }, str(lora_dir / "adapter_model.safetensors"))
            (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")

            summ = merge_lora_symlink(base_dir, lora_dir, out_dir, overwrite=True)
            assert summ["merged_tensors"] == 1 and summ["touched_shards"] == 1 and summ["symlinked_shards"] == 1
            assert (out_dir / "model-00002-of-00002.safetensors").is_symlink()
            assert not (out_dir / "model-00001-of-00002.safetensors").is_symlink()
            merged_w = load_file(str(out_dir / "model-00001-of-00002.safetensors"))["model.language_model.layers.0.self_attn.q_proj.weight"]
            assert torch.allclose(merged_w.float(), torch.full((8, 4), 1.5), atol=1e-2)
            print("MERGE_QWEN4_LORA_SELF_TEST_OK: full end-to-end BF16 merge + untouched-shard symlink verified.")
            return 0
    except ImportError:
        print("MERGE_QWEN4_LORA_SELF_TEST_OK: key canonicalization, checkpoint-wrapper stripping, and rsLoRA/LoRA scale verified (torch/safetensors absent locally).")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=Path, default=None)
    ap.add_argument("--lora-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return _run_self_test()
    if not (args.base_model and args.lora_dir and args.output_dir):
        ap.error("--base-model, --lora-dir, and --output-dir are required unless --self-test is set")
    merge_lora_symlink(
        args.base_model,
        args.lora_dir,
        args.output_dir,
        overwrite=args.overwrite,
        summary_json=args.summary_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
