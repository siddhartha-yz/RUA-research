# Phase 4 Forensic Audit: `Neso-18K` Oracle Contamination & Run C Backbone Selection

*Audited December 4, 2026 via stratified column-projected Parquet inspection (`N = 1,833` trajectories across 20/191 shards = 10.0% of `molinx-ai/Neso-18K`) and source-level review of `waltstephen/CaPtain`, `aim-uofa/RoboHarness-RL`, `mit-han-lab/pear`, and `THUDM/slime@b2182cc5`.*

---

## 1. `molinx-ai/Neso-18K` Size, Token-Length & Image-Count Audit

- **Dataset footprint:** **45.23 GB** across **191 Parquet shards** (`18,249` trajectories total: `16,954` full tasks, `609` picking subtasks, `686` placing subtasks). Per shard (~240 MB, ~96 rows): `images.bytes` = **253.1 MB (99.5%)**, `messages` = **1.13 MB (0.45%)**, `id` = **0.001 MB**. All RGB observations are **256×256 PNG** (`patch_size=16, merge_size=2` → **64 `<|image_pad|>` + 2 vision boundary = 66 tokens/image** under `Qwen3VLProcessor`).
- **Stratified sample (`N = 1,833`, shards `0, 10, 20, ..., 190`):** `1,677` full tasks (`91.5%`), `73` picking subtasks (`4.0%`), `83` placing subtasks (`4.5%`). Exact Qwen3.5 BPE (`tokenizer.json`) + `66 tok/img` + `650` tool-schema tokens:

| Metric | Mean | p50 | p90 | p95 | p99 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total sequence tokens** | 17,743 | **14,295** | **31,597** | **38,044** | **47,376** | 59,877 |
| **Supervised (assistant) tokens** | 6,505 | 4,274 | 14,618 | 20,560 | 28,899 | 40,806 |
| **Assistant turns** | 20.8 | 17 | 38 | 46 | 63 | 88 |
| **Robot action calls** | 18.8 | 15 | 36 | 44 | 61 | 86 |
| **Images per trajectory** | 38.8 | 30 | 74 | 90 | 123 | 174 |

- **Context-budget coverage:**
  - `≤ 16K` tokens: **59.30%** (`1,087 / 1,833`)
  - `≤ 24K` tokens: **80.85%** (`1,482 / 1,833`)
  - `≤ 32K` tokens: **91.38%** (`1,675 / 1,833`)
  - `≤ 48K` tokens: **99.67%** (`1,827 / 1,833`)
  - `≤ 64K` tokens: **100.00%** (`1,833 / 1,833`)
- **Formatting bug found:** **100.00% (`1,833 / 1,833`)** of rows embed a literal trailing `<|im_end|>` inside the final assistant `content` string, which must be stripped before `apply_chat_template` to avoid duplicate `<|im_end|><|im_end|>`.

---

## 2. Oracle Contamination Forensic Breakdown (`N = 1,833`)

| Contamination Dimension | Count / Denominator | Rate |
| --- | ---: | ---: |
| **(a) Tool response contains `"task_success"`** | 1,833 / 1,833 | **100.00%** |
| ↳ Tool response hits `"task_success": true` | 1,833 / 1,833 | **100.00%** |
| ↳ Tool response contains `RuntimeError: Task objective is already complete` | 693 / 1,833 | **37.81%** |
| **(b) Assistant ANY turn mentions oracle (`task_success` / `success condition` / etc.)** | 1,833 / 1,833 | **100.00%** |
| ↳ In `reasoning_content` | 1,832 / 1,833 | **99.95%** |
| ↳ In visible `content` | 1,776 / 1,833 | **96.89%** |
| ↳ In **FINAL** assistant turn | 1,824 / 1,833 | **99.51%** |
| ↳ **Mid-episode** (BEFORE first `task_success=true`, i.e., `task_success=false` retry) | 724 / 1,833 | **39.50%** |
| ↳ Penultimate turn ONLY (after `task_success=true`, before blocked `set_gripper`) | 572 / 1,833 | **31.21%** |
| ↳ Zero oracle mention prior to first `task_success=true` | 1,109 / 1,833 | **60.50%** |
| **(c) Pre-release touchdown freeze (ALL trajectories)** | 1,540 / 1,833 | **84.02%** |
| ↳ Full-task trajectories ending WITHOUT unblocked `set_gripper(open)` (`grip < 0.05m`) | 1,511 / 1,677 | **90.10%** |
| ↳ Full-task trajectories ending WITH blocked `already complete` OR unreleased gripper | 1,512 / 1,677 | **90.16%** |
| ↳ Blocked final action is `mcp__robot.set_gripper(open)` | 689 / 693 | **99.42%** |
| ↳ Full-task trajectories ending WITH clean unblocked `set_gripper(open)` | 122 / 1,677 | **7.27%** |

### Key Diagnostic Implication for Run C
1. **Strict filtering (`--mode strict-filter`) yields `0 / 1,833` (`0.00%`)** — you *cannot* build an oracle-free SFT set by merely filtering `Neso-18K`, because **100%** of trajectories were distilled from an oracle-dependent `Neso-27B` teacher.
2. **90.16% of full-task `Neso-18K` trajectories exhibit a pre-release touchdown freeze** (the teacher learned to reward-hack LIBERO's `On(bowl, plate)` predicate while still holding the bowl, explicitly reasoning *"I could open the gripper to release it, but since task_success is already true, any further action will error"*).
3. **`scripts/sanitize_neso18k.py` yields (`N = 1,833`, verified 0 grep leaks across all 3,059 emitted rows):**
   - `--mode strict-filter`: `0 / 1,833` (`0.00%`)
   - `--mode rewrite-clean` (all): `1,833 / 1,833` (`100.0%`; strips `33,735` `task_success` fields, prunes `693` blocked turns, scrubs `9,008` oracle sentences)
   - `--mode rewrite-clean --drop-mid-oracle` (**recommended for Run C Stage-1 SFT**): `1,108 / 1,833` (`60.45%`, ~11,030 full-dataset rows — zero mid-episode `task_success=false` reasoning drift!)
   - `--mode rewrite-clean --drop-mid-oracle --require-release`: `118 / 1,833` (`6.44%`, ~1,175 full-dataset rows — highest physical-release purity, ideal for up-weighting or late annealing).

---

## 3. Source-Level Backbone Audit for Run C (`Qwen3.5-4B` on 6–8× 48GB RTX 4090 PCIe)

### 3.1 Stage-1 Oracle-Free SFT Trainer Comparison

| Candidate | Qwen3.5 (`qwen3_5`) + `transformers 5.12.1` | 248K-Vocab 32K–64K VRAM Safety (48GB 4090) | Integration Friction on `compute-node` | Verdict |
| --- | --- | --- | --- | --- |
| **`scripts/train_sft_runC.py` (CaPtain `SelectiveLossTrainer` + LoRA/ZeRO-2 & Full-FT/ZeRO-3)** | **Native** (adapted directly from `CaPtain/sft/train/train_sft.py`, built for `Qwen3.5-4B`) | **Best** (`logits_to_keep=keep` eliminates ~16 GB bf16 + 32 GB fp32 full-vocab logit spike; fits 32K–64K on 48GB with `--gc-offload`) | **Lowest** — only needs `peft`, `accelerate`, `deepspeed` added to `neso312` (+ optional `flash-linear-attention`, `causal-conv1d` for 3–5× DeltaNet speedup) | **RECOMMENDED** |
| `ms-swift` / `LLaMA-Factory` | Supported (`transformers>=5.2`) | Risky at 32K–64K without custom `logits_to_keep` + custom Codex tool-call + `reasoning_content` + multi-image alignment | Medium-High (dataset schema adapter + extra dependency pins that conflict with `torch 2.13` / `transformers 5.12.1`) | Backup only |
| `third_party/slime@b2182cc5` | `hf_to_megatron/qwen3_5.py` exists | Requires **Megatron-LM** (`megatron-core` + `transformer-engine`, NO FSDP backend in `slime/backends/`) | **Very High** (heavy Megatron conversion & compilation on PCIe 4090s) | Reject |

### 3.2 Stage-2 Oracle-Free Multi-Turn RL Backbone Comparison (Neso 6-Tool MCP LIBERO)

| Candidate | Architecture & Qwen3.5 Support | Compatibility with Neso 6-Tool MCP Harness | 6× 48GB 4090 PCIe Feasibility | Verdict |
| --- | --- | --- | --- | --- |
| **`aim-uofa/RoboHarness-RL` (`veRL@8718ca30` + `roboharness_rl.patch`)** | **Native `Qwen3_5` patch** (`verl/models/transformers/qwen3_5.py` with response-position-only logprobs!) + **FSDP2 LoRA GRPO** (`r=16, alpha=32` on all 12 Qwen3.5 projections) | **Cleanest decoupling**: Rollout is **completely decoupled** from training (`build_replay_rows` → `train_rl_replay.sh` → `merge_lora`). Keep our proven 6-GPU Neso SGLang+Codex+LIBERO-MCP rollout engine (`3.6 ep/min`), write a ~150-line adapter converting Neso's `--record-dir` / `outcome.json` to RoboHarness replay JSONs, run synchronous rounds! | **Fits 48GB cleanly**: Rollout phase uses 6 GPUs (42 GB/GPU, 3.6 ep/min → 320 eps in ~1.48h); Training phase uses 4–6 GPUs FSDP2 LoRA (~25–35 GB/GPU, ~12 min/round); merge on 1 GPU (~10s). **Zero simultaneous rollout+train VRAM contention!** | **RECOMMENDED for Stage-2 RL** |
| **`waltstephen/CaPtain/rl`** | Native `Qwen3.5-4B` FSDP2 full-FT + physics critic + vLLM NCCL refit | **Tightly coupled** to `CaPtain-Harness` (bubblewrap Python sandbox + SAM3 + Molmo2-8B perception servers + vLLM weight transfer) | **Does NOT fit 48GB** (`rl/README.md:179`: *"4 trainer GPUs run close to 80 GB"* for FSDP2 fp32 master weights + simultaneous vLLM + SAM3 + Molmo2) | **Borrow ideas only** (strict finish reward `+1 / +0.25 / -0.3`, physics-critic / post-release reward shaping) |
| **`third_party/slime@b2182cc5`** | Megatron-LM + SGLang + Ray (what MolinX used on 32× H20) | Native Neso adapter, **but** MolinX did NOT release the Neso-RL trainer loop / curriculum scheduler | High engineering & VRAM overhead on 6× 48GB PCIe 4090s (Megatron-LM + co-located SGLang) | Reject |

---

## 4. Live Run C Oracle-Free SFT Smoke Tests (`compute-node`, GPU 6 — 1× 48GB RTX 4090)

Executed on `compute-node` (`CUDA_VISIBLE_DEVICES=6`; occupied GPUs `0–5` & `7` untouched; GPU 6 cleanly freed afterward) using `Qwen/Qwen3.5-4B`, `transformers 5.12.1`, `torch 2.13.0+cu130`, `peft 0.22.0`, `accelerate 1.16.0`, `deepspeed 0.20.2`, and `flash-linear-attention 0.6.1` on sanitized shard 0 (`56/96` kept under `--mode rewrite-clean --drop-mid-oracle`, `0` regex leaks, `53` trajectories `≤32,768` tokens, `grad_accum=4`). Raw telemetry is archived in [`results/runC_smoke/`](../results/runC_smoke/).

| Smoke Run | Configuration | Steps | Loss (Step 1 → Last) | Grad Norm | Steady-State Step Time (`4 trajs`) | Per-Traj Time (1 GPU) | Peak Alloc VRAM | Peak `nvidia-smi` | Peak Temp / Power |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Smoke 1** | LoRA (`r=32, α=64`, `64.93M / 4.604B = 1.41%`), `lr=1e-4`, no offload | 10 | **`0.8594 → 0.5649`** (−34.3%) | `1.243 → 0.524` | **24.22 s/step** | **6.05 s/traj** | 43.44 GiB | 47,611 MiB | 68°C / 419 W |
| **Smoke 2** | LoRA (`r=32, α=64`) + `--gc-offload` + `expandable_segments:True` | 5 | **`0.8594 → 0.7106`** (min `0.6592`) | `1.231 → 0.675` | **22.91 s/step** | **5.73 s/traj** | 43.31 GiB | 45,363 MiB | 69°C / 401 W |
| **Smoke 3** | Full-Param BF16 (`4.19B` LLM, vision frozen), `lr=1e-5`, ZeRO-3 + CPU AdamW offload + `--gc-offload` | 5 | **`0.8594 → 0.7270`** (min `0.6366`) | `11.58 → 6.08` | **26.75 s/step** (`+104s` ZeRO-3 init) | **6.69 s/traj** | 42.54 GiB | 47,727 MiB | 67°C / 440 W |

### Key Hardware Engineering Findings & Mandatory OOM Fix
1. **Triton DeltaNet works out of the box (`fla 0.6.1`):** Even without `causal-conv1d`, `transformers 5.12.1` automatically dispatches `fla.ops.gated_delta_rule.chunk_gated_delta_rule`, achieving **5.73–6.69 s/traj** on 1× RTX 4090 once JIT-cached.
2. **25.8 GB FP32 Logit Spike Diagnosed & Patched (`scripts/train_sft_runC.py`):** During the unchunked smoke test, a single long row (`10,373` supervised assistant tokens × `248,320` vocab × 4 B FP32) allocated **10.30 GB** for FP32 logits alone (`~25.8 GB` fwd+bwd), leaving `<1 GB` VRAM headroom (`47.6 GiB / 48.5 GiB`) and guaranteeing OOM on `Neso-18K`'s `p95 = 20,560` supervised tokens. **Fixed in `scripts/train_sft_runC.py`:** `selective_causal_loss` now chunks `lm_head` + `cross_entropy` over supervised hidden states in `--logit-chunk-size 2048` slices with activation checkpointing (capping logit memory to ~2 GB, verified exact to `max_grad_diff = 2.98e-08` via `--self-test`).

---

## 5. Wall-Clock ETA & Honest Caveats for Full Run C

- **Dataset size (`--mode rewrite-clean --drop-mid-oracle`, `≤32K`):** `~10,100–10,600` oracle-free trajectories (~1.5–2.0h one-time download/rsync/sanitize of 45.23 GB `Neso-18K`).
- **Stage-1 Oracle-Free SFT (extrapolated from 1-GPU measurements; verify 5-step multi-GPU scaling once 4–6 GPUs are free):**
  - **LoRA (`r=32, α=64`, DDP/ZeRO-2, ~90% PCIe scaling — recommended):** `~16.0h/ep` (1 GPU) → **`~4.5h/ep` (`~9.0h` for 2 ep) on 4 GPUs** / **`~3.0h/ep` (`~6.0h` for 2 ep) on 6 GPUs**.
  - **Full-Param BF16 (ZeRO-3, ~70–75% cross-NUMA PCIe scaling):** `~6.2h/ep` (`~12.5h` for 2 ep) on 4 GPUs / `~4.5h/ep` (`~8.9h` for 2 ep) on 6 GPUs.
- **Stage-2 Oracle-Free Multi-Turn RL (`RoboHarness-RL` decoupled replay FSDP2 LoRA GRPO + 6-GPU Neso rollout @ `3.61 ep/min`):**
  - Per round (`320` rollouts + decoupled GRPO update): `~1.48h` rollout + `~12 min` update ≈ **`~1.7h/round` on 6 GPUs** (`~2.5h/round` on 4 GPUs).
  - **15–20 RL rounds (`4,800–6,400` rollouts):** **`~25–34h` on 6 GPUs** (`~38–50h` on 4 GPUs). *Prerequisite:* write & 1-round smoke-test the ~150-line Neso-to-RoboHarness replay-row bridge before launching a full multi-round RL run.
- **Scientific caveat:** Stage-1 SFT on `--mode rewrite-clean --drop-mid-oracle` cleanly eliminates **test-time `task_success` distribution shift** (enabling an apples-to-apples Run C-SFT vs Run B comparison on oracle-masked LIBERO-Spatial), *but* because `~90%` of full-task `Neso-18K` trajectories end without `set_gripper(open)`, **Stage-2 Oracle-Free RL** (plus RoboDojo / RoboWild evaluation where release is mandatory) remains essential to cure the pre-release touchdown freeze habit.

