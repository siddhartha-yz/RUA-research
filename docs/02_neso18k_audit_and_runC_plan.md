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
- **Scientific caveat:** Stage-1 SFT on `--mode rewrite-clean --drop-mid-oracle` cleanly eliminates **test-time `task_success` distribution shift** (enabling an apples-to-apples Run C-SFT vs Run B comparison on oracle-masked LIBERO-Spatial), *but* because `~90.2%` of full/placing `Neso-18K` trajectories end without `set_gripper(open)`, **Stage-2 Oracle-Free RL** (plus RoboDojo / RoboWild evaluation where release is mandatory) remains essential to cure the pre-release touchdown freeze habit.

---

## 6. Phase 5 Verification: Full `N = 18,249` Audit, Live Chunked-Loss VRAM Drop & End-to-End Stage-2 RL Smoke Test

Full verified telemetry is archived in [`results/runC_phase5/`](../results/runC_phase5/) and [`results/runC_smoke/`](../results/runC_smoke/).

### 6.1 Exact Full-Dataset `Neso-18K` Audit (`191 / 191` Shards, `N = 18,249`)
All 191 Parquet shards (`45.23 GB`) were streamed via [`scripts/stage_and_sanitize_neso18k.py`](../scripts/stage_and_sanitize_neso18k.py) (`<1.1 GB` peak local scratch) and sanitized in parallel on `compute-node` (32 CPUs, `53.5 min` total):

- **Exact task split (`N = 18,249`, 100% match to MolinX dataset card):** `16,954` full tasks, `686` placing subtasks, `609` picking subtasks.
- **Full-dataset oracle contamination (confirms Phase 4 10% sample within `<0.6 pp`):**
  - `tool_has_task_success`: **18,249 / 18,249 (100.00%)**
  - `assistant_any_oracle`: **18,248 / 18,249 (99.99%)**
  - `assistant_mid_oracle`: **7,112 / 18,249 (38.97%)**
  - `ended_blocked_already_complete`: **7,050 / 18,249 (38.63%)**
  - `pre_release_freeze_place_or_full`: **15,913 / 17,640 (90.21%)** (`87.25%` across all tasks)
- **Sanitized Stage-1 SFT dataset (`--mode rewrite-clean --drop-mid-oracle --max-length 32768`):**
  - Kept before length cap: `11,137` (`61.03%`; dropped `7,112` mid-oracle); **`train_clean_le32k.jsonl` = `10,782` trajectories** (`59.08%` of full dataset, `288,854` images, mean `14,004.5` tok, p50 `11,558`, p90 `21,562`, p95 `28,284`).
  - Scrubbed `146,837` `task_success` tool fields, `5,832` blocked turns, `28,989` oracle sentences; **`0` oracle leaks** via independent grep across the full `503 MB` JSONL. (4 rows echoed literal `<|im_end|>` inside `role=tool` malformed-JSON errors; `scripts/sanitize_neso18k.py` now strips `<|im_end|>` inside `role=tool` text as well.)

### 6.2 Live Verification of Chunked-Loss OOM Fix (`train_sft_runC.py --logit-chunk-size 2048`, GPU 6)
- **Before (Phase 4 Smoke 1, unchunked):** `43.44 GiB` alloc / `47,611 MiB` `nvidia-smi` / `3` OOM allocator retries / `train_loss = 0.7766`.
- **After (Phase 5, `--logit-chunk-size 2048`, no `--gc-offload`):** **`24.65 GiB` alloc (−18.79 GiB / −43.3%)** / **`26,489 MiB` `nvidia-smi` (−21.1 GiB, >22 GiB headroom)** / **`0` OOM warnings** / `train_loss = 0.7765` / `6.71 s/traj` (`66°C / 401 W`).
- **Updated Stage-1 LoRA SFT ETA (`10,782` rows @ `6.71 s/traj`):** `20.1h/ep` (1 GPU) → projected **`~5.6h/ep` (`~11.2h` for 2 ep) on 4 GPUs**, **`~3.8h/ep` (`~7.6h` for 2 ep) on 6 GPUs** (extrapolated from 1-GPU measurements; shorter full-dataset mean length `14,005` tok may run ~10–15% faster).

### 6.3 End-to-End Stage-2 Oracle-Free FSDP2 LoRA GRPO Smoke Test (`RoboHarness-RL` + `veRL@8718ca30`, GPU 6)
- **Replay conversion (`scripts/build_verl_replay.py` on `runB-masked-100`):** `10/10` eligible task groups, `83` completed episodes / `332` turns, **`leak_count = 0`**, real reward spread (`1.00–1.25`).
- **Mixed-outcome 2-step FSDP2 LoRA GRPO (`Qwen/Qwen3.5-4B`, `sglang 0.5.21`, `sdpa`, `param_offload=True`, `PROMPT_LEN=16384`):**
  - Exited `0` in `461s` wall; peak **`25.93 GiB` alloc / `35,622 MiB` `nvidia-smi` (>12 GiB headroom, ≤48°C)**.
  - **Step 1:** `12` eps (`4` succ), `48` rows, `238,408` tok, `adv_abs_mean = 4.5120`, `pg_loss = 0.3300`, `grad_norm = 12.1727`, `entropy = 0.6602` (`212.9s`).
  - **Step 2:** `4` eps (`2` succ), `8` rows, `33,487` tok, `adv_abs_mean = 0.5826`, `pg_loss = 0.0187`, `grad_norm = 1.6994`, `entropy = 0.4121` (`66.6s`).
- **Two Real Integration Bugs Caught & Patched (`patches/`):**
  1. [`patches/verl_sglang0521_compat.patch`](../patches/verl_sglang0521_compat.patch): adds `begin_weight_update`/`end_weight_update` compatibility for `sglang 0.5.21` in `veRL@8718ca30`.
  2. [`patches/roboharness_init_lora_zero_mtp.patch`](../patches/roboharness_init_lora_zero_mtp.patch): excludes `mtp.layers.0.*` alongside `visual.*` in `init_lora_zero.py` (`496` vs `510` tensors), enabling clean `lora_step1` export (`124 MB`, `496` tensors, `248/248` non-zero `lora_B`) and verified `roboharness_rl.rl.merge_lora` into standalone `8.5 GB` BF16 HF shards.
- **Two Mandatory Pre-Full-RL Upgrades (Completed in Phase 6 below):**
  1. Enable Neso adapter `--record-dir` + `patches/neso_recorder_save_tokens.patch` during live RL rollouts so `scripts/build_verl_replay.py` ingests exact `prompt_ids` + `output_ids` (including `<think>...</think>` reasoning tokens) + SGLang `output_log_probs`.
  2. Switch from smoke-test `--group task` to true `--group seed` (`G = 8` rollouts per identical `(task, init_state)`) and monitor gradient clipping (`grad_clip = 1.0`).

---

## 7. Phase 6 Verification: Full Stage-2 `--record-dir` (`<think>` + Logprobs) & Stage-1 Launch Readiness

Verified Phase 6 manifest is archived in [`results/runC_phase6/replay_manifest.json`](../results/runC_phase6/replay_manifest.json).

1. **4-Row `<|im_end|>` Cleanup on `compute-node` (`train_clean_le32k.jsonl`):** Stripped all `20` stray literal `<|im_end|>` occurrences across the `4` malformed-JSON rows (`10` in `role=tool` echoes + `10` in `assistant.tool_calls.arguments`); verified **`10,782` rows intact**, **`grep -c '<|im_end|>' == 0`**, **`oracle_leaks == 0`**. [`scripts/sanitize_neso18k.py`](../scripts/sanitize_neso18k.py) now strips `<|im_end|>` across `content`, `role=tool`, and `tool_calls.arguments` (`SELF_TEST_OK`).
2. **Token-Faithful `--record-dir` Capture (`patches/neso_recorder_save_tokens.patch` + upgraded `scripts/build_verl_replay.py`):**
   - Verified `slime/agent/adapters/common.py:586` already requests `"return_logprob": True` from SGLang; [`patches/neso_recorder_save_tokens.patch`](../patches/neso_recorder_save_tokens.patch) persists `prompt_ids`, `output_ids`, and `output_log_probs` into `turns.jsonl`.
   - Upgraded [`scripts/build_verl_replay.py`](../scripts/build_verl_replay.py) with standalone `EpisodeRecorder` unpacking (`turns.jsonl` + `context_patch` + `assets/*.png`), `--group seed`, and pluggable `--verifier-scores <jsonl>` hook (for Phase 7's Visual Done-is-Done Verifier). Verified remote CPU `--self-test` (`BUILD_VERL_REPLAY_PHASE6_SELF_TEST_OK`).
   - **Live 2-episode `Neso-masked` rollout on `compute-node` GPU 6** (`on_the_cookie_box`, `init_state=0`, `--repeat 2`) converted with `--record-dir --group seed`: **`record_dir_matched_episodes = 2` (`0` fallback)**, **`79 / 79` `<think>` turns captured**, **`79 / 79` `output_log_probs` turns captured**, exact per-seed GRPO advantages (`r000: R=0.0, A=-0.5`; `r001: R=0.1, A=+0.5`, `spread=0.1`), and independent `Qwen3.5-4B` decode confirmed **`0` oracle leaks**.
   - *Scope note (0/8 GPUs free at handoff):* Another user occupied GPU 6 immediately after the 2-ep rollout released it to `23 MiB` (0/8 GPUs free on `compute-node`), so the 3-min 1-step `veRL` update specifically on `rl_smoke_rec/replay/` was deferred rather than interrupting occupied GPUs. *(Update: now completed and verified in Section 8.1 below.)*
3. **Production Stage-1 SFT Launcher Ready (`scripts/launch_runC_sft.sh` + upgraded `scripts/train_sft_runC.py`):** Added `--num-epochs`, `--warmup-ratio` (`0.03`), `--save-strategy`, `--save-steps`, `--save-total-limit`, and `--resume-from-checkpoint`; verified `bash -n` and `CHUNKED_LOSS_SELF_TEST_OK` (`max_grad_diff = 2.98e-08`).

---

## 8. Phase 7 Verification: Step-0 `response_logprobs` GRPO, Multi-GPU Scaling & Live Detached Stage-1 SFT

Verified Phase 7 launch telemetry is archived in [`results/runC_phase7/phase7_launch_summary.json`](../results/runC_phase7/phase7_launch_summary.json) alongside 5-step multi-GPU VRAM CSVs ([`scale-4gpu-5step-vram.csv`](../results/runC_phase7/scale-4gpu-5step-vram.csv), [`scale-6gpu-5step-vram.csv`](../results/runC_phase7/scale-6gpu-5step-vram.csv)).

### 8.1 Step 0 — Deferred 1-Step `veRL` FSDP2 LoRA GRPO on `--record-dir` Replay (GPU 6) — PASSED
- Confirmed `ReplayAgentLoop` ingests `--record-dir` `<think>` tokens and non-null SGLang `output_log_probs` end-to-end on `rl_smoke_rec/replay/` (`veRL` auto-activated `rollout_corr/*` diagnostics):
  - `episodes = 2`, `rows_in_loss = 5`, `total_num_tokens = 65,009`, `valid_call_ratio = 1.0`, **`adv_abs_mean = 0.5`**
  - `rollout_corr/rollout_ppl = 1.0357`, `training_ppl = 3.0748`, `ppl_ratio = 2.9670`, `kl = 1.1050`, `k3_kl = 0.7853` *(elevated initial `kl` is expected because the 2-ep rollout came from `Neso-4B` while the smoke actor initialized from base `Qwen/Qwen3.5-4B`; on-policy Stage-2 RL from Stage-1 `merged_bf16` starts near `kl ~ 0`, `ppl_ratio ~ 1`)*
  - **`actor/pg_loss = 0.005404`**, `actor/loss = 0.004641`, **`actor/grad_norm = 3.2511`**, `actor/entropy = 0.7852`, `actor/ppo_kl = -0.006157`, `pg_clipfrac = 0.0`
  - `step_sec = 93.51s` (`286s` wall), peak **`25.83 GiB` actor alloc / `35,620 MiB` `nvidia-smi`** (≤41°C), exported `lora_step1` (`124 MB`, `496` tensors, **`248/248` non-zero `lora_B`**) → `merge_lora` verified OK → GPU 6 cleanly released to `23 MiB`.

### 8.2 Step 1 — Measured Multi-GPU ZeRO-2 LoRA Scaling (`--logit-chunk-size 2048`, `32K`, `r=32 α=64`, `grad_accum=2`)

| Config | GPUs | Global BS | `train_runtime` (`s/traj`) | Speedup vs 1-GPU (`6.71 s/traj`) | Scaling Eff. | Peak Alloc / `smi` | Peak Temp | OOMs |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1-GPU (Phase 5) | `6` | 4 | `6.71 s/traj` | `1.00×` | 100.0% | `24.65 GiB` / `26.5 GiB` | 66°C | 0 |
| **4-GPU intra-NUMA** | `0,1,2,3` | 8 | `68.61s` (`1.715 s/traj`, `0.583 samp/s`) | **`3.91×`** | **97.8%** | `19.07 GiB` / `22.7 GiB` | 55°C | 0 |
| **6-GPU cross-NUMA** | `0,1,2,3,4,6` | 12 | `74.66s` (`1.244 s/traj`, `0.804 samp/s`) | **`5.39×`** (`1.38×` vs 4-GPU) | **89.9%** | `19.03 GiB` / `24.3 GiB` | 63°C | 0 |

- Negligible cross-NUMA PCIe overhead for LoRA (`~130 MB` BF16 adapter grads): **6 GPUs (`0,1,2,3,4,6`)** selected for full Stage-1 SFT while keeping occupied `GPUs 5 & 7` untouched.

### 8.3 Step 2 — Live Detached Full Run C Stage-1 Oracle-Free LoRA SFT (ACTIVE & HEALTHY)
- **Process & Isolation:** Detached via `setsid nohup` (`PID = 2707883`, `PPID = 1`) on 6 idle GPUs (`0,1,2,3,4,6`; `GPUs 5 & 7` untouched).
- **Exact Hyperparams & Accounting:** `Qwen/Qwen3.5-4B` (`64,929,792` trainable LoRA params = `1.4102%`, `r=32, α=64`), **`10,772`** oracle-free trajectories kept (`10 / 10,782` filtered by `max_length - 128` safety margin), `global_bs = 6 × 6 = 36` → `300` steps/ep → **`600` steps total** (`2` epochs), `lr = 1e-4`, cosine + `3%` warmup (`18` steps), `--logit-chunk-size 2048`, `--save-strategy epoch`, `--save-final`, `MERGE_AFTER = 1` (`→ merged_bf16`).
- **Live Steps 1 → 12 / 600 Telemetry:**
  - **Loss:** cleanly descending **`0.7972 → 0.6512` (−18.3%, min `0.6274` = −21.3%)**; `grad_norm` smoothly decaying **`0.9767 → 0.4451`**; exact linear warmup `lr = 0 → 6.111e-5` at step 12.
  - **Hardware Health (91 CSV samples across all 6 GPUs):** **`0` OOMs/errors**, peak VRAM **`21.02–24.25 GiB`** (>24 GiB headroom per GPU), peak temps **`65–69°C`**, peak power `418–442 W`.
  - **Verified Pace & ETA:** Overall avg **`43.92 s/step`** (`1.22 s/traj`; steps 1–12 mean `45.15 s/step`, steady steps 9–12 mean `41.65 s/step`) → **`~6.94–7.53h` total** → **Epoch 1 checkpoint `~19:20–19:35 CST`**, **Epoch 2 + `final/` + auto `merge_lora` `~22:45–23:20 CST`**.

---

## 9. Phase 9 Verification: Run C Stage-1 Completion & 3-Way Paired LIBERO-Spatial Evaluation (`N = 100`)

Full verified Phase 9 artifacts are archived in [`results/runC_phase9/`](../results/runC_phase9/) (`stage1_sft_final_metrics.json`, `phase9_three_way_analysis.json`, `runC-stage1-eval-vram.csv`, `qwen35_4b_zeroshot_metrics.json`).

### 9.1 Run C Stage-1 Final Training Completion (`600 / 600` Steps + `merge_lora`)
- Completed cleanly on 6× RTX 4090 (`GPUs 0,1,2,3,4,6`) in **`27,262.06 s` (`7.57 h`, `45.44 s/step`)** with **`0` OOMs/errors**, final **`train_loss = 0.3049`**, `peak_vram_gib_rank0 = 22.67 GiB`, and automatic `merge_lora` to standalone `8.5 GB` BF16 weights (`merged_bf16`).

### 9.2 3-Way Paired LIBERO-Spatial Benchmark (`N = 100` Exact `(task, init_state)` Match)
Evaluated `Run C Stage-1 (merged_bf16)` under 100% identical oracle-masked harness (`src/Neso-masked`), decoding (`temperature=1.0`, `reasoning_effort=medium`), timeout (`600s`), and `shards-100` protocol (`1,687 s` = `28.1 min` across 6 GPUs, peak `41.7 GiB`, `<=65°C`, **`0` MCP schema errors**, **`saw_ts_in_resp = 0`**, `100/100` `--record-dir` sessions archived):

| Metric | Run A (Vanilla `Neso-4B` w/ Oracle) | Run B (Zero-Shot Masked `Neso-4B`) | Run C Stage-1 (Oracle-Free SFT `Qwen3.5-4B`) |
| --- | ---: | ---: | ---: |
| **Overall SR** | **65 / 100 (65.0%)** | **45 / 100 (45.0%)** | **9 / 100 (9.0%)** |
| **Completed / Errors** | 69 / 31 (27 TO, 4 err) | 83 / 17 (14 TO, 3 err) | **92 / 8** (8 TO, 0 crash) |
| **Completed-Episode Stop Precision** | 94.20% (65/69) | 54.22% (45/83) | **9.78% (9/92)** |
| **Premature Stops (completed)** | 4 | 35 (8.75×) | **83 (20.75×)** |
| **Destructive Over-Runs (all / comp)** | 0 / 0 | 4 / 3 | **0 / 0** |
| **Avg Extra Moves After 1st Succ (`ever=True` / `succ`)** | 0.00 / 0.00 | 5.90 (`n=49`) / 5.47 (`n=45`) | 0.44 (`n=9`) / 0.44 (`n=9`) |
| **Avg Peak Progress (completed)** | 0.958 | 0.819 | 0.570 (`28/92 ≥ 0.90`, `22 ≥ 0.95`) |
| **Pre-Release Freeze (completed)** | 7.2% (5/69) | 1.2% (1/83) | **64.1% (59/92; 59/89 = 66.3% of grasped)** |
| **Failed `peak_progress ≥ 0.90` w/ Pre-Release Freeze** | 0/1 (0.0%) | 1/19 (5.3%) | **18/19 (94.7%)** (`22/25 = 88.0%` at `≥ 0.85`) |
| **MCP Schema Errors / `saw_ts_in_resp`** | 0 / 3,140 | 0 / 0 | **0 / 0** |

- **Exact Two-Sided McNemar Tests (`N = 100`):**
  - **C vs. B:** `both_pass=4`, `both_fail=50`, `C_only=5`, `B_only=41` → **`p = 4.41e-8`** (`−36.0 pp`)
  - **C vs. A:** `both_pass=6`, `both_fail=32`, `C_only=3`, `A_only=59` → **`p = 1.72e-14`** (`−56.0 pp`)
  - **B vs. A:** `both_pass=34`, `both_fail=24`, `B_only=11`, `A_only=31` → **`p = 0.00289`** (`−20.0 pp`)

### 9.3 Dual-Driver Scientific Analysis (Publishable Negative Result)
Run C Stage-1's `45% → 9%` drop is a sharp, publishable diagnostic result driven by **two distinct factors**:
1. **Structural (Not Lexical) Oracle Contamination (`Neso-18K` Pre-Release Freeze):** Even with **0** leaked `task_success` tokens, `90.21%` of full/placing `Neso-18K` trajectories ended without an unblocked `set_gripper(open)`. Pruning the `5,832` blocked `set_gripper(open)` turns during sanitization stripped the release action itself — teaching Stage-1 SFT to lower the bowl onto the plate and stop with a **closed gripper** (`64.1%` PRF overall; **`18/19 = 94.7%`** of `≥0.90`-progress failures, e.g. `between_plate_and_ramekin` `init_state=2`: `peak_progress = 0.9934`, never opens gripper, says `"Task complete."` → FAIL). Official `Neso-4B` (Run B) had only `1.2%` PRF because it still retained the habit of attempting `set_gripper(open)` after touchdown.
2. **SFT-Only Covariate Shift vs. SFT+RL:** Run C Stage-1 is **LoRA SFT-only** (`10,772` rows, `avg peak progress = 0.570`), whereas official `Neso-4B` underwent Full-FT SFT (`18,249` rows) plus 30 steps of Stage-5 on-policy RL (`avg peak progress = 0.819`).

**Direct Implication for Phase 10:** Lexical oracle scrubbing alone cannot cure `Neso-18K`'s structural pre-release freeze. Use Run C Stage-1 (`9.0%`) as the clean negative-control ablation, fine-tune a **Hard-Negative Contrastive 4B VDV** on harvested Run B + Run C Stage-1 trajectories (`175` completed eps incl. `59` PRF negatives + `118` premature stops + `4` over-runs), and apply **Calibrated VDV Test-Time Gate + Stage-2 Oracle-Free FSDP2 LoRA GRPO** starting from `Neso-4B` (`45%` SR, `1.2%` PRF) to lift oracle-masked SR back toward/beyond `65%` with zero `task_success` leakage.



