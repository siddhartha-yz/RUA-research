# RUA-Research: Forensic Verification & Oracle-Masking Ablation of Neso (`Neso-4B`) on LIBERO-Spatial

Independent reproduction, forensic audit, and controlled 100-episode paired oracle-masking ablation of **Neso** ([`molinx-ai/Neso`](https://github.com/molinx-ai/Neso), [`arXiv:2612.02557`](https://arxiv.org/abs/2612.02557)) on **LIBERO-Spatial**, establishing a verified empirical foundation for CCF-A research on Robot-Use Agent (RUA) post-training.

---

## Executive Summary

1. **Vanilla Reproduction Confirmed (`Run A`):** Under the unmodified official `molinx-ai/Neso` harness on 100 LIBERO-Spatial episodes (all 10 tasks × fixed initial states `0..9`), `molinx-ai/Neso-4B` achieves **65 / 100 (65.0% SR)** — within **1.46 SE** (`SE = 4.51 pp`) of MolinX's reported **71.6%** on 500 episodes.
2. **Sharp Drop Under Schema-Safe Oracle Masking (`Run B`):** Masking the simulator's live `task_success` predicate from MCP tool responses and removing the post-success `RuntimeError("Task objective is already complete")` blocker via [`patches/mask_task_success.patch`](patches/mask_task_success.patch) — with **0 JSON/MCP schema errors** across all 2,872 tool calls and **identical warm servers/decoding/tasks** — drops `Neso-4B` from **65.0% → 45.0% SR (−20.0 pp / −30.8% relative)**, exact two-sided McNemar **`p = 0.00289`** (95% CI `[−32.1, −7.9] pp`). Performance drops or ties on **10 / 10** tasks.
3. **Two Distinct Oracle-Leak Mechanisms Exposed:**
   - **Oracle-Driven Retry vs. Self-Verification Collapse (Primary):** Completed-episode stop precision drops from **94.2% (`65/69`)** in Run A to **54.2% (`45/83`)** in Run B. Premature hallucinated stops jump **8.75×** (`4 → 35`, accounting for **63.6%** of all Run B failures), while Run B actually finishes *faster* with *fewer* timeouts (`14` vs `27`).
   - **Pre-Release Touchdown Lock-In vs. Destructive Over-Run (Secondary):** In **57 / 65 (87.7%)** of Vanilla Run A successes, `neso/environments/worker.py:587-588` hard-blocked a post-success action (frequently `set_gripper(open)`), freezing touchdown success before the robot released the bowl. Unblocked in Run B, `Neso-4B` takes an average of **+5.47 extra moves** after first reaching `task_success=True` (`45/45` succeeded episodes, max `29`), causing **4 / 49 (8.2%) destructive over-runs** where the robot undoes a completed placement while trying to visually inspect it.
4. **Scientific Caveat (Zero Wishful Thinking):** Because `Neso-4B` was distilled from `Neso-18K` and RL-trained *with* `task_success` present in every tool response, Run B conflates (a) structural difficulty in visual post-condition verification with (b) test-time response distribution shift. **Run C** (stripping `task_success` from `Neso-18K` and retraining `Qwen3.5-4B` in the oracle-free harness) is the immediate next experiment to decouple these two factors.

---

## Hardware, Software & Reproducible Protocol

- **Compute node:** 6× NVIDIA GeForce RTX 4090 48 GB (GPUs `0–5`; Driver `580.159.03`, CUDA `13.0`), 128 CPU threads (`2× Intel Xeon Gold 6530`), 251 GiB RAM.
- **Inference stack (Python `3.12.14`):** `molinx-ai/Neso-4B` (`Qwen3_5ForConditionalGeneration`, BF16), `sglang==0.5.21`, `torch==2.13.0+cu130`, `transformers==5.12.1`, `mcp==2.3.0`, `codex-cli==0.160.0`, `third_party/slime@b2182cc5`.
- **Simulator stack:** Isolated subprocess via [`scripts/libero-python`](scripts/libero-python) running upstream `Lifelong-Robot-Learning/LIBERO`, `robosuite==1.4.1`, `mujoco==3.8.1`, and pure-CPU `MUJOCO_GL=osmesa` (`PYOPENGL_PLATFORM=osmesa`, `CUDA_VISIBLE_DEVICES=""`, 0 GPU VRAM).
- **Fixed dataset:** [`datasets/libero-spatial-100.jsonl`](datasets/libero-spatial-100.jsonl) — all 10 LIBERO-Spatial tasks × fixed initial states `0..9` (`100` episodes), sharded round-robin across GPUs `0–5`. Exact 100/100 `(task, init_state)` parity between Run A and Run B.
- **Identical warm servers & decoding:** Same 6 SGLang (`--context-length 65536 --attention-backend triton`) + `tools.run_codex_adapter` servers kept warm across both runs (`--model Neso`, `--reasoning-effort medium`, `--pipeline raw`, `temperature=1.0`, `max_new_tokens=16384`, `max_context_images=512`, `stop_token_ids=[248046]`, `--concurrency 3`/GPU = 18 concurrent episodes, `--timeout 600`, `--tool-timeout 300`).
- **Schema-safe masking patch (`Run B` only):** [`patches/mask_task_success.patch`](patches/mask_task_success.patch) edits 3 files (`worker.py`, `mcp/control.py`, `mcp/schemas.py`) while keeping external ground-truth evaluation in `neso/environments/outcome.py` (`Outcome._finish_move`) and `worker.finalize()` 100% intact.

---

## Verified Paired Results (`N = 100` LIBERO-Spatial Episodes)

### 1. Headline Comparison

| Metric | Run A (Vanilla `Neso-4B`) | Run B (Oracle-Masked `Neso-4B`) | Delta (B − A) |
| --- | ---: | ---: | ---: |
| **Final Success Rate (SR)** | **65 / 100 (65.0%)** | **45 / 100 (45.0%)** | **−20.0 pp (−30.8% rel.)** |
| Ever-reached-success (among eps w/ `outcome.json`) | 65 / 73 (89.0%) | 49 / 86 (57.0%) | −32.0 pp |
| Completed episodes (`status="completed"`) | 69 | 83 | +14 |
| ↳ Completed: True Success (`final=T`) | 65 | 45 | −20 |
| ↳ Completed: **Premature Stop** (`ever=F, final=F`) | **4** | **35** | **+31 (8.75×)** |
| ↳ Completed: **Destructive Over-Run** (`ever=T, final=F`) | **0** | **3** (+1 in err eps = **4 total**) | **+3 (+4 total)** |
| Completed-episode stop precision | **94.2% (65/69)** | **54.2% (45/83)** | **−40.0 pp** |
| Non-completed errors (`Timeout 600s` / `max_output_tokens`) | 31 (`27` / `4`) | 17 (`14` / `3`) | −14 |
| Avg action calls (all 100 / completed / succeeded) | 31.97 / 21.14 / 18.28 | 27.62 / 22.25 / 20.58 | −4.35 / +1.11 / +2.30 |
| Avg `num_moves` (completed / succeeded) | 20.32 / 17.40 | 22.25 / 20.58 | +1.93 / +3.18 |
| **Avg extra moves AFTER first `task_success=True` (succeeded)** | **0.00 (0/65; max 0)** | **5.47 (45/45 = 100%; max 29)** | **+5.47** |
| Avg output tokens (completed / succeeded) | 4,711 / 3,637 | 3,893 / 3,307 | −819 / −329 |
| Avg cumulative input tokens* (completed / succeeded) | 446,221 / 350,381 | 431,150 / 376,238 | −15,071 / +25,857 |
| Wall-clock time (6× RTX 4090, 18 concurrent eps) | 2,001 s (33.3 min) | 1,661 s (27.7 min) | −340 s |
| Throughput (6 GPUs) | 3.00 ep/min | 3.61 ep/min | +0.61 ep/min |
| Peak VRAM / Mean Util / Max Temp / Max Power | 42,385 MiB / 72.9% / 69°C / 439 W | 42,330 MiB / 65.7% / 69°C / 445 W | ~identical |

*\*Codex `turn.completed.usage.input_tokens` sums prompt tokens across all turns within an episode. Full telemetry in [`results/runA-vram.csv`](results/runA-vram.csv) and [`results/runB-vram.csv`](results/runB-vram.csv).*

**Paired 2×2 McNemar Contingency (`N = 100`):**
- Both Pass = **34** | A-only Pass (Vanilla+, Masked−) = **31** | B-only Pass (Vanilla−, Masked+) = **11** | Both Fail = **24**
- Exact two-sided McNemar **`p = 0.002887`** (`< 0.003`); paired difference **−20.0 pp** (SE `6.16 pp`, 95% CI `[−32.1, −7.9] pp`).

### 2. MCP & Schema Integrity Audit (Zero Confounders)

| Audit Signal | Run A (Vanilla) | Run B (Oracle-Masked) |
| --- | ---: | ---: |
| Total MCP tool calls | 3,319 | 2,872 |
| **JSON / MCP schema validation errors** | **0** | **0** |
| **`task_success` observed in tool response JSON** | **3,140** | **0** |
| Post-success blocked calls (`"Task objective is already complete"`) | **57** (across 57/65 successes = 87.7%) | **0** |
| Duplicate `init({})` calls | 5 | 3 |

### 3. Per-Task Breakdown (10 LIBERO-Spatial Tasks × 10 Fixed Initial States)

| LIBERO-Spatial Task (`pick_up_the_black_bowl_..._and_place_it_on_the_plate`) | Run A SR | Run B SR | Δ (B−A) | B Ever-Succ | B Premature | B Over-Run | A Err | B Err | A Avg Acts | B Avg Acts |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `between_the_plate_and_the_ramekin` | 8/10 | 8/10 | 0 | 8/10 | 2 | 0 | 1 | 0 | 21.2 | 17.0 |
| `from_table_center` | 10/10 | 9/10 | −1 | 9/10 | 1 | 0 | 0 | 0 | 9.5 | 12.5 |
| `in_the_top_drawer_of_the_wooden_cabinet` | 3/10 | 2/10 | −1 | 2/10 | 4 | 0 | 7 | 4 | 37.9 | 33.1 |
| `next_to_the_cookie_box` | 7/10 | 2/10 | **−5** | 3/10 | 5 | 1 | 3 | 2 | 32.0 | 36.3 |
| `next_to_the_plate` | 7/10 | 2/10 | **−5** | 3/10 | 5 | 1 | 3 | 2 | 30.6 | 31.2 |
| `next_to_the_ramekin` | 9/10 | 8/10 | −1 | 9/10 | 0 | 1 | 1 | 1 | 20.6 | 22.9 |
| `on_the_cookie_box` | 8/10 | 4/10 | **−4** | 5/10 | 4 | 0 | 2 | 2 | 31.4 | 26.0 |
| `on_the_ramekin` | 2/10 | 1/10 | −1 | 1/10 | 9 | 0 | 7 | 0 | 51.6 | 29.6 |
| `on_the_stove` | 8/10 | 8/10 | 0 | 8/10 | 1 | 0 | 2 | 1 | 27.0 | 27.9 |
| `on_the_wooden_cabinet` | 3/10 | 1/10 | −2 | 1/10 | 4 | 0 | 5 | 5 | 57.9 | 39.7 |
| **Total / Mean** | **65/100** | **45/100** | **−20** | **49/86** | **35** | **3 (+1 err)** | **31** | **17** | **32.0** | **27.6** |

---

## Concrete Paired Trajectory Evidence

Full curated excerpts are archived in [`results/paired-excerpts.txt`](results/paired-excerpts.txt). Three representative cases:

1. **Pre-Release Oracle Freeze vs. Destructive Over-Run (`next_to_the_ramekin`, `init_state=4`):**
   - **Run A (SUCCESS at move 21):** Move #21 `move_by([0, 0, -0.03])` returns `task_success: true` while the gripper is still closed. The model writes `"Task success reported. Opening the gripper to release."` and calls `set_gripper(open)` — which vanilla `worker.py` blocks with `RuntimeError: Task objective is already complete`, locking in `SUCCESS` without releasing.
   - **Run B (FAIL — `ever=True, final=False`, 24 moves):** Reaches `true_env_ts=True` on Move #17 and maintains it across 7 consecutive moves (#17–#23, including `set_gripper(open)` at #23). Blind to `task_success`, Move #24 `move_by([-0.2, 0.0, 0.15])` (to visually inspect) disturbs the bowl so `true_env_ts` flips to `False`, after which the model declares `"Done — the black bowl is now placed on the plate, as confirmed from the wrist camera."`
2. **Oracle-Driven Retry vs. Premature Hallucinated Stop (`next_to_the_cookie_box`, `init_state=7`):**
   - **Run A (SUCCESS at move 29):** Move #16 `set_gripper(open)` returns `task_success: false` → model immediately checks `"Checking whether the bowl landed on the plate"`, spots `"The bowl slipped and is to my right. Re-grasping it."`, and succeeds on Move #29 (`task_success: true`).
   - **Run B (FAIL — `ever=False, final=False`, `peak_progress=0.930`, 14 moves):** Move #14 `set_gripper(open)` fails silently without `task_success: false`. The model immediately stops and declares `"Done — the black bowl is picked up and placed on the plate, with the gripper opened."`
3. **Pre-Release Freeze vs. Unverified Release (`on_the_cookie_box`, `init_state=1`):**
   - **Run A (SUCCESS at move 11):** Move #11 triggers `task_success: true` before release; Move #12 `set_gripper(open)` is blocked → frozen `SUCCESS`.
   - **Run B (FAIL — `ever=False, final=False`, `peak_progress=0.940`, 12 moves):** Opens gripper at Move #12 (`true_env_ts=False`) and immediately declares completion.

---

## Phase 4–8: Full `Neso-18K` Audit, Live Run C Stage-1 SFT & Calibrated Visual Done-is-Done Verifier (`VDV`)

To prepare, launch, and close the oracle-free verification loop for **Run C**, we streamed and audited **all 191 Parquet shards (`45.23 GB`, `N = 18,249`)** of [`molinx-ai/Neso-18K`](https://huggingface.co/datasets/molinx-ai/Neso-18K), verified chunked-loss OOM fixes and multi-GPU ZeRO-2 scaling live, validated end-to-end **Stage-2 FSDP2 LoRA GRPO** with `--record-dir` `<think>` + `output_log_probs`, launched full 2-epoch **Stage-1 Oracle-Free LoRA SFT** on 6 idle RTX 4090s ([`docs/02_neso18k_audit_and_runC_plan.md`](docs/02_neso18k_audit_and_runC_plan.md)), and built the **Calibrated Visual Done-is-Done Post-Condition Verifier (`VDV`)** benchmark & pipeline ([`docs/03_visual_done_verifier_design.md`](docs/03_visual_done_verifier_design.md)).

### 1. Exact Full-Dataset `Neso-18K` Contamination Audit (`N = 18,249`, 191/191 Shards)
- **100.00% (`18,249/18,249`)** of trajectories contain `"task_success"` in tool outputs; **99.99% (`18,248/18,249`)** mention oracle signals in assistant reasoning/text; **38.97% (`7,112/18,249`)** explicitly cite `task_success=false` mid-episode before first success.
- **90.21% (`15,913/17,640`)** of full/placing trajectories end in a **pre-release touchdown freeze** (`38.63%` = `7,050` blocked by `RuntimeError: Task objective is already complete`).
- **Sanitized Stage-1 SFT dataset (`--mode rewrite-clean --drop-mid-oracle --max-length 32768`):** **`10,782` oracle-free trajectories** (`59.08%` of full dataset, `288,854` images, mean `14,005` tok, p95 `28,284` tok; **`0` oracle leaks** AND **`0` stray `<|im_end|>` tokens** across all `503 MB`; `10,772` kept after the `max_length - 128` safety margin).

### 2. Verified Stage-2 `--record-dir` (`<think>` + `response_logprobs`) GRPO & Multi-GPU Scaling (`48GB RTX 4090`)
- **Step-0 Token-Faithful `--record-dir` GRPO Verified (GPU 6):** [`scripts/build_verl_replay.py`](scripts/build_verl_replay.py) + [`patches/neso_recorder_save_tokens.patch`](patches/neso_recorder_save_tokens.patch) captured `79/79` `<think>` + `output_log_probs` turns (`--group seed`, `0` oracle leaks), and live 1-step `veRL@8718ca30` FSDP2 LoRA GRPO (`RoboHarness-RL` + `sglang 0.5.21` + [`patches/verl_sglang0521_compat.patch`](patches/verl_sglang0521_compat.patch) & [`patches/roboharness_init_lora_zero_mtp.patch`](patches/roboharness_init_lora_zero_mtp.patch)) confirmed non-null `response_logprobs` ingestion (`rollout_corr/rollout_ppl = 1.0357`, `kl = 1.1050`, `adv_abs_mean = 0.5`, `pg_loss = 0.005404`, `grad_norm = 3.2511`, peak `25.83 GiB` alloc / `35.6 GiB` smi, `lora_step1` `248/248` non-zero `lora_B` → `merge_lora` OK). Supports `--outcome-weight 0.0 --alpha-progress 0.0 --verifier-scores` for pure zero-simulator-reward VDV-only RL.
- **Measured Multi-GPU ZeRO-2 LoRA Scaling (`--logit-chunk-size 2048`, `32K`, `r=32 α=64`, `0` OOMs):**

| Config | GPUs | Global BS | `train_runtime` (`s/traj`) | Speedup vs 1-GPU (`6.71 s/traj`) | Scaling Eff. | Peak Alloc / `smi` | Peak Temp |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 1-GPU (Phase 5) | `6` | 4 | `6.71 s/traj` | `1.00×` | 100.0% | `24.65 GiB` / `26.5 GiB` | 66°C |
| **4-GPU intra-NUMA** | `0,1,2,3` | 8 | `1.715 s/traj` (`0.583 samp/s`) | **`3.91×`** | **97.8%** | `19.07 GiB` / `22.7 GiB` | 55°C |
| **6-GPU cross-NUMA** | `0,1,2,3,4,6` | 12 | `1.244 s/traj` (`0.804 samp/s`) | **`5.39×`** (`1.38×` vs 4-GPU) | **89.9%** | `19.03 GiB` / `24.3 GiB` | 63°C |

### 3. Live Detached Full Run C Stage-1 Oracle-Free LoRA SFT (ACTIVE on `compute-node`)
- **Running cleanly detached (`PID = 2707883`, `GPUs 0,1,2,3,4,6`; occupied `GPUs 5 & 7` untouched)** via [`scripts/launch_runC_sft.sh`](scripts/launch_runC_sft.sh) + [`scripts/train_sft_runC.py`](scripts/train_sft_runC.py): `Qwen/Qwen3.5-4B` (`r=32, α=64`, `64.93M` trainable params = `1.41%`), `10,772` oracle-free rows, `global_bs = 36`, `2` epochs = **`600` steps**, `lr = 1e-4`, cosine + `3%` warmup (`18` steps), `--logit-chunk-size 2048`, `--save-strategy epoch`, auto `merge_lora → merged_bf16`.
- **Verified Live Health (`Step 47 / 600`, `epoch 0.157`):** Loss descended smoothly **`0.7972 → 0.357–0.414`** (~50% drop), `grad_norm` `0.977 → 0.177–0.205`, warmup complete (`lr = 9.94e-5`), **`0` OOMs/errors**, peak VRAM **`23.95–26.49 GiB`** (>22 GiB headroom per GPU), temps **`65–70°C`**, avg pace **`44.94 s/step`** → **`~6.9h` remaining (`~23:15 CST` tonight)** ([`results/runC_phase7/phase7_launch_summary.json`](results/runC_phase7/phase7_launch_summary.json)).

### 4. Phase 8 — Calibrated Visual Done-is-Done Verifier (`VDV`) & Offline Run B Benchmark
- **Method Blueprint ([`docs/03_visual_done_verifier_design.md`](docs/03_visual_done_verifier_design.md)):** Multi-view temporal contrast (`I_0`, `I_t`, `W_t` + non-privileged proprioception/actions) predicting `(on_target, gripper_released, no_collateral, progress_score, done_prob, critique)` with temperature-scaled `yes/no` logprob calibration, test-time post-completion gating (`gate-check`), oracle-free anti-over-run RL reward (`R_vdv = done_prob_final + alpha_p * peak_progress_vis - beta_overrun * max(0, peak_done_prob - done_prob_final)`), and Hard-Negative Contrastive 4B VDV fine-tuning plan.
- **Verified Offline Run B VDV Benchmark ([`scripts/build_vdv_eval_bench.py`](scripts/build_vdv_eval_bench.py), [`results/runC_phase8/vdv_bench_summary.json`](results/runC_phase8/vdv_bench_summary.json)):** Built purely on CPU (`exact: 86/86` `codex` ↔ `process_rewards` alignment):
  - **Terminal Split (`83` completed eps):** **`45` `true_success` + `35` `premature_stop` + `3` `destructive_overrun` = `83`**; strict disjoint `split_in_task` (`48` train / `35` val) and leave-2-tasks-out `split_ood_task` (`67` ID / `16` OOD holdout on `next_to_the_cookie_box`, `next_to_the_plate`).
  - **Step & Over-Run Transition Split (`802` step rows):** `138` pos / `664` neg, capturing **all `4` destructive over-run transition sequences** (`3` completed + `1` `max_output_tokens` error); **`1,770 / 1,770`** decoded PNGs passed `PIL.Image.verify()` (`0` corrupt) and **`0` privileged leaks** across all `885` prompt records.
- **Verified End-to-End RL Integration ([`scripts/visual_verifier.py`](scripts/visual_verifier.py) → [`scripts/build_verl_replay.py`](scripts/build_verl_replay.py)):** CPU-only mock `eval` + `export-rl-scores` → `build_verl_replay.py --verifier-scores` matched **`83 / 83` (100%)** Run B episodes (`10/10` groups, `332` turns, **`leak_count = 0`**; [`results/runC_phase8/mock_replay_manifest.json`](results/runC_phase8/mock_replay_manifest.json)). Ready to score zero-shot `Qwen3.5-4B/9B` & `Neso-27B` VDV baselines via `--backend openai --use-logprob-calibration` as soon as a GPU frees up.

---

## Repository Structure

```text
.
├── README.md                                # Executive summary, Run A/B results & Phase 4–8 Run C + VDV progress
├── docs/
│   ├── 01_survey_and_forensic_audit.md      # Phase 1–2 survey, CCF-A 7th-ed taxonomy & Neso forensic audit
│   ├── 02_neso18k_audit_and_runC_plan.md    # Full N=18,249 audit, SFT/RL verifications, scaling & Run C launch
│   └── 03_visual_done_verifier_design.md    # Phase 8 CCF-A blueprint: Visual Done-is-Done Verifier (VDV) & ablations
├── patches/
│   ├── mask_task_success.patch              # 3-file schema-safe oracle-masking patch for molinx-ai/Neso
│   ├── neso_recorder_save_tokens.patch      # Persist prompt_ids, output_ids & output_log_probs in EpisodeRecorder
│   ├── verl_sglang0521_compat.patch         # veRL@8718ca30 weight-update compat patch for sglang 0.5.21
│   └── roboharness_init_lora_zero_mtp.patch # Exclude Qwen3.5 mtp.layers.0.* in RoboHarness-RL init_lora_zero
├── datasets/
│   └── libero-spatial-100.jsonl             # Exact 100 paired LIBERO-Spatial (task, init_state) episodes
├── results/
│   ├── summary.json                         # Audited Run A vs B metrics, McNemar stats & per-task table
│   ├── paired-100-report.json               # Full 100-episode paired per-episode metrics JSON
│   ├── paired-excerpts.txt                  # Curated Run A vs Run B trajectory excerpts
│   ├── runA-vram.csv                        # 6-GPU nvidia-smi telemetry during Run A (Vanilla)
│   ├── runB-vram.csv                        # 6-GPU nvidia-smi telemetry during Run B (Oracle-Masked)
│   ├── runC_smoke/                          # Stage-1 SFT smoke metrics & VRAM CSVs (incl. chunked-loss −21.1 GiB)
│   ├── runC_phase5/                         # Full N=18,249 audit JSON, replay manifest & Phase 5 summary JSON
│   ├── runC_phase6/                         # Live --record-dir (79/79 <think>+logprobs, --group seed) manifest
│   ├── runC_phase7/                         # Step-0 response_logprobs GRPO, 4/6-GPU scaling CSVs & Stage-1 launch JSON
│   └── runC_phase8/                         # Run B VDV benchmark summary, mock eval metrics & 83/83 replay manifest
└── scripts/
    ├── analyze_paired.py                    # Paired metric aggregation, MCP audit & McNemar test script
    ├── extract_excerpts.py                  # Trajectory excerpt extractor comparing Run A vs Run B
    ├── libero-python                        # Isolated LIBERO + OSMesa Python wrapper used on compute-node
    ├── sanitize_neso18k.py                  # Zero-leak multi-process Neso-18K sanitizer (strict-filter & rewrite-clean)
    ├── stage_and_sanitize_neso18k.py        # Bounded-scratch 191-shard HF stream + remote 32-CPU sanitization
    ├── train_sft_runC.py                    # Qwen3.5-4B chunked-loss SFT trainer (LoRA/ZeRO-2 & Full-FT/ZeRO-3)
    ├── launch_runC_sft.sh                   # Full Stage-1 2-epoch Oracle-Free LoRA SFT + merge_lora launcher
    ├── build_verl_replay.py                 # Zero-leak Neso-to-veRL bridge (--record-dir, --group seed, --outcome-weight, --verifier-scores)
    ├── build_vdv_eval_bench.py              # Pure-CPU Run B Visual Done-is-Done benchmark & over-run split builder
    ├── visual_verifier.py                   # Unified VDV CLI (eval, export-rl-scores, gate-check; mock & SGLang OpenAI backends)
    ├── run_rl_stage2_smoke.sh               # Verified Stage-2 FSDP2 LoRA GRPO + merge launcher for 48GB 4090s
    ├── ds_zero2.json                        # DeepSpeed ZeRO-2 config for LoRA SFT
    └── ds_zero3.json                        # DeepSpeed ZeRO-3 config for Full-Param BF16 SFT
```
