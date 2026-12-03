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

## Next Steps Toward a CCF-A Paper

1. **Run C (Decoupling Distribution Shift from Visual Self-Verification):** Strip `task_success` and oracle-conditioned reasoning from `molinx-ai/Neso-18K`, SFT + RL-train `Qwen3.5-4B` in the oracle-free harness, and measure how much of the −20.0 pp gap persists after eliminating distribution shift.
2. **Visual Post-Condition Verification & Post-Release Stability ("Done-is-Done"):** Train a lightweight visual verifier / process reward model (or explicit verification step penalty) to eliminate both premature hallucinated stops and destructive over-runs, scaling evaluation to full 500 LIBERO-Spatial episodes plus RoboDojo / RoboWild.
3. **Harness Instrumentation Improvement:** Log incremental `ever_task_success` even on timed-out episodes (where unmodified `evaluate.py` skips `worker.finalize()`).

---

## Repository Structure

```text
.
├── README.md                              # Executive summary, verified Run A vs Run B tables & roadmap
├── docs/
│   └── 01_survey_and_forensic_audit.md    # Phase 1–2 survey, CCF-A 7th-ed taxonomy & Neso forensic audit
├── patches/
│   └── mask_task_success.patch            # Verified 3-file schema-safe masking patch (git apply --check clean)
├── datasets/
│   └── libero-spatial-100.jsonl           # Exact 100 paired LIBERO-Spatial (task, init_state) episodes
├── results/
│   ├── summary.json                       # Audited summary metrics, McNemar stats & per-task table
│   ├── paired-100-report.json             # Full 100-episode paired per-episode metrics JSON
│   ├── paired-excerpts.txt                # Curated Run A vs Run B trajectory excerpts
│   ├── runA-vram.csv                      # 6-GPU nvidia-smi telemetry during Run A (Vanilla)
│   └── runB-vram.csv                      # 6-GPU nvidia-smi telemetry during Run B (Oracle-Masked)
└── scripts/
    ├── analyze_paired.py                  # Paired metric aggregation, MCP audit & McNemar test script
    ├── extract_excerpts.py                # Trajectory excerpt extractor comparing Run A vs Run B
    └── libero-python                      # Isolated LIBERO + OSMesa Python wrapper used on compute-node
```
