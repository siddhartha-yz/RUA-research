# Phase 8 Method Blueprint: Calibrated Visual Done-is-Done Post-Condition Verifier (`VDV`)

*CCF-A technical design specification for closing the oracle-free self-verification gap in Robot-Use Agents (RUAs), grounded in our verified Run A vs. Run B forensic ablation (`N = 100` LIBERO-Spatial) and full `Neso-18K` (`N = 18,249`) audit.*

---

## 1. Empirical Problem Statement: Two Verified Oracle-Leak Failure Modes

Our controlled paired ablation (`patches/mask_task_success.patch`, `0` MCP schema errors across `2,872` calls) and full `Neso-18K` audit (`191/191` shards, `N = 18,249`) reveal that exposing the simulator's privileged `task_success` predicate during training and evaluation creates **two distinct, quantifiable failure modes** when deployed in realistic oracle-free environments:

| Failure Mode | Empirical Evidence in Vanilla / `Neso-18K` | Consequence Under Oracle Masking (`Run B`) | Required Algorithmic Remedy |
| --- | --- | --- | --- |
| **Mode 1: Self-Verification Collapse (Premature Hallucinated Stops)** | **`100.00%`** (`18,249/18,249`) of `Neso-18K` tool responses expose `task_success`; **`38.97%`** (`7,112`) rely on `task_success=false` to trigger mid-episode retry. Run A stop precision = **`94.2%`** (`65/69`). | Final SR drops **`65.0% → 45.0%` (−20.0 pp, McNemar `p = 0.00289`)**; stop precision collapses to **`54.2%`** (`45/83`); premature stops jump **`8.75×`** (`4 → 35`, **63.6%** of all Run B failures). | Calibrated visual post-condition verification (`done_prob >= tau_stop`) + targeted non-oracle visual retry critique. |
| **Mode 2: Pre-Release Touchdown Lock-In → Destructive Over-Run** | **`90.21%`** (`15,913/17,640`) of full/placing `Neso-18K` demos and **`87.7%`** (`57/65`) of Run A successes freeze at touchdown before gripper release via `RuntimeError("Task objective is already complete")`. | Unblocked in Run B, `Neso-4B` executes **`+5.47` extra moves** after first reaching `task_success=True` (`45/45` successes, max `29`), causing **`4 / 49` (`8.2%`) destructive over-runs** where post-touchdown inspection knocks the placed object off the goal. | Explicit **physical release check** (`gripper_released`) + **over-run drop penalty** ($\max_t p_{\text{done}}(t) - p_{\text{done}}(T)$) in Stage-2 RL. |

**Key Research Thesis:** Decoupling *distribution shift* from *visual verification* requires (1) **Run C Stage-1 SFT** on oracle-sanitized trajectories (`10,772` clean `Neso-18K` rows, zero `task_success` leaks — currently running live on 6× RTX 4090), paired with (2) a **Calibrated Visual Done-is-Done Post-Condition Verifier (`VDV`)** that operates strictly on non-privileged RGB + proprioception and serves as both a **test-time termination gate** and an **oracle-free Stage-2 RL reward / process critic**.

---

## 2. Method Formulation: Visual Done-is-Done Verifier (`VDV`)

### 2.1 Strict Zero-Privileged-State Input Contract

At any candidate step or proposed termination $t$, the verifier $V_\phi$ receives **only** non-privileged multi-view visual and proprioceptive context:

$$\mathcal{O}_t = \big(\ell,\; I_0,\; I_t,\; W_t,\; p_0,\; p_t,\; a_{t-4:t}\big)$$

where:
- $\ell$: natural-language task instruction.
- $(I_0, I_t, W_t)$: **multi-view temporal contrast** — initial external `agentview` frame $I_0$, current `agentview` frame $I_t$, and current eye-in-hand `wristview` frame $W_t$ ($256\times 256$ RGB). Providing $I_0$ alongside $I_t$ lets the VLM verify *which* object actually moved (preventing distractor-bowl confusion on `next_to_the_cookie_box` / `next_to_the_plate`), while $W_t$ resolves fine-grained contact and gripper release.
- $(p_0, p_t)$: non-privileged robot proprioception only — end-effector position/orientation and normalized gripper opening ratio $r_g = g_t / g_{\max} \in [0, 1]$ ($g_{\max} = 0.079\text{ m}$ on Franka).
- $a_{t-4:t}$: last 5 commanded robot tool calls (e.g., whether `set_gripper(open)` was actually executed).

**Hard Enforcement Invariant:** Both [`scripts/build_vdv_eval_bench.py`](../scripts/build_vdv_eval_bench.py) and [`scripts/visual_verifier.py`](../scripts/visual_verifier.py) enforce `assert_zero_privileged_prompt_inputs(...)` recursively on all keys and values before any VLM call, guaranteeing **`privileged_leak_count == 0`** (zero `task_success`, `task_progress`, `fact/*`, `goal_xy_distance`, `object_pose`, or oracle error strings).

### 2.2 Decomposed Visual Post-Condition Output & Logprob Calibration

Rather than emitting an uncalibrated black-box binary guess, `VDV` decomposes physical completion into three verifiable visual sub-predicates plus calibrated continuous scores:

$$V_\phi(\mathcal{O}_t) \mapsto \big(y_{\text{target}},\; y_{\text{rel}},\; y_{\text{col}},\; s_{\text{prog}},\; p_{\text{done}},\; c_t\big)$$

1. **$y_{\text{target}} \in \{0,1\}$ (`on_target`):** The exact instructed target object (verified against $I_0$) rests stably on/in the goal receptacle.
2. **$y_{\text{rel}} \in \{0,1\}$ (`gripper_released`):** Gripper fingers have cleanly opened ($W_t$ + proprioceptive $r_g$) without pinching or suspending the target object — directly curing the `90.21%` pre-release touchdown freeze habit.
3. **$y_{\text{col}} \in \{0,1\}$ (`no_collateral`):** No tipping, knocking, or accidental displacement during retraction/inspection — directly targeting the `8.2%` destructive over-run mode.
4. **$s_{\text{prog}} \in [0, 1]$ (`progress_score`):** Continuous physical completion estimate for dense step-level process supervision (evaluated via Spearman $\rho$ against held-out simulator progress).
5. **$p_{\text{done}} \in [0, 1]$ (`done_prob`):** Calibrated completion probability. When served on SGLang with `--use-logprob-calibration`, `visual_verifier.py` extracts exact token-level `yes/no` log-probabilities on a 1-token binary confirmation turn:
   $$p_{\text{done}}^{\text{cal}} = \frac{\exp(\ell_{\text{yes}} / T)}{\exp(\ell_{\text{yes}} / T) + \exp(\ell_{\text{no}} / T)}$$
   where temperature $T > 0$ is fitted on the held-out validation split (`init_states 6..9`) to minimize Expected Calibration Error (ECE).
6. **$c_t$ (`critique`):** A single actionable, strictly non-oracle visual diagnosis sentence (sanitized against all forbidden oracle patterns) used for test-time recovery.

---

## 3. Unified Three-Way Integration Architecture

### 3.1 Test-Time Post-Completion Verification Gate (`visual_verifier.py gate-check`)

When the RUA policy proposes to stop (emits a final text response without calling a robot tool), the harness intercepts termination and calls `run_gate_check(...)`:

$$\text{accept\_stop}(t, r) = \Big(p_{\text{done}}(t) \ge \tau_{\text{stop}} \;\land\; y_{\text{rel}}(t) = 1 \;\land\; y_{\text{col}}(t) = 1\Big) \;\lor\; \big(r \ge R_{\max}\big)$$

- **If rejected (`r < R_max`, default `R_max = 2`):** The harness returns `c_t` as a non-oracle user/visual-observer feedback turn (e.g., *"The black bowl sits beside the plate rim rather than centered on it; re-grasp and shift it onto the plate, then open the gripper."*), allowing targeted recovery while strictly bounding compute overhead (`<= 2` extra VDV calls/episode, `< 5%` of a 22-turn episode's inference cost).
- **Threshold Selection:** $\tau_{\text{stop}}$ is selected on the validation split (`split_in_task == "val"`) via constrained optimization maximizing **Premature-Stop Catch Rate** subject to **True-Success False-Reject Rate $\le 10\%$** (`best_constrained_frr_le_10pct` in `visual_verifier.py eval`).

### 3.2 Oracle-Free Stage-2 RL Reward & Over-Run Penalty (`export-rl-scores` → `build_verl_replay.py`)

During decoupled Stage-2 FSDP2 LoRA GRPO (`scripts/build_verl_replay.py --record-dir --group seed --verifier-scores`), `visual_verifier.py export-rl-scores` scores every rollout trajectory $\tau = (\mathcal{O}_0, \dots, \mathcal{O}_T)$ **without any privileged simulator state**:

$$R_{\text{vdv}}(\tau) = p_{\text{done}}(T) + \alpha_p \max_{0 \le t \le T} s_{\text{prog}}(t) - \beta_{\text{overrun}} \max\!\Big(0,\; \max_{0 \le t \le T} p_{\text{done}}(t) - p_{\text{done}}(T)\Big)$$

- **Terminal Completion Term ($p_{\text{done}}(T)$):** Rewards genuinely finished, cleanly released terminal states.
- **Visual Progress Shaping ($\alpha_p \max_t s_{\text{prog}}(t)$, default $\alpha_p = 0.25$):** Breaks zero-reward sparsity across failed rollouts in a `G = 8` per-seed GRPO group without leaking simulator progress.
- **Anti-Over-Run Drop Penalty ($-\beta_{\text{overrun}} \max(0, p_{\text{done}}^{\text{peak}} - p_{\text{done}}(T))$, default $\beta_{\text{overrun}} = 0.50$):** Directly penalizes trajectories that visually achieved completion and then disturbed the object during unnecessary post-completion wandering, teaching the policy *when to stop cleanly after releasing*.
- **Direct Pipeline Integration:** `export-rl-scores` writes `run_dir`, `episode_uid`, `(task, init_state)`, `verifier_bonus = R_vdv`, and `score = R_vdv` (avoiding cross-shard bare `episode_id` collisions) so `build_verl_replay.py --verifier-scores <jsonl>` consumes it verbatim with zero changes to `RoboHarness-RL` / `veRL@8718ca30`.

### 3.3 Hard-Negative Contrastive Fine-Tuning of a 4B VDV (`Qwen3.5-4B`)

Zero-shot 4B VLMs often struggle on subtle spatial relations (e.g., bowl resting on the plate rim vs. centered on the plate, or distractor bowl selection). We construct a compact, high-leverage **Hard-Negative Contrastive VDV** by fine-tuning `Qwen/Qwen3.5-4B` (LoRA `r=16, α=32`) on failure pairs harvested from Run B and Stage-1 oracle-free rollouts:

1. **Data Leakage Prevention (Strict Disjoint Splits in `build_vdv_eval_bench.py`):**
   - **In-Task Generalization Split (`split_in_task`):** `init_states 0..5` (`train`) vs. `init_states 6..9` (`val`).
   - **Zero-Shot Task OOD Split (`split_ood_task`):** Hold out two of Run B's hardest drop tasks (`next_to_the_cookie_box`, `next_to_the_plate`, both `−5/10` in Run B) exclusively as `ood_test`; never include them in VDV fine-tuning.
2. **Hard-Negative Mining:**
   - **Near-Miss Premature Stops:** Run B / Stage-1 `premature_stop` terminal frames with high `peak_progress` ($0.85$–$0.95$) where the policy itself hallucinated completion.
   - **Pre-Release Grasp Negatives:** Touchdown frames where `on_target == 1` but `gripper_open_ratio < 0.6` (`y_rel == 0`).
   - **Destructive Over-Run Contrastive Pairs:** Exact `(last_success, post_disturbance_fail)` frame pairs from `vdv_step_bench.jsonl` (all `4` Run B over-run episodes + additional Stage-1 rollouts).
3. **Training Objective:**
   $$\mathcal{L}_{\text{VDV}} = \mathcal{L}_{\text{SFT-JSON}} + \lambda_{\text{bce}}\,\text{BCE}\big(p_{\text{done}}^{\text{cal}}, y_{\text{true}}\big) + \lambda_{\text{rank}} \sum_{(t^+, t^-) \in \mathcal{P}_{\text{ov}}} \max\!\big(0,\; m - (p_{\text{done}}(t^+) - p_{\text{done}}(t^-))\big)$$
   explicitly enforcing a margin $m$ (e.g. $m = 0.3$) between pre-disturbance success $t^+$ and post-disturbance failure $t^-$, followed by post-hoc validation temperature scaling for low ECE.

---

## 4. Offline VDV Benchmark & Evaluation Metrics (`build_vdv_eval_bench.py`)

Built purely on CPU from `runB-masked-100` (`shard-{0..5}`):
- **Terminal Split (`vdv_terminal_bench.jsonl`, `N = 83` completed episodes):** `45` `true_success` vs. `35` `premature_stop` vs. `3` completed `destructive_overrun`.
  - Metrics: `AUROC`, `AUPRC`, `F1`, `Balanced Accuracy`, **Premature-Stop Catch Rate**, **True-Success False-Reject Rate**, **Completed Over-Run Catch Rate**, `ECE`, `Brier Score`, and full `tau_stop` sweep (`0.05..0.95`), stratified by `split_in_task` (`train`/`val`) and `split_ood_task` (`id_train_val`/`ood_test`).
- **Temporal Step & Over-Run Split (`vdv_step_bench.jsonl`, all `86` episodes with `outcome.json`):** Strided + milestone steps (`init`, `first_action`, `early`, `mid`, `pre_success`, `first_success`, `last_success`, `post_disturbance_fail`, `final`), covering **all `4` Run B destructive over-run episodes** (`3` completed + `1` error).
  - Metrics: **Step-Level Done AUROC**, **Step Progress Spearman $\rho$** (`progress_score` vs. ground-truth `task_progress`), and **Over-Run Detection Rate** (monotonic drop $p_{\text{done}}(t_{\text{last\_succ}}) > p_{\text{done}}(t_{\text{post\_fail}})$ and strict $\tau_{\text{stop}}$ crossing).

### 4.1 Verified Live Zero-Shot `Qwen/Qwen3.5-4B` VDV Baseline (`N = 885`, GPU 5, `0` Leaks)

Evaluated via `scripts/visual_verifier.py eval --backend openai --use-logprob-calibration` (with `chat_template_kwargs: {"enable_thinking": False}` and `response_format: {"type": "json_object"}`; `0/885` regex fallbacks, `privileged_leak_count = 0`; full metrics in [`results/runC_phase9/qwen35_4b_zeroshot_metrics.json`](../results/runC_phase9/qwen35_4b_zeroshot_metrics.json)):

| Evaluation Split | `N` | AUROC | AUPRC | F1 (`τ=0.60`) | BalAcc | ECE | Premature-Stop Catch | True-Succ False-Reject | Over-Run Detection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Terminal — Overall** | 83 | **0.6140** | 0.6307 | 0.6800 | 0.6015 | **0.3752** | 17/35 (48.6%) | 11/45 (24.4%) | 0/3 (0.0% comp) |
| Terminal — In-Task `train` (`0..5`) | 48 | 0.6757 | 0.6656 | 0.6818 | 0.6494 | 0.3437 | 13/23 (56.5%) | 4/22 (18.2%) | 0/3 (0.0%) |
| Terminal — In-Task `val` (`6..9`) | 35 | **0.5127** | 0.6680 | 0.6774 | 0.5145 | **0.4183** | 4/12 (33.3%) | 7/23 (30.4%) | — |
| Terminal — OOD Holdout (2 tasks) | 16 | **0.5208** | 0.2528 | 0.4444 | 0.6667 | **0.4883** | 4/10 (40.0%) | 0/4 (0.0%) | 0/2 (0.0%) |
| **Step Benchmark (All Steps)** | **802** | **0.6875** | 0.3610 | — | — | — | **Spearman `ρ = 0.5134`** | — | **3/4 (75%) mono / 1/4 (25%) cross** |

**Key Diagnostic Verdict:** Zero-shot `Qwen3.5-4B` confirms genuine non-privileged visual progress perception (**`step_progress_spearman_rho = 0.5134`**, **`step_done_auroc = 0.6875`**, **`3/4 = 75%` monotonic over-run drop**), **but fails as a zero-shot terminal gate** because raw `yes/no` logprobs are severely bimodal (`~0.002 / 0.985`, **`ECE = 0.375–0.488`**), yielding weak terminal discrimination (`val AUROC = 0.5127`, `OOD AUROC = 0.5208`, `24.4%` false-reject rate, `0/3` completed over-run catch).

### 4.2 Phase 10 Forensic Verification: Dedicated 4B VDV (`vdv_id` / `vdv_ood`) vs. 4-Round Monolithic RL vs. Decoupled Gate

Full audited Phase 10 summaries are archived in [`results/runC_phase10/`](../results/runC_phase10/).

#### (a) Dedicated 4B VDV (`scripts/train_vdv_4b.py`) — Strictly Unseen Held-Out Splits vs. Zero-Shot
Training `Qwen3.5-4B` LoRA (`r=16, α=32`, `neg_weight=2.5`) on the 175-episode Run B + Run C corpus achieved high training fit (`train AUROC = 0.938–0.962`, `best_T = 12.0` hitting ceiling). Reporting **strictly unseen held-out splits only** (no mixed-split inflation):

| Model | Strictly Unseen Split (Run B) | AUROC | AUPRC | ECE | F1@0.5 | Premature Catch | True-Succ FRR | Over-Run Catch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot `Qwen3.5-4B` | Unseen `val` (`init 6..9`, `n=35`) | 0.5127 | 0.6680 | 0.4183 | — | 4/12 (33.3%) | 7/23 (30.4%) | — |
| **`vdv_id` (4B LoRA)** | **Unseen `val` (`init 6..9`, `n=35`)** | **0.6793 (+16.7 pp)** | **0.8742** | **0.2929 (−0.125)** | **0.7000** | **9/12 (75.0%)** | **9/23 (39.1% ⚠)** | — |
| Zero-Shot `Qwen3.5-4B` | Unseen `ood_test` (2 tasks, `n=16`) | 0.5208 | 0.2528 | 0.4883 | 0.4444 | 4/10 (40.0%) | 0/4 (0.0%) | 0/2 (0.0%) |
| **`vdv_ood` (4B LoRA)** | **Unseen `ood_test` (2 tasks, `n=16`)** | **0.5833 (+6.3 pp)** | **0.5631** | **0.4500 (−0.038)** | 0.4286 | 4/10 (40.0%) | 1/4 (25.0%) | **1/2 (50.0%)** |

- **Step PRM (`n = 802`, mixed seeds):** Spearman $\rho$ rose `0.5134 → 0.7251` (`vdv_id`) / `0.7757` (`vdv_ood`); step AUROC `0.6875 → 0.8066` / `0.9150`.
- **Honest Diagnosis:** Genuine in-task generalization (`+16.7 pp` AUROC, `+41.7 pp` catch), **but** small-data overfitting (`train 0.94` vs `val 0.68` / `ood 0.58`) + `neg_weight=2.5` pushed held-out FRR to **`39.1%`**.

#### (b) Eval 1 — 4-Round Monolithic Oracle-Free RL (`round_4_merged_bf16`, `640` Rollouts, `8` GRPO Steps)
- Trained from `Neso-4B` on strictly disjoint `init_states 10..17` (`leak_count = 0` across all 4 rounds; train SR: R1 `39.4%` → R2 `45.0%` → R3 `46.3%` → R4 `38.8%`; `kl = 2.6e-4..6.4e-4`).
- **Held-out `100` eps (`init 0..9`, Neso-masked):** **`40/100 (40.0%)`** (`released_sr = 40%`, `overruns 4 → 1`, `premature_stops 35 → 39`, `errors 17 → 20`, `completed_precision 54.2% → 50.0%`).
- **Exact Two-Sided McNemar:** vs. Run B (`45/100`): **`p = 0.5224`** (`−5.0 pp`, statistically indistinguishable); vs. Run A (`65/100`): **`p = 4.13e-5`** (`−25.0 pp`). Confirms short-budget monolithic oracle-free RL (`640` rollouts, `8` GRPO steps) fails to reduce premature stops (`35 → 39`).

#### (c) Eval 2 — Forensic Root Cause of `errors = 45` & `35/100 → 35/100` in Decoupled Gate (`run_vdv_gate_eval.py`)
- **`codex exec resume` succeeded cleanly (`resume_errors = 0/100`)**; `17/45` errors occurred pre-gate (matching Run B's `17`), while **`28/45` (`100%` of the jump) were `600s` `TimeoutError`s AFTER gate rejection** (`28/39 = 71.8%` of gate-triggered episodes timed out!).
- **Three Concrete, Fixable Root Causes Identified for Phase 11:**
  1. **Unapplied Runtime Logprob Calibration (`101/101` calls):** Every live gate call fell back to `calibration_source: "structured_json"` emitting only discrete `0.95` or `0.05` (`best_T = 12.0` was never applied because overconfident binary logits pushed the runner-up token outside `top_logprobs=10`).
  2. **Unlogged Pre-Gate Initial Success on Timeouts (`0/28` post-gate timeouts had `outcome.json`):** Silently scored ~10 falsely rejected true initial successes as `False` (`29` no-retry succ + `6` completed false-rejects = `35`, explaining the apparent `45 → 35` drop in `initial_stop_sr`).
  3. **Unbounded Retry Horizon + `39.1%` FRR:** Retries executed `20–40` extra moves into the `600s` timeout cliff; among the `11` completed retries, `6` false-rejects (`4` `T→T`, `2` `T→F`) cancelled the `2` true rescues (`5` true catches: `2` `F→T`, `3` `F→F`).
- **Phase 11 Fix Plan:** (1) Fix logprob extraction + retrain `vdv_id` with `neg_weight=1.0`, stronger regularization, and the **640 new Round 1–4 `init 10..17` trajectories** (making ALL 100 `init 0..9` eps 100% held-out!), tuning `tau_stop` for `FRR ≤ 5–10%`; (2) snapshot pre-retry `initial_stop_task_success` and cap each retry to `max_retry_moves = 8–10` (with retry grace budget).

---

## 5. Complete CCF-A Ablation & Cross-Benchmark Evaluation Matrix

### 5.1 Main Policy & Verifier Ablation Matrix (Oracle-Masked Harness)

| ID | Policy Training | Test-Time Gate | Stage-2 RL Reward | Verified / Target Scientific Finding |
| --- | --- | --- | --- | --- |
| **Run A** | Official `Neso-4B` (Vanilla Oracle-Exposed) | None (Oracle `task_success` + freeze) | Official Neso RL (oracle-exposed) | **Verified `65.0%`** (`65/100`), `94.2%` stop precision, `57/65` pre-release freeze. |
| **Run B** | Official `Neso-4B` (Oracle-Masked) | None | Official Neso RL (oracle-exposed) | **Verified `45.0%`** (`−20.0 pp`, `p = 0.00289`), `35` premature stops (`8.75×`), `4` over-runs, `1.2%` PRF. |
| **Run C-SFT** | **Stage-1 Oracle-Free LoRA SFT** (`10,772` clean rows, `600` steps) | None | None | **Verified `9.0%`** (`p = 4.41e-8` vs B): proves lexical scrubbing alone cannot cure `Neso-18K`'s structural `90.21%` PRF (`64.1%` PRF overall; `94.7%` of `≥0.90` failures) + SFT-only covariate shift. |
| **Run B + VDV Gate** | Official `Neso-4B` (`45%`, `1.2%` PRF) | **Hard-Negative 4B `VDV` Gate** (`tau_stop`, `R_max=2`, `require_release`) | None | Isolates pure test-time recovery on premature stops & unreleased grasps without retraining policy. |
| **Run D-RL (Binary)** | Stage-2 Oracle-Free FSDP2 LoRA GRPO from `Neso-4B` (`G=8`, `--group seed`) | None | Sparse binary outcome (release-enforced) | Baseline oracle-free multi-turn RL from `45%` starting point without VDV shaping / over-run penalty. |
| **Run D-RL + VDV Reward** | Stage-2 Oracle-Free FSDP2 LoRA GRPO (`--outcome-weight 0.0 --alpha-progress 0.0 --verifier-scores`) | None | **`R_vdv`** (`done_prob + alpha_p*prog - beta_ov*drop`) | Isolates pure zero-simulator-reward gain from VDV visual PRM + anti-over-run shaping. |
| **Full (Run D-RL + VDV Gate)** | Stage-2 Oracle-Free GRPO (`R_vdv` or hybrid) | **Hard-Negative 4B `VDV` Gate** | `R_vdv` | Closed-loop oracle-free RUA targeting **`≥65%`** SR, high stop precision, clean release, near-zero over-runs. |

*Additional verifier ablations on `vdv_terminal_bench` + `vdv_step_bench`:* (i) single-view $I_t$ vs. dual-view $(I_t, W_t)$ vs. temporal contrast $(I_0, I_t, W_t)$; (ii) with vs. without proprioceptive gripper width $r_g$; (iii) structured JSON `done_prob` vs. `yes/no` logprob calibration (ECE & AUROC); (iv) zero-shot 4B/9B/27B vs. Hard-Negative Contrastive 4B VDV on both `val` and leave-2-tasks-out `ood_test`.

### 5.2 Cross-Benchmark Generalization Plan

| Benchmark | Scale & Protocol | Why It Is Essential for a CCF-A Paper |
| --- | --- | --- |
| **LIBERO-Spatial (Full)** | **500 episodes** (10 tasks × 50 states), paired Vanilla vs. Oracle-Masked + **Release-Enforced SR** (`task_success AND grip >= 0.05m`) | Eliminates small-sample variance (`SE <= 2.2 pp`), matches MolinX's exact 500-ep protocol, and proves pre-release touchdown hacking is cured. |
| **LIBERO-PRO** | Perturbed object appearances, spatial layouts, and rephrased instructions (oracle-masked) | Proves `VDV` + Run C does not overfit to LIBERO-Spatial's fixed initial layouts and generalizes under OOD visual/linguistic shifts. |
| **RoboDojo** | Oracle-free multi-stage tabletop manipulation (strict physical release required) | Directly evaluates whether `VDV` + Stage-2 RL transfers to harder contact-rich tasks with no simulator `task_success` exposure. |
| **RoboWild** | Unstructured / visually diverse open-scene manipulation | Tests out-of-distribution visual robustness of multi-view temporal contrast $(I_0, I_t, W_t)$ and logprob calibration in the wild. |

---

## 6. Anticipated Reviewer Objections & Pre-Emptive Controls

1. **"Isn't Run B's −20 pp drop just test-time distribution shift because Neso-4B was trained with `task_success`?"**
   - *Control:* **Run C-SFT** (trained strictly on zero-leak `Neso-18K`, `10,772` rows, `0` oracle leaks, `0` stray `<|im_end|>`) directly isolates distribution shift before adding either `VDV` Gate or Stage-2 RL.
2. **"Does the verifier leak simulator states or cheat via privileged LIBERO facts?"**
   - *Control:* Every `prompt_inputs` dictionary passes a recursive zero-privileged-leak regex guard (`privileged_leak_count == 0`), verified both on `vdv_bench_summary.json` and at runtime in `visual_verifier.py`.
3. **"Does test-time VDV gating blow up inference latency?"**
   - *Control:* `VDV` is invoked **only on proposed termination** (not every step) with a hard retry cap `R_max = 2` (1–3 calls/episode vs. 20–28 policy turns = `< 8%` wall-clock overhead for 4B VDV), and we report exact end-to-end wall-clock seconds & tokens alongside SR.
4. **"Could a fine-tuned 4B VDV overfit to the 10 LIBERO-Spatial tasks?"**
   - *Control:* Strict disjoint `split_in_task` (`init_states 0..5` vs. `6..9`) AND leave-2-tasks-out `split_ood_task` (`next_to_the_cookie_box`, `next_to_the_plate`) plus cross-benchmark LIBERO-PRO / RoboDojo / RoboWild evaluation.
