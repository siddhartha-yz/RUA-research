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

### Zero-Shot VLM Verifier Baseline Plan (Run Once 1 GPU Frees Up)
Using `scripts/visual_verifier.py eval --backend openai --use-logprob-calibration`:
1. **`Qwen/Qwen3.5-4B` (zero-shot):** Baseline 4B VLM verifier (same backbone size as policy).
2. **`Qwen/Qwen3.5-9B` (zero-shot):** Mid-size VLM verifier to measure scaling of visual post-condition accuracy.
3. **`Neso-27B` / `Qwen3.5-27B` (zero-shot teacher):** Strongest zero-shot teacher upper bound for distilling/calibrating the 4B Hard-Negative VDV.

---

## 5. Complete CCF-A Ablation & Cross-Benchmark Evaluation Matrix

### 5.1 Main Policy & Verifier Ablation Matrix (Oracle-Masked Harness)

| ID | Policy Training | Test-Time Gate | Stage-2 RL Reward | Primary Scientific Question Answered |
| --- | --- | --- | --- | --- |
| **Run A** | Official `Neso-4B` (Vanilla Oracle-Exposed) | None (Oracle `task_success` + freeze) | Official Neso RL (oracle-exposed) | Upper-bound reference under leaked simulator oracle (**`65.0%`** verified on 100 eps). |
| **Run B** | Official `Neso-4B` (Oracle-Masked) | None | Official Neso RL (oracle-exposed) | Severity of oracle removal without retraining (**`45.0%`**, `−20.0 pp`, `p = 0.00289` verified). |
| **Run C-SFT** | **Stage-1 Oracle-Free LoRA SFT** (`10,772` clean rows, *active on 6× 4090*) | None | None | Decouples *test-time distribution shift* from *visual verification / release* gap. |
| **Run C-SFT + VDV Gate** | Stage-1 Oracle-Free LoRA SFT | **`VDV` Gate** (`tau_stop`, `R_max=2`, `require_release`) | None | Measures pure test-time recovery gain on premature stops & unreleased grasps. |
| **Run C-RL (Binary)** | Stage-1 SFT + Stage-2 FSDP2 LoRA GRPO (`G=8`, `--group seed`) | None | Sparse binary outcome only | Baseline oracle-free multi-turn RL without VDV shaping / over-run penalty. |
| **Run C-RL + VDV Reward** | Stage-1 SFT + Stage-2 FSDP2 LoRA GRPO (`G=8`, `--group seed`) | None | **`R_vdv`** (`done_prob + alpha_p*prog - beta_ov*drop`) | Isolates gain from oracle-free visual PRM + anti-over-run shaping (zero simulator reward). |
| **Full (Run C-RL + VDV Gate)** | Stage-1 SFT + Stage-2 GRPO (`R_vdv` or hybrid) | **`VDV` Gate** (4B Hard-Negative Contrastive VDV) | `R_vdv` | Full closed-loop oracle-free RUA: high SR, high stop precision, clean physical release, near-zero over-runs. |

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
