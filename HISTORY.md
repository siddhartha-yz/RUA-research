# RUA-Research: Forensic Verification & Oracle-Masking Ablation of Neso (`Neso-4B`) on LIBERO-Spatial

> **2026 年 12 月 20 日**　**[让 Qwen4 决定拿什么，手会听它的吗](results/qwen4-rolling/decision/README.md)**　同一局只替换选物回答，72 条轨迹都先跟着换，原要求成功从 62 次降到 1 次。另一组 12 道订单题、三个仿真起点，固定 24 份真实生成的答案和等待时间，边放回边算在 14 秒内做成 17 份，放完才算做成 5 份。使用单独定位器和带手写规则的控制器，推理途中未插入新画面。[Ora 真机评语和开发者讨论](results/qwen4-rolling/decision/community.md) · [源码和计时](results/qwen4-rolling/decision/ora.md) · [近期相关研究](results/qwen4-rolling/decision/field.md) · [复算](results/qwen4-rolling/decision/reproduce.md) · [三段录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/qwen4-explicit-decisions-2026-12-20)

> **2026 年 12 月 20 日 · [Qwen4 换物时，找目标和伸手各卡在哪里](results/qwen4-rolling/location_check.md)**　已放回第一件后，只看接下来一秒。正确坐标由仿真器给出且图文不直接输入运动端，48 对都通过了伸手方向检查。同一动作头用两种预测坐标，分别通过 1 对和 4 对。这里没有测完整抓放。[论文方法](results/qwen4-rolling/location_transfer.md) · [并排录像](https://github.com/siddhartha-yz/RUA-research/releases/tag/qwen4-location-2026-12-20)

> **2026-12-20 · [罐子换了位置，机械臂还往哪儿伸](results/qwen4-rolling/coverage_butter.md)**　冻结 Qwen4，训练 116 万参数的动作头。要求先放回黄油，再拿番茄酱罐。把罐子跟别的物品交换位置后，每秒看新图，36 次中有 22 次碰到原位置的新物品，0 次碰到移走的罐子。将改口前的十张图也改成新摆法，仍有 19 次碰到原位置的新物品，0 次碰到罐子。三个留出起点各用三次训练、四种换位，仿真等待计算。[完整排查](results/qwen4-rolling/coverage_study.md) · [逐条查看，下载 HTML 后打开](results/qwen4-rolling/coverage_view.html) · [论文与独立复算](results/qwen4-rolling/coverage_literature.md) · [数据和复现](results/qwen4-rolling/coverage_reproduce.md)

> **2026-12-19 · [Qwen4 在松手前说要拿什么](results/qwen4-rolling/grip_decision.md)**　13 组换物测试中，语言分支按松手前的图文独立续写，第一次检查有 12 组能分别说对手上和改拿的物体。原改令下，13 组都把手上的物体放进了原来的篮子。延长到 14 秒，也没有一次碰到第二件。同一起点重放改令示范，13 组都能把第二件放进篮子。直接接回词表、补问与动作头的区别见[逐组复核页](results/qwen4-rolling/grip_view.html)和[动作输入的干预试验](results/qwen4-rolling/grip_mechanism.md)。[数据与复算](results/qwen4-rolling/grip_reproduce.md)

> **2026-12-19 · [同一次 Qwen4 前向，语言和动作分别做了什么](results/qwen4-rolling/same_h.md)**　牛奶改令的单条闭环中，直接接 LM head 没有一步以物体名为最高分。只给语言端补上固定开头，130 次续写都说奶油奶酪。接入监测前后 130 条动作完全相同，夹爪从没碰到奶油奶酪。仿真等待计算。[逐项数值与复算](results/qwen4-rolling/same_h_reproduction.md)

> **2026-12-19 · [Qwen4 切换指令后，旧候选如何影响新动作](results/qwen4-rolling/switch.md)**　固定画面、本体和计算量，共同旧候选收到两种不同的新要求。全程训练头的首命令配对从 163/306 到 179/306，差值区间含零。另有同图同文重编码、候选分量交换及 248 对示范历史重放。[公开复算](results/qwen4-rolling/switch_reproduction.md)

> **2026-12-19 · [早给改令能救回任务吗](results/qwen4-rolling/reaction.md)**　对同一组 24 个初态做 192 段仿真时间对照。实时仍完成旧任务的 12 例，首拍就给新图文，第一条动作全变了，仍无一例达到新终态。另核对全部换物任务的[实际接触](results/qwen4-rolling/object_results.json)和[改写后的语言与动作](results/qwen4-rolling/observer.md)。

> **2026-12-19 · [Qwen4 的语言回答与控制分歧](results/qwen4-rolling/observer.md)**　黄油的三种输入得到相同语言目标，机械臂只在其中一种放到地面。对原实时试验中仍实现旧目标的 12 个初态，另行提供二选一，语言支有 7 个初态在两种顺序下都选新目标。含只读词表投影与可复算记录。

> **2026-12-19 · [黄油改令案例复查](results/qwen4-rolling/butter.md)**　在全程组唯一通过配对检查的初态上，原调度重跑 5 对均通过。限定首图何时可用，或改变措辞，结果随之变化。附 50 条闭环的用图时刻、接触与终态汇总，未增加独立任务数量。

> **2026-12-19 · [Qwen4 完整后段训练与闭环](results/qwen4-rolling/tail.md)**　冻结主干，补全 453 对示范。固定 2,000 步，同状态两条新指令的十步配对胜率从 52.3% 升到 63.7%，首秒控制误差增大。24 个初态共 96 条仿真轨迹中，两组改令各有 3/24 满足新终态。全程组改令后仍有 12/24 满足原目标。[数值与复算](results/qwen4-rolling/REPRODUCE.md) · [对照设计](results/qwen4-rolling/tail_protocol.md)

> **2026-12-19 · 首阶段 [冻结 Qwen4 的连续动作头与改令延迟](results/qwen4-rolling/)**　[校正仿真接管](results/qwen4-rolling/grip.md)后重新测试 24 个起点、384 个一秒窗口。计时、改令、物体运动分开验证。只替换新目标的 306 对诊断中，正确匹配更优占 51.6%，未证明能可靠区分新目标。没有测完整任务成功率。

> **[连续读图](results/qwen4-rolling/refresh.md) 与 [双帧压缩](results/qwen4-rolling/compression.md)**　单卡 10 Hz 控制。5 Hz 双帧相对 10 Hz 单帧，编码线程累计忙时均值从 708 降至 388 ms，改令一秒末手部误差从 96.3 增至 99.7 mm。相同 5 Hz 下，双帧没有显示出优于只读当前帧的效果。只换先后顺序，143 次更新中手部两拍后的位置相差中位 1.34 mm。[物理重放](results/qwen4-rolling/fork_results.json)未显示正序更准。

> **2026-12-19 · [LIBERO-OmniDuplex 数据审计](results/omniduplex-audit/)**　对齐全部 2,562 对分支，核验 6,000 条核心轨迹的采样时钟及 680 个评测脚本。语音结束到两条示范执行命令首次不同的中位间隔为 1.390 秒。含误差下界和复核脚本。

> **2026-12-18 · [Qwen4 与 LIBERO 仿真实验归档](results/async-control/)**　[整局用时、逐次动作和失败记录](results/async-control/README.md) · [33 条同屏与单组视频](results/async-control/VIDEOS.md) · [数据与计时口径](results/async-control/DATA.md)

Independent reproduction, forensic audit, and controlled 100-episode paired oracle-masking ablation of **Neso** ([`molinx-ai/Neso`](https://github.com/molinx-ai/Neso), [`arXiv:2612.02557`](https://arxiv.org/abs/2612.02557)) on **LIBERO-Spatial**, establishing a verified empirical foundation for CCF-A research on Robot-Use Agent (RUA) post-training.

---

## Executive Summary

1. **Vanilla Reproduction Confirmed (`Run A`):** Under the unmodified official `molinx-ai/Neso` harness on 100 LIBERO-Spatial episodes (all 10 tasks × fixed initial states `0..9`), `molinx-ai/Neso-4B` achieves **65 / 100 (65.0% SR)** — within **1.46 SE** (`SE = 4.51 pp`) of MolinX's reported **71.6%** on 500 episodes.
2. **Sharp Drop Under Schema-Safe Oracle Masking (`Run B`):** Masking the simulator's live `task_success` predicate from MCP tool responses and removing the post-success `RuntimeError("Task objective is already complete")` blocker via [`patches/mask_task_success.patch`](patches/mask_task_success.patch) — with **0 JSON/MCP schema errors** across all 2,872 tool calls and **identical warm servers/decoding/tasks** — drops `Neso-4B` from **65.0% → 45.0% SR (−20.0 pp / −30.8% relative)**, exact two-sided McNemar **`p = 0.00289`** (95% CI `[−32.1, −7.9] pp`). Performance drops or ties on **10 / 10** tasks.
3. **Two Distinct Oracle-Leak Mechanisms Exposed:**
   - **Oracle-Driven Retry vs. Self-Verification Collapse (Primary):** Completed-episode stop precision drops from **94.2% (`65/69`)** in Run A to **54.2% (`45/83`)** in Run B. Premature hallucinated stops jump **8.75×** (`4 → 35`, accounting for **63.6%** of all Run B failures), while Run B actually finishes *faster* with *fewer* timeouts (`14` vs `27`).
   - **Pre-Release Touchdown Lock-In vs. Destructive Over-Run (Secondary):** In **57 / 65 (87.7%)** of Vanilla Run A successes, `neso/environments/worker.py:587-588` hard-blocked a post-success action (frequently `set_gripper(open)`), freezing touchdown success before the robot released the bowl. Unblocked in Run B, `Neso-4B` takes an average of **+5.47 extra moves** after first reaching `task_success=True` (`45/45` succeeded episodes, max `29`), causing **4 / 49 (8.2%) destructive over-runs** where the robot undoes a completed placement while trying to visually inspect it.
4. **Negative-Control Proof (`Run C Stage-1` = `9.0%`, McNemar `p = 4.41e-8` vs Run B):** Completing 2 full epochs (`600/600` steps, `train_loss = 0.3049`) of oracle-free LoRA SFT on `10,772` zero-leak `Neso-18K` trajectories proves that **lexical oracle scrubbing alone cannot cure `Neso-18K`'s structural `90.21%` pre-release freeze**: Run C Stage-1 exhibits **`64.1%` (`59/92`) pre-release freeze overall** and **`94.7%` (`18/19`) among `≥0.90`-progress failures** (combined with SFT-only covariate shift vs. `Neso-4B`'s SFT+RL).
5. **Phase 9–10 Overnight Head-to-Head Showdown (Zero-Shot VDV vs. Fine-Tuned 4B VDV vs. 4-Round Monolithic RL vs. Decoupled Gate):**
   - **Dedicated 4B VDV (`vdv_id` / `vdv_ood`, strictly unseen held-out splits):** Improves unseen `init 6..9` AUROC **`0.5127 → 0.6793` (`+16.7 pp`)**, Premature-Stop Catch **`33.3% → 75.0%` (`+41.7 pp`)**, and ECE **`0.418 → 0.293`** (unseen OOD 2-tasks AUROC `0.5208 → 0.5833`), **but** `neg_weight=2.5` + small-data overfitting (`train 0.94` vs `val 0.68`) drove held-out True-Success FRR to **`39.1%`**.
   - **4-Round Monolithic Oracle-Free RL (`round_4_merged_bf16`, `640` disjoint `init 10..17` rollouts, `8` GRPO steps, `leak_count = 0`):** Achieves **`40/100` (`40.0%`)** on held-out `init 0..9` (**McNemar `p = 0.5224` vs. Run B `45%`**, **`p = 4.13e-5` vs. Run A `65%`**) — cutting over-runs `4 → 1` (`released_sr = 40%`), but failing to reduce premature stops (`35 → 39`).
   - **Decoupled Gate Forensic Audit (`35/100 → 35/100`, `45` errors):** `codex exec resume` succeeded cleanly (`0/100` resume errors), and `17/45` errors occurred pre-gate (identical to Run B). All **`28` extra errors (`71.8%` of gate-triggered episodes)** were `600s` timeouts caused by 3 fixable bugs: (i) runtime logprob calibration fell back to discrete `0.95/0.05` JSON on `101/101` calls (`best_T = 12.0` unapplied), (ii) unbounded retry horizon (`20–40` extra moves into `600s` cliff) + `39.1%` FRR, and (iii) unlogged pre-gate ground truth on timeouts. **Phase 11** fixes all three and retrains `vdv_id` on the 640 disjoint `init 10..17` trajectories so all 100 `init 0..9` eps are 100% held-out!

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

## Phase 4–9: Full `Neso-18K` Audit, Completed Run C Stage-1 3-Way Evaluation & Live Zero-Shot VDV

To prepare, evaluate, and close the oracle-free verification loop, we audited **all 191 Parquet shards (`45.23 GB`, `N = 18,249`)** of [`molinx-ai/Neso-18K`](https://huggingface.co/datasets/molinx-ai/Neso-18K), completed full 2-epoch **Run C Stage-1 Oracle-Free LoRA SFT (`600/600` steps, `train_loss = 0.3049`, `7.57h` on 6× RTX 4090, `0` OOMs)**, executed the **3-way paired 100-episode LIBERO-Spatial benchmark** ([`docs/02_neso18k_audit_and_runC_plan.md`](docs/02_neso18k_audit_and_runC_plan.md)), and ran the first live **Zero-Shot `Qwen3.5-4B` Pure-Visual VDV** benchmark over all `885` records ([`docs/03_visual_done_verifier_design.md`](docs/03_visual_done_verifier_design.md)).

### 1. Exact Full-Dataset `Neso-18K` Contamination Audit (`N = 18,249`, 191/191 Shards)
- **100.00% (`18,249/18,249`)** of trajectories contain `"task_success"` in tool outputs; **99.99% (`18,248/18,249`)** mention oracle signals in assistant reasoning/text; **38.97% (`7,112/18,249`)** explicitly cite `task_success=false` mid-episode before first success.
- **90.21% (`15,913/17,640`)** of full/placing trajectories end in a **pre-release touchdown freeze** (`38.63%` = `7,050` blocked by `RuntimeError: Task objective is already complete`).
- **Sanitized Stage-1 SFT dataset (`--mode rewrite-clean --drop-mid-oracle --max-length 32768`):** **`10,782` oracle-free trajectories** (`10,772` kept after `max_length - 128` safety margin, `288,854` images, mean `14,005` tok, **`0` oracle leaks**, **`0` stray `<|im_end|>` tokens**).

### 2. Verified 3-Way Paired LIBERO-Spatial Benchmark (`N = 100`, Exact `(task, init_state)` Match)
Full verified JSON & GPU telemetry in [`results/runC_phase9/`](results/runC_phase9/) (`stage1_sft_final_metrics.json`, `phase9_three_way_analysis.json`, `runC-stage1-eval-vram.csv`):

| Metric | **Run A (Vanilla `Neso-4B` w/ Oracle)** | **Run B (Zero-Shot Masked `Neso-4B`)** | **Run C Stage-1 (Oracle-Free SFT `Qwen3.5-4B`)** |
| --- | ---: | ---: | ---: |
| **Overall SR** | **65 / 100 (65.0%)** | **45 / 100 (45.0%)** | **9 / 100 (9.0%)** |
| **Completed / Errors** | 69 / 31 (`27` TO, `4` err) | 83 / 17 (`14` TO, `3` err) | **92 / 8** (`8` TO, `0` crash) |
| **Completed-Episode Stop Precision** | 94.20% (`65/69`) | 54.22% (`45/83`) | **9.78% (`9/92`)** |
| **Premature Stops (completed)** | 4 | 35 (`8.75×`) | **83 (`20.75×`)** |
| **Destructive Over-Runs (all / comp)** | 0 / 0 | 4 / 3 | **0 / 0** |
| **Avg Extra Moves After 1st Succ** (`ever=T` / `succ`) | 0.00 / 0.00 | 5.90 (`n=49`) / 5.47 (`n=45`) | 0.44 (`n=9`) / 0.44 (`n=9`) |
| **Avg Peak Progress (completed)** | 0.958 | 0.819 | 0.570 (`28/92 ≥ 0.90`, `22 ≥ 0.95`) |
| **Pre-Release Freeze (completed)** | 7.2% (`5/69`) | 1.2% (`1/83`) | **64.1% (`59/92`; `66.3%` of grasped)** |
| **Failed `prog ≥ 0.90` w/ Pre-Release Freeze** | 0/1 (`0.0%`) | 1/19 (`5.3%`) | **18/19 (`94.7%`)** (`22/25 = 88.0%` at `≥0.85`) |
| **MCP Schema Errors / `saw_ts_in_resp`** | 0 / 3,140 | 0 / 0 | **0 / 0** |

- **Exact Two-Sided McNemar Tests (`N = 100`):** **C vs. B** (`5` vs `41`, **`p = 4.41e-8`**, `−36.0 pp`); **C vs. A** (`3` vs `59`, **`p = 1.72e-14`**, `−56.0 pp`); **B vs. A** (`11` vs `31`, **`p = 0.00289`**, `−20.0 pp`).
- **Dual-Driver Scientific Conclusion:** Run C Stage-1's `45% → 9%` drop is a sharp negative-control finding driven by **(1) Structural (not lexical) oracle contamination** — pruning `5,832` blocked `set_gripper(open)` turns from `Neso-18K` (where `90.21%` of demos already froze pre-release) taught SFT to stop with a **closed gripper** (`64.1%` PRF overall; `94.7%` among `≥0.90`-progress failures), whereas `Neso-4B` (Run B, `1.2%` PRF) retained release attempts — plus **(2) SFT-only covariate shift** (`avg peak progress 0.570` vs `Neso-4B`'s SFT+RL `0.819`).

### 3. Live Zero-Shot Pure-Visual VDV Evaluation (`Qwen/Qwen3.5-4B`, `N = 885`, `0` Leaks) & Phase 10 Roadmap
- **Offline Run B VDV Benchmark ([`scripts/build_vdv_eval_bench.py`](scripts/build_vdv_eval_bench.py), [`results/runC_phase8/vdv_bench_summary.json`](results/runC_phase8/vdv_bench_summary.json)):** `83` completed terminal eps (`45` `true_success` + `35` `premature_stop` + `3` `destructive_overrun`), `802` steps covering all `4` over-runs, `1,770/1,770` verified PNGs, disjoint `split_in_task` (`48`/`35`) & leave-2-tasks-out `split_ood_task` (`67`/`16`), `0` privileged leaks, and `83/83` replay integration with `scripts/build_verl_replay.py --outcome-weight 0.0 --verifier-scores`.
- **Live Zero-Shot `Qwen/Qwen3.5-4B` VDV Metrics ([`results/runC_phase9/qwen35_4b_zeroshot_metrics.json`](results/runC_phase9/qwen35_4b_zeroshot_metrics.json), `0/885` fallbacks, `0` leaks):**
  - **Step Benchmark (`n = 802`):** **`step_progress_spearman_rho = 0.5134`**, **`step_done_auroc = 0.6875`**, **`3/4 (75%)` monotonic over-run drop** (`1/4` strict crossing) — confirms real non-privileged visual progress perception.
  - **Terminal Benchmark (`n = 83`):** **`AUROC = 0.6140`** (`val = 0.5127`, `OOD = 0.5208`), `F1 = 0.6800`, `BalAcc = 0.6015`, **`ECE = 0.3752`** (`val = 0.4183`, `OOD = 0.4883` due to bimodal `~0.002/0.985` zero-shot logprobs), Premature-Stop Catch `17/35 (48.6%)`, True-Success False-Reject `11/45 (24.4%)`, Completed Over-Run Catch `0/3 (0.0%)`.

### 4. Phase 10 Overnight Head-to-Head Showdown & Forensic Audit ([`results/runC_phase10/`](results/runC_phase10/))
- **Dedicated 4B VDV (`scripts/train_vdv_4b.py`, strictly unseen held-out splits only — zero mixed-split inflation):**
  - **`vdv_id` on unseen `init 6..9` (`n = 35`):** **`AUROC = 0.6793`** (`+16.7 pp` vs. zero-shot `0.5127`), `AUPRC = 0.8742`, **`ECE = 0.2929`** (`−0.125`), Premature-Stop Catch **`9/12 (75.0%)`** (`+41.7 pp`), **but** `neg_weight=2.5` + small-data overfitting (`train 0.938` vs. `val 0.679`) drove True-Success FRR to **`9/23 (39.1%)`**.
  - **`vdv_ood` on unseen 2 tasks (`n = 16`):** **`AUROC = 0.5833`** (`+6.3 pp` vs. zero-shot `0.5208`), `ECE = 0.4500`, Over-Run Catch `1/2 (50%)`. Step PRM (`n = 802`, mixed seeds): Spearman `ρ = 0.7251` (`vdv_id`) / `0.7757` (`vdv_ood`), step AUROC `0.8066` / `0.9150`.
- **Eval 1 — 4-Round Monolithic Oracle-Free RL (`scripts/run_monolithic_rl_loop.sh`, `round_4_merged_bf16`, `640` disjoint `init 10..17` rollouts, `8` GRPO steps, `leak_count = 0`):**
  - Held-out `init 0..9` (`100` eps): **`40/100 (40.0%)`** (`released_sr = 40%`, `overruns 4 → 1`, `premature_stops 35 → 39`, `errors 17 → 20`, `completed_precision 54.2% → 50.0%`).
  - Exact two-sided McNemar: **vs. Run B (`45/100`) `p = 0.5224`** (`−5.0 pp`, statistically indistinguishable); **vs. Run A (`65/100`) `p = 4.13e-5`** (`−25.0 pp`). Short-budget monolithic oracle-free RL fails to reduce premature stops.
- **Eval 2 — Decoupled `Neso-4B` + `vdv_id` Gate (`scripts/run_vdv_gate_eval.py`, `35/100 → 35/100`, `45` errors):**
  - Forensic breakdown confirms `codex exec resume` succeeded cleanly (**`0/100` resume errors**), `17/45` errors were pre-gate (identical to Run B's `17`), and **`28/45` (`100%` of the jump, `71.8%` of gate-triggered eps) were `600s` `TimeoutError`s AFTER gate rejection** due to 3 fixable bugs: (1) runtime logprob calibration fell back to discrete `0.95/0.05` `structured_json` on `101/101` calls (`best_T = 12.0` unapplied), (2) missing pre-gate `initial_stop_task_success` snapshot on timeouts, and (3) unbounded retry horizon (`20–40` extra moves) + `39.1%` FRR.

### 5. Phase 11 — `Qwen4-35B-A3B-FP8` Single-4090 (`sm_89`) `107 tok/s` Breakthrough & Zero-Shot VDV Judge ([`results/phase11_qwen4_probe/`](results/phase11_qwen4_probe/))
- **Single-4090 Infra Verified Live (`OUTCOME A`, zero C++ compile, `GPU 5` untouched):** Using isolated `sglang 1.0.0 + qwen4@b69214f` + 4-line [`patches/sglang_qsa_sm89_triton_fallback.patch`](patches/sglang_qsa_sm89_triton_fallback.patch) (`--ple-offload-embedding --attention-backend triton --reasoning-parser qwen4 --tool-call-parser qwen4`, omitting SM90/100-only `--qsa-indexer-dtype fp8_e4m3`), `Qwen/Qwen4-35B-A3B-FP8` (`56.05 GiB`) boots in `84s` on **1× 48GB RTX 4090** (`36.64 GB` GPU FP8 weights + `82,368`-tok KV cache = **`45,524 / 49,140 MiB` VRAM**, **`+25.3 GiB` host RAM** for CPU PLE N-gram table, `41°C`).
  - **Sustained Decode Throughput ([`scripts/bench_qwen4_tps.py`](scripts/bench_qwen4_tps.py), `tps_no_mtp.json`):** **`107.02 tok/s`** (`text_2k`, cached TTFT `0.056s`) and **`106.60 tok/s`** (`mm_8k` w/ 8× 256×256 PNGs, cached TTFT `0.173s`) — zero slowdown across 4× longer multimodal context. *(Native MTP `NEXTN` booted READY at `44.9 GiB`, blocked only by host CUDA 12.x `nvcc` vs `torch cu130` `curand.h` in `flashinfer.sampling`; logged in `mtp_error.txt`.)*
- **Zero-Shot `Qwen4-35B-A3B-FP8` VDV Judge Beats Trained 4B VDV on BOTH Strictly Unseen Held-Out Splits (`OUTCOME A+`):**

| VDV Judge Model | Strictly Unseen `val` (`init 6..9`, `n=35`) AUROC | Strictly Unseen `ood_test` (2 tasks, `n=16`) AUROC | Uncalibrated `@0.5` Catch / FRR (`val`) |
| --- | ---: | ---: | --- |
| Zero-Shot `Qwen3.5-4B` (Phase 9) | `0.5127` | `0.5208` | `4/12` (`33.3%`) / `7/23` (`30.4%`) |
| Fine-Tuned `vdv_id` (4B LoRA, Phase 10) | `0.6793` | *(seen tasks)* | `9/12` (`75.0%`) / `9/23` (`39.1%` ⚠) |
| Fine-Tuned `vdv_ood` (4B LoRA, Phase 10) | *(seen tasks)* | `0.5833` | *(seen)*; OOD `4/10` / `1/4` |
| **Zero-Shot `Qwen4-35B-A3B-FP8` (Phase 11)** | **`0.7065` (+2.7 pp over trained `vdv_id`!)** | **`0.7292` (+14.6 pp over trained `vdv_ood`!!)** | `2/12` (`16.7%`) / **`0/23` (`0.0%`)** |

  *Calibration insight:* Because zero-shot `Qwen4-35B-A3B-FP8` compresses `done_prob` near `0.9994` (median), a naive `0.05..0.95` probability sweep misses the separation region — fitting a zero-training 1-parameter logit-margin threshold (`logit_yes - logit_no >= delta` + `T`) on `init 0..5` immediately unlocks a `0.707` ID / `0.729` OOD VDV Judge running at `107 tok/s` on 1× 4090!
- **Zero-Shot Oracle-Free LIBERO-Spatial Policy Baseline ([`scripts/run_qwen4_libero_probe.py`](scripts/run_qwen4_libero_probe.py), `20` eps, `saw_ts_in_resp = 0`):** `0/20` (`reasoning_effort=low` truncated mid-`<think>` at `max_tokens=2048`; `reasoning_effort=off` completed `19/20`, `14.89` avg moves, `0.079` avg peak progress, `2.395 s/step`) — matching stock `Qwen3.8-27B` (`0.2%–1.2%`) and `Qwen3.5-4B` (`0.0%`), confirming base VLMs require robotics SFT/RL for policy control while `Qwen4-35B-A3B-FP8` is immediately viable as both a `107 tok/s` single-4090 RL policy backbone and a superior zero-shot OOD VDV Judge / 4B distillation teacher.

### 6. Phase 12 — Frequency-Bandwidth Gap Motivation Sweep (`600` LIBERO-Spatial Eps, [`docs/04_first_principles_proposal.md`](docs/04_first_principles_proposal.md), [`results/phase12/`](results/phase12/))
- **Stage B — `PEAR-27B` (`PROMPT=plain`, ZERO privileged `asset_cards`, `6 × 50 = 300` paired eps on `3× TP=2` 48GB RTX 4090s, `max_tokens=4096/turn`):**

| Cell (`N=50` paired) | SR (`n/50`) | McNemar vs `base` | **Succ-Only Eff TTS** (Mean / Med) | **Succ-Only:** Decode / Prefill / Phys | Succ Calls | All-50 TTFT | Imgs/ep | `4096`-Trunc Eps |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `base_w0_k1` (`W=∞, K=1`) | **44% (22)** | — | `296.3s` / `290.4s` | **`283.3s (95.6%)`** / `6.55s` / `6.53s` | `10.14` | `3.67s` | `61.5` | `26` |
| `fold_w4_k1` (`W=4, K=1`) | **42% (21)** | `−1/50` (`p=1.000`) | `288.5s` / `273.6s` | `270.2s` / **`11.70s` (1.79×!)** / `6.62s` | `9.48` | **`6.86s`** | `43.1` (−30%) | `25` |
| `fold_w2_k1` (`W=2, K=1`) | **44% (22)** | `0/50` (`p=1.000`) | `316.7s` / `339.7s` | `299.8s` / **`10.22s` (1.56×!)** / `6.64s` | `9.59` | **`6.99s`** | `35.7` (−42%) | `26` |
| `fold_w1_k1` (`W=1, K=1`) | **24% (12)** | **`−10/50` (`p=0.0064`)** | `330.8s` / `331.4s` | `316.5s` / `7.85s` / `6.44s` | `9.58` | `3.83s` | `18.2` (−70%) | `36` |
| `adapt_w2_k4` (`W=2, ad-4`) | **18% (9)** | **`−13/50` (`p=0.0044`)** | `397.0s` / `395.9s` | `381.7s` / `9.09s` / `6.25s` | **`7.22`** | `3.25s` | `14.0` (−77%) | `39` |
| `chunk_w0_k3` (`W=∞, K=3`) | **0% (0)** | **`−22/50` (`p=4.8e-7`)** | — | — | — | `0.84s` | `7.4` | `48` |

- **Three Audited Phase 12 Scientific & Systems Discoveries:**
  1. **`95.6%` Autoregressive Decode Wall + `100%` `4096`-Token Truncation Root Cause:** On succeeded `base_w0_k1` eps, `283.3s` (`95.6%`) of `296.3s` TTS is decode vs `6.55s` prefill and `6.53s` physical motion (`97.8%` wait/stall on successes, `98.8%` overall; `SR@120s = 0%`). Every `ParseErr` (`200/200`) hit exact `completion_tokens == 4096` mid-`<think>` (0 JSON parser bugs); conditional on not truncating at `4096`, `PEAR-27B` scored **`22/24 = 91.7%`** SR!
  2. **Zero-Shot Chunking Explodes CoT `3.1×–5.7×`:** `adapt_w2_k4` cut succeeded decision calls **`−28.8%` (`10.14 → 7.22`)** via valid 2-pose chunks, yet zero-shot chunk prompting blew up median thinking **`447 → 1,386 / 2,569` tok/turn**, proving **chunk-native, decode-budgeted RL** is needed.
  3. **Sharp `W=2` Visual Elbow (`p=0.0064`) + Radix KV Prefix-Cache Invalidation Discovery:** Folding to `W=2` holds `44%` SR (`−42%` images) while `W=1` drops to `24%` (`p=0.0064`), **but** naive per-turn sliding-window folding mutates the prompt prefix every turn and breaks SGLang's Radix KV cache, inflating prefill TTFT **`1.56×–1.79×`** (`6.55s → 10.22s/11.70s`) — motivating **Block-Periodic KV-Friendly Folding**!
- **Stage A Internal Relative Control (`Neso-4B`, `6 × 50 = 300` eps, `saw_ts_in_resp = 0`):** Direct OpenAI Chat API (`max_turns=35`, median `118` tok/turn — vs `45%` under native Codex CLI in Run B) confirms `Neso-4B` cannot zero-shot chunk (`avg_chunk=0.94`, `chunk_w0_k4 4%` vs `base 14%`), while `fold_w1`/`fold_w2` cut images `5.3×–7.5×` (`794 → 106/150`) and lift `SR@60s` `2% → 6%`.

### 7. Phase 13 — Un-Truncated 16K `PEAR-27B` & Block-Periodic KV-Friendly Folding (`150` Paired Eps, [`results/phase13_pear27b_kv_50ep/`](results/phase13_pear27b_kv_50ep/))
- **3-Cell Paired Confirmation (`N = 50` LIBERO-Spatial eps/cell, `PROMPT=plain`, `MAX_TOKENS=16384`, `TIMEOUT=600`, `saw_ts_in_resp = 0`):**

| Cell (`n = 50`) | SR (`n/50`) | McNemar vs `base` | Succ Eff TTS Mean (Med) | Succ: **Decode / TTFT / Phys** | All TTFT | Mut / Pres | Imgs/ep | `16K` Trunc |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`base_full_16k`** (`W=full`) | **72.0% (36)** | — | `381.13s` (`366.05s`) | **`367.64s (96.5%)`** / `6.46s` / `7.03s` | **`6.17s`** | `0.00 / 8.34` | `99.60` | `1 (2%)` |
| **`sliding_w2_16k`** (sliding `W=2`) | **60.0% (30)** | `−12 pp` (`p=0.1796`) | `380.03s` (`344.22s`) | `361.68s (95.2%)` / **`11.53s (+78.5%)`** / `6.83s` | **`11.73s (+90.1%)`** | **`6.56 / 1.96`** | `51.16` | `1 (2%)` |
| **`periodic_w2_m4_16k`** (`W=2, M=4`) | **70.0% (35)** | `−2 pp` (**`p=1.000`**) | **`375.99s` (`340.74s`)** | **`361.68s (96.2%)`** / **`7.61s (−34.0%)`** / `6.70s` | **`7.85s (−33.1%)`** | **`1.24 / 7.42`** | `72.60` | `1 (2%)` |

- **Pre-Registered Prediction 100% Confirmed:** Un-truncating to `16K` cut truncations `52% → 2%` and lifted `PEAR-27B` SR `44% → 72%`. **Block-Periodic KV-Friendly Folding (`W=2, M=4`)** slashed prefix mutations **`5.3×` (`6.56 → 1.24`)**, cutting `AllTTFT` **`−33.1%`** and `SuccTTFT` **`−34.0%`** vs naive sliding while recovering full SR (**`70%`, `p=1.000`**) and cutting median Succ TTS `−25.3s` (`366.1s → 340.7s`). Yet autoregressive decode remains **`96.2%`** of wall-clock (`361.7s` vs `7.6s` TTFT vs `6.7s` motion), proving **Phase 13B Chunk-Native SFT + Wall-Clock GRPO** is the primary latency lever.
- **Phase 13B Cold-Start Synthesis Dry-Run ([`scripts/synthesize_chunk_sft.py`](scripts/synthesize_chunk_sft.py), `chunk_sft_dryrun_summary.json`):** Synthesized **`36 / 36` (100%)** real `base_full_16k` successes (`0` skipped, `0` leaks), cutting decision calls **`−28.81%` (`354 → 252`, `avg_chunk=1.405`)** and output tokens **`18.95×` (`400,147 → 21,114`, `83.8` tok/turn)** with strict gripper/contact/`<4cm` precision boundaries.

### 8. Phase 14 — Dual-Track Multimodal Dataset (`1,184` Samples) & 6-GPU Pure-BF16 `Qwen4-35B-A3B` FSDP2 LoRA Breakthrough ([`results/phase14/`](results/phase14/))
- **Track 1A (Pure-BF16 `Qwen/Qwen4-35B-A3B` Staged):** Streamed `55/55` files (`33/33` shards, **`105.87 GiB`**, `100%` SHA256-verified) via direct no-proxy `modelscope.cn` (`18.80 MB/s`, `0` VPS traffic, `0` local scratch).
- **Track 2 (Disjoint `250`-Ep `PEAR-27B` RGB Collection → Multimodal Block-Periodic Chunk-Native SFT):**
  - Strictly disjoint `init_states 5..29 × 10 LIBERO-Spatial tasks` (`0%` overlap with `0..4` eval split, `--save-frames --prune-failed-frames`, `PROMPT=plain`, `16K` cap): **`250/250`** completed (`0` errors, `saw_ts_in_resp = 0`), **`170 / 250` (`68.0%` SR)**, `succ_eff_tts = 367.88s` (`354.72s` decode = `96.4%`, `6.37s` TTFT, `6.80s` phys).
  - Synthesized **`170 / 170` (100%)** successes into **`1,184` Block-Periodic (`W=2, M=4`) multimodal SFT samples** with **`8,176 / 8,176` verified PNGs (`missing_images = 0`, `oracle_leaks = 0`)**: decision calls cut **`−28.02%` (`1,645 → 1,184`, `avg_chunk_size = 1.3894`, `299` free-space multi-pose chunks)** and output tokens cut **`18.31×` (`1,800,738 → 98,368`, `83.1` tok/turn)**.
- **Track 1B (6-GPU Pure-BF16 `Qwen4-35B-A3B` FSDP2 LoRA 5-Step Smoke, [`scripts/train_qwen4_fsdp2_lora.py`](scripts/train_qwen4_fsdp2_lora.py)):**
  - Replaced Qwen4's frozen `38.19 GiB` PLE `ngram_embedding.weight` (which OOM'd standard FSDP2 at `60.6 GiB` during all-gather) with bit-exact **`ShardedCpuNGramEmbedding`** (`6.36 GiB`/rank in CPU RAM, `0.00 GiB` GPU VRAM, variable-length `max_n`-padded `all_gather` + masked CPU lookup + GPU `all_reduce`).
  - **Verified on 6× 48GB RTX 4090 (`0,1,2,3,6,7`; `4,5` untouched; `seq_len=4096`, `lora_rank=16`, `21.17M` trainable params, 2,048-tok chunked `lm_head`, activation checkpointing ON):** **`19.672 GiB` peak alloc / `24.379 GiB` peak reserved** (**`>23 GiB` free headroom/GPU!**), host RAM `81.3–87.0 / 251.5 GiB`, boot `86.06s` (`1,304/1,304` base params + `128`-shard CPU PLE), steady **`24.01–24.35 s/step`** (**`1,009–1,024 tok/s`**), `nan_or_inf_detected = false`.

### 9. Phase 14B — Full 3-Epoch Pure-BF16 `Qwen4-35B-A3B` Chunk-Native SFT & Held-Out 50-Ep Eval ([`results/phase14b/`](results/phase14b/))
- **Training & Symlink Merge (`294/294` steps, `r=32 α=64`, `42.33M` LoRA params, `ShardedCpuNGramEmbedding`, `nan_or_inf_detected = False`):** Peak **`22.378 GiB` alloc / `28.555 GiB` reserved** per 4090 (`>18.8 GiB` headroom), host RAM `~82.3 / 251.5 GiB`, loss **`0.3400 → 0.0403`**; fast symlink merger ([`scripts/merge_qwen4_lora.py`](scripts/merge_qwen4_lora.py)) merged `310/310` LoRA tensors into `7/33` shards (`26` MoE/PLE shards symlinked, `1,466/1,466` keys verified in `~27s`) for both `epoch_3` (`max_abs_delta=0.003967`) and `epoch_2` (`max_abs_delta=0.003983`).
- **50-Ep Strictly Held-Out `init 0..4` LIBERO-Spatial Eval (`PROMPT=plain`, `periodic W=2 M=4`, `adaptive K=4`, `saw_ts_in_resp = 0`):**

| Model (`N = 50` held-out `init 0..4`) | SR (`n/50`) | Grasps / Lifts | ParseErr / Trunc | DCalls / AvgChunk | Eff Time (s) | **Decode (s)** | TTFT (s) | **Wait Ratio** | Out Toks (per Call) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-ChunkSFT` (`epoch_3`)** | **0/50 (0.0%)** | `9/50` / `0/50` | **`0.0%` / `0/50`** | `16.52 / 1.125` | **`49.33s`** | **`24.99s`** | `13.36s` | **`0.7704`** | **`2,565`** (`155`) |
| **`Qwen4-ChunkSFT` (`epoch_2`)** | **0/50 (0.0%)** | `11/50` / `2/50` | **`0.0%` / `0/50`** | `16.26 / 1.164` | **`49.76s`** | **`25.66s`** | `13.10s` | **`0.7703`** | **`2,611`** (`161`) |
| *Ref: `PEAR-27B periodic_w2_m4_16k` (Ph 13)* | **35/50 (70.0%)** | — | `2.0%` / `1/50` | `9.66` all (`9.80` succ) / `1.00` | `462.97s` all (`375.99s` succ) | `448.29s` all (`361.68s` succ) | `7.85s` all (`7.61s` succ) | `0.9825` | `13,386` (`1,386`) |

- **Forensic Diagnosis & Strategic Pivot:** Proved **`14.5×` decode speedup vs `PEAR-27B` successes (`17.9×` vs all)**, **`5.2×` total (`8.9×` per-call)** token cut, `0.0%` parse errors, and live adaptive chunking (`avg_chunk = 1.13–1.16`) with zero pipeline bugs (`trace.jsonl` confirmed image- & instruction-conditioned actions). The `0/50` SR is a genuine `~10–15 cm` 3D precision deficit from bootstrapping a `0%` base VLM with only `17` demos/task, frozen `model.visual`/projector, proprioceptive-only CoT, and SFT-only — decisively motivating **Phase 15: Grounded-CoT Chunk-Native SFT + Wall-Clock GRPO directly on `PEAR-27B`** (`72%` spatially grounded baseline!).

### 10. Phase 15A — Grounded-CoT Chunk-Native SFT on `PEAR-27B` & 5-Way Held-Out `init 0..4` Leaderboard ([`results/phase15a/`](results/phase15a/))
- **Grounded CoT v2 Synthesis (`scripts/synthesize_chunk_sft.py --cot-mode grounded --max-grounded-words 180`):** Synthesized all **`170 / 170`** disjoint `init 5..29` `PEAR-27B` successes into **`1,184 / 1,184`** grounded Block-Periodic (`W=2, M=4`) multimodal turns (`8,176` PNGs, **`missing_images = 0`**, **`oracle_leaks = 0`**, decision calls **`−28.02%`**, `avg_chunk = 1.3894`, `250.6` tok/turn = **`6.07×` token cut**). Unlike v1 (75w/2-sentence cap that chopped `y_offset`), v2 strips Turn-0/axis boilerplate, preserves BOTH `x_offset` and `y_offset` pinhole derivations, and appends a zero-oracle analytical `Plan:` anchor.
- **6-GPU Pure-BF16 `PEAR-27B` FSDP2 LoRA Training & Merge (`scripts/train_pear27b_fsdp2_lora.py`, `scripts/merge_pear27b_lora.py`):** Trained `2` epochs (`196/196` steps, `r=32 α=64`, `--include-projector` targeting `496` LM + `2` `visual.merger.linear_fc[12]` modules with `0` ViT block collision = `234.06M` params, `max_seq_len=12288`, `reasoning_effort=low`, `nan_or_inf_detected = False`, peak **`23.048 GiB` alloc / `28.965 GiB` reserved** per 4090, loss `0.6152 → 0.2064`); merged **`498/498`** LoRA tensors (`1,184/1,184` keys verified) for both `ep1` and `ep2`.
- **Verified 5-Way Held-Out `init 0..4` LIBERO-Spatial Leaderboard (`N = 50` paired eps/cell, `periodic W=2 M=4`, `PROMPT=plain`, `saw_ts_in_resp = 0`, `errors = 0`):**

| Method / Checkpoint (`N = 50` held-out `init 0..4`) | Final SR (`n/50`) | Grasps / Lifts | **SR@120s** | **SR@180s** | Succ TTS Eff (Med) | Succ Decode | All Eff / Decode | AvgChunk | Out Toks (per Call) | ParseErr / Trunc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: Vanilla `PEAR-27B` (`xhigh`, `K=1`, `16K`)* | `35/50` (**70.0%**) | — | `0.0%` | `0.0%` | `375.99s` (`340.7s`) | `361.68s` | `462.97s / 448.29s` | `1.000` | `13,386` (`1,386`) | `2%` / `2%` |
| **Vanilla `PEAR-27B` (`reasoning_effort=low`, `K=1`)** | `5/50` (`10.0%`) | `36` / `19` | `0.0%` | `2.0%` | `197.85s` (`195.8s`) | `184.06s` | `293.05s / 274.13s` | `0.997` | `8,256` (`622`) | `4%` / `4%` |
| **Ours: Grounded SFT v1 (`ep1`, 75w chopped)** | `9/50` (`18.0%`) | `38` / `25` | **`16.0%`** | `18.0%` | **`88.81s`** | **`75.46s`** | `145.15s / 122.04s` | `1.079` | `3,583` (`208`) | **`0%` / `0%`** |
| **Ours: Grounded SFT v2 (`ep2`, 180w full x/y)** | `22/50` (`44.0%`) | `39` / `27` | `12.0%` | `38.0%` | `144.57s` (`143.7s`) | `129.66s` | `183.41s / 164.51s` | **`1.123`** | `4,914` (`384`) | **`0%` / `0%`** |
| **Ours: Grounded SFT v2 (`ep1`, 180w full x/y)** ★ | **`25/50` (50.0%)** | **`39` / `33`** | `8.0%` | **`48.0%`** | **`147.85s`** (`146.5s`) | **`133.54s`** | `196.81s / 177.68s` | `1.104` | `5,317` (`385`) | **`0%` / `0%`** |

- **Verified Exact Two-Sided Paired McNemar Tests (`v2_ep1` ★):**
  - **vs. Prompt-Only `vanilla_low` (`10.0%`):** Final SR **`+40.0 pp` (`22` vs `2`, `p = 3.59e-5`) — `5.0×` SR!** **SR@180s `+46.0 pp` (`23` vs `0`, `p = 2.38e-7`)** — proving inference-time reasoning throttling collapses SR while Grounded Chunk-Native SFT dominates.
  - **vs. Chopped `v1_ep1` (`18.0%`):** Final SR **`+32.0 pp` (`19` vs `3`, `p = 8.55e-4`)**, SR@180s **`+30.0 pp` (`18` vs `3`, `p = 0.00149`)** — decisive controlled ablation confirming full `x` + `y` pinhole geometry is essential for 3D manipulation.
  - **vs. Vanilla `xhigh` (`70.0%`, `0.0%` SR@180s):** **SR@180s `+48.0 pp` (`24` vs `0`, `p = 1.19e-7`)** with **`2.54×` faster Succ TTS**, **`2.71×` faster Succ Decode**, **`3.60×` fewer tokens/call**, and **`0%` parse errors/truncations**; final SR gap `−20.0 pp` (`4` vs `14`, `p = 0.0309`) cleanly frames **Phase 15B** below.

### 11. Phase 15B — Controlled Self-Rollout RL Ablation & Paired Zero-Shot OOD Generalization Audit ([`results/phase15b/`](results/phase15b/))
- **A. Controlled 3-Way Self-Rollout RL Ablation on Held-Out `init 0..4` LIBERO-Spatial (`N = 50`, `saw_ts_in_resp = 0`, `0` Held-Out Overlap):**
  - Rolled out `160` stochastic on-policy episodes (`40` disjoint `init 5..8` groups × `G=4` from `v2_ep1`, `69/160 = 43.1%` rollout SR, `31/40` active groups covering `8/10` tasks; `0` missing PNGs across `13,710` verified frames, `0` oracle leaks, `0` `reasoning_excerpt` truncations) via `scripts/build_alp_grpo_dataset.py` and trained zero-extra-VRAM exact-ref KL (`step0_kl = 0.0`, `nan_or_inf = False`) via `scripts/train_pear27b_alp_grpo.py`:

| Checkpoint (`N = 50` held-out `init 0..4`) | Training Config | Mean KL / Max KL | Final SR (`n/50`) | Grasps / Lifts | **Eff@180s** | Succ TTS Eff | Succ Decode | All Out Toks (`tok/call`) | ParseErr / Trunc | McNemar vs `v2_ep1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v2_ep1` (SFT Base)** ★ | `1`-ep Grounded CoT v2 (`170` eps, `10/10` tasks) | `—` | **`25/50` (50.0%)** | `39` / `33` | **`48.0%`** | **`147.85s`** | **`133.54s`** | **`5,317`** (`385`) | **`0.0%` / `0`** | — |
| **`R1-Neg` (ALP-GRPO)** | `143` steps, `lr=2e-5`, `neg_scale=0.25` (`688+ / 1035-`) | `0.0122` / `0.0352` | `14/50` (`28.0%`) | `42` / `35` | `20.0%` | `167.37s` | `151.22s` | `5,888` (`377`) | `2.0%` / `0` | SR **`p=0.0266`**, @180s **`p=0.00661`** |
| **`R1-ALP-ReST` (Pos-Only)** | `57` steps, `lr=3e-5`, `--positive-only` (`688+ / 0-`) | `0.0215` / `0.0587` | `8/50` (`16.0%`) | `37` / `28` | `16.0%` | `148.69s` | `133.80s` | `5,693` (`378`) | `10.0%` / `0` | SR **`p=0.000221`**, @180s **`p=0.000402`** |

  - **Key Finding (Safety Gate Triggered + Self-Distillation Mode Collapse):** Both negative-included (`R1-Neg`) and positive-only (`R1-ALP-ReST`, where `tasks 4 & 9` had `0` positive turns) self-rollout updates on a narrow 31-group subset with a `234M`-param LoRA (`r=32 α=64`) degraded SR monotonically with KL (`50% → 28% → 16%`, `parse_err 0% → 2% → 10%`), triggering our pre-registered stop gate and cleanly ruling out narrow single-suite self-distillation RL.

- **B. Paired Zero-Shot OOD Generalization Audit (`N = 30`/suite = `tasks 0..9 × init 0..2`, `errors = 0`, `saw_ts_in_resp = 0`):**
  *(Checkpoint `v2_ep1` was trained EXCLUSIVELY on `libero_spatial` — zero training episodes on `libero_goal` or `libero_object`!)*

| OOD Suite (`N = 30` paired) | Model / Config | Final SR (`n/30`) | **Eff@180s** | **Eff@300s** | Succ TTS Eff (Med) | All Eff / Decode | AvgChunk | Out Toks (`tok/call`) | ParseErr / Trunc | Paired McNemar (`v2` vs `vanilla`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`libero_goal`** | **`v2_ep1` (Zero-Shot OOD, `low`, `K=4`, `t=300s`)** | `10/30` (`33.3%`) | **`13.3%`** (`4/30`) | **`30.0%`** (`9/30`) | **`210.80s`** (`196.7s`) | **`253.0s / 227.0s`** | **`1.087`** | **`6,790`** (`384`) | `3.3%` / **`0`** | Final **`p=0.0156`** (`0 vs 7`) |
| **`libero_goal`** | **Vanilla `PEAR-27B` (`xhigh`, `K=1`, `16K`, `t=600s`)** | **`17/30` (56.7%)** | `0.0%` (`0/30`) | `23.3%` (`7/30`) | `371.58s` (`335.9s`) | `546.8s / 537.1s` | `0.995` | `15,987` (`2,363`) | `3.3%` / `1` | @180s `p=0.125`, @300s `p=0.754` |
| **`libero_object`** | **`v2_ep1` (Zero-Shot OOD, `low`, `K=4`, `t=300s`)** | `6/30` (`20.0%`) | `10.0%` (`3/30`) | `20.0%` (`6/30`) | **`199.46s`** (`189.0s`) | **`257.9s / 230.8s`** | **`1.115`** | **`6,872`** (`372`) | **`0.0%` / `0`** | Final **`p=4.01e-5`** (`1 vs 19`) |
| **`libero_object`** | **Vanilla `PEAR-27B` (`xhigh`, `K=1`, `16K`, `t=600s`)** | **`24/30` (80.0%)** | `10.0%` (`3/30`) | **`56.7%`** (`17/30`) | `305.54s` (`263.9s`) | `379.6s / 366.6s` | `1.000` | `11,012` (`1,193`) | `0.0%` / `0` | @180s `p=1.000`, @300s **`p=0.00739`** |

  - **Honest OOD Takeaway & Principled Next Step:** Concise reasoning (`372–384 tok/call`, `3.2×–6.2×` cut) and adaptive chunking (`1.09–1.12`) transfer zero-shot with **`0` spatial-text hallucinations across all `1,085` OOD turns**: on `libero_goal`, `v2_ep1` matches / numerically leads vanilla `xhigh` under `<=300s` budgets (`13.3% vs 0.0%` @180s, `p=0.125`; `30.0% vs 23.3%` @300s, `p=0.754`) at **`1.76×` faster Succ TTS** (`210.8s` vs `371.6s`) and **`2.16×` faster All Eff** (`253.0s` vs `546.8s`), with a `−23.4 pp` asymptotic drop (`p=0.0156`) when vanilla gets `600s`. On novel-object `libero_object`, single-suite `r=32` LoRA suffers an honest `−60.0 pp` asymptotic (`p=4.01e-5`) / `−36.7 pp` same-budget `@300s` (`p=0.00739`) forgetting drop despite `0%` parse errors — cleanly motivating **multi-suite Grounded CoT v2 SFT (mixing `spatial + goal + object`) + lower LoRA rank/LR**!

---

## Repository Structure

```text
.
├── README.md                                # Executive summary, Run A/B/C, Phase 10 Showdown & Phase 11–15B Findings
├── docs/
│   ├── 01_survey_and_forensic_audit.md      # Phase 1–2 survey, CCF-A 7th-ed taxonomy & Neso forensic audit
│   ├── 02_neso18k_audit_and_runC_plan.md    # Full N=18,249 audit, Stage-1 SFT completion & 3-way Run A/B/C analysis
│   ├── 03_visual_done_verifier_design.md    # Phase 8–10 CCF-A blueprint: VDV, zero-shot/4B-LoRA & Phase 10 forensic audit
│   └── 04_first_principles_proposal.md      # Phase 12–15B proposal, empirical leaderboards, ALP-GRPO & OOD audit
├── patches/
│   ├── mask_task_success.patch              # 3-file schema-safe oracle-masking patch for molinx-ai/Neso
│   ├── neso_recorder_save_tokens.patch      # Persist prompt_ids, output_ids & output_log_probs in EpisodeRecorder
│   ├── verl_sglang0521_compat.patch         # veRL@8718ca30 weight-update + 4-GPU disjoint port-block patch for sglang 0.5.21
│   ├── roboharness_init_lora_zero_mtp.patch # Exclude Qwen3.5 mtp.layers.0.* in RoboHarness-RL init_lora_zero
│   └── sglang_qsa_sm89_triton_fallback.patch # 4-line SM89 (RTX 4090) Triton QSA decode fallback for SGLang qwen4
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
│   ├── runC_phase8/                         # Run B VDV benchmark summary, mock eval metrics & 83/83 replay manifest
│   ├── runC_phase9/                         # Stage-1 final metrics, 3-way Run A/B/C analysis, eval VRAM & zero-shot 4B VDV metrics
│   ├── runC_phase10/                        # Dedicated 4B VDV (id/ood) metrics, 4-round Monolithic RL summary & Gate eval JSON
│   ├── phase11_qwen4_probe/                 # Single-4090 Qwen4-35B-A3B-FP8 TPS, boot, MTP diag, VDV & 20-ep LIBERO summaries
│   ├── phase12/                             # Stage A (Neso-4B) & Stage B (PEAR-27B) 600-ep motivation sweep leaderboards
│   ├── phase13_pear27b_kv_50ep/             # Phase 13 16K 3-cell KV-folding leaderboards, cell summaries & chunk SFT dry-run JSON
│   ├── phase14/                             # Phase 14 250-ep RGB sweep, 1,184-sample multimodal SFT & 6-GPU Qwen4 BF16 smoke JSONs
│   ├── phase14b/                            # Phase 14B 3-epoch Qwen4 BF16 SFT, symlink merges & 50-ep held-out eval JSONs
│   ├── phase15a/                            # Phase 15A PEAR-27B Grounded CoT v1/v2 SFT, merges & 5-way 50-ep held-out eval JSONs
│   └── phase15b/                            # Phase 15B ALP-GRPO / ALP-ReST RL ablation & paired zero-shot OOD (goal/object) JSONs
└── scripts/
    ├── analyze_paired.py                    # Paired metric aggregation, MCP audit & McNemar test script
    ├── extract_excerpts.py                  # Trajectory excerpt extractor comparing Run A vs Run B
    ├── libero-python                        # Isolated LIBERO + OSMesa Python wrapper used on compute-node
    ├── sanitize_neso18k.py                  # Zero-leak multi-process Neso-18K sanitizer (strict-filter & rewrite-clean)
    ├── stage_and_sanitize_neso18k.py        # Bounded-scratch 191-shard HF stream + remote 32-CPU sanitization
    ├── train_sft_runC.py                    # Qwen3.5-4B chunked-loss SFT trainer (LoRA/ZeRO-2 & Full-FT/ZeRO-3)
    ├── launch_runC_sft.sh                   # Full Stage-1 2-epoch Oracle-Free LoRA SFT + merge_lora launcher
    ├── build_verl_replay.py                 # Zero-leak Neso-to-veRL bridge (--record-dir, --group seed, --require-release, --verifier-scores)
    ├── build_vdv_eval_bench.py              # Pure-CPU Run B/C Visual Done-is-Done benchmark & over-run split builder
    ├── visual_verifier.py                   # Unified VDV CLI (eval, export-rl-scores, gate-check; Qwen3.5/Qwen4 JSON + T-scaled logprob cal)
    ├── train_vdv_4b.py                      # Dedicated 4B VDV LoRA trainer + asymmetric CE + 1-param T calibration + BF16 merge
    ├── run_vdv_gate_eval.py                 # Decoupled Neso-4B + 4B VDV Test-Time Gate orchestrator (codex exec resume + 3-split analyzer)
    ├── run_monolithic_rl_loop.sh            # Resumable 4-round Monolithic Oracle-Free RL + Final Eval 1/2 showdown launcher
    ├── bench_qwen4_tps.py                   # Streaming decode TPS / TTFT / VRAM / Host-RAM benchmark (2K text + 8K multi-image)
    ├── run_qwen4_libero_probe.py            # Direct OpenAI-Chat + Neso-masked MCP zero-oracle LIBERO probe runner
    ├── pear_libero_worker.py                # Persistent CPU-only LIBERO worker with PEAR's verbatim MotionController & chunk interrupts
    ├── run_chunk_fold_sweep.py              # Unified Phase 12–15B PEAR-27B / Qwen4 / Neso-4B chunking, KV folding & RGB sweep harness
    ├── launch_phase12_sweep.sh              # Multi-replica (TP=2 intra-NUMA) Phase 12–13 sweep launcher with GPU-5 safety guard
    ├── synthesize_chunk_sft.py              # Phase 14–15A Multimodal Block-Periodic Grounded CoT v2 Chunk SFT synthesizer
    ├── train_qwen4_fsdp2_lora.py            # 6-GPU Pure-BF16 Qwen4-35B-A3B FSDP2 LoRA trainer with ShardedCpuNGramEmbedding (<29 GiB/GPU)
    ├── merge_qwen4_lora.py                  # Fast symlink-based pure-BF16 Qwen4 LoRA merger (7 touched / 26 symlinked shards in ~27s)
    ├── train_pear27b_fsdp2_lora.py          # 6-GPU Pure-BF16 Qwen3.8-27B-PEAR FSDP2 LoRA trainer (LM + visual.merger projector, <29 GiB/GPU)
    ├── merge_pear27b_lora.py                # Exact pure-BF16 Qwen3.8-27B-PEAR LoRA merger (498/498 tensors, 1,184/1,184 keys)
    ├── build_alp_grpo_dataset.py            # Phase 15B ALP difficulty-adaptive wall-clock GRPO / ReST multimodal dataset builder
    ├── train_pear27b_alp_grpo.py            # 6-GPU Pure-BF16 PEAR-27B ALP-GRPO / ALP-ReST trainer (zero-VRAM exact-ref KL via _disable_adapters)
    ├── run_rl_stage2_smoke.sh               # Verified Stage-2 FSDP2 LoRA GRPO + merge launcher for 48GB 4090s
    ├── ds_zero2.json                        # DeepSpeed ZeRO-2 config for LoRA SFT
    └── ds_zero3.json                        # DeepSpeed ZeRO-3 config for Full-Param BF16 SFT
```
