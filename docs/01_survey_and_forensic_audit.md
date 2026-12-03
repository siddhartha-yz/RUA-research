# Embodied AI RUA + Post-Training Survey & Forensic Audit of Neso

*Last updated: December 3, 2026 — verified synthesis across literature survey, codebase inspection, and third-party artifact audit.*

---

## 1. Research Framing & Official Venue Taxonomy

### 1.1 CCF 7th Edition Update (Released March 31, 2026)
- **Official CCF-A (AI, 7 conferences):** NeurIPS, ICML, **ICLR (newly added and promoted directly to CCF-A)**, CVPR, ICCV, AAAI, ACL.
- **Downgrade note:** IJCAI was downgraded from CCF-A to CCF-B in the 7th edition.
- **Robotics-top venues (not CCF-A):** ICRA is CCF-B; ECCV is CCF-B; RSS and CoRL (top robot-learning venues globally) are unlisted in CCF.
- **Implication:** Targeting CCF-A requires algorithmic/empirical generality, clean ablations, and falsifiable diagnostic findings rather than single-robot demos alone.

### 1.2 Paradigm Clarification: RUA & Neso
- **RUA (Robot-Use Agent)**, coined by Phillip Isola (MIT, Sept 2026), frames robot manipulation as tool-calling agentic interaction: an LLM/VLM observes RGB(D) frames and proprioceptive state, reasons in language, and emits structured end-effector / gripper tool calls in a closed loop.
- **Key peer RUA works & benchmarks (2026):**
  - Benchmarks & frameworks: *OpenRUA* (`arXiv:2610.02459`; note naming collision between `terminalworld/OpenRUA` and `Open-RUA/uni-robot-agent`), *RobotUse* (`arXiv:2610.04929`), *uni-robot-agent* (`arXiv:2611.01560`), *JustRUA* (`arXiv:2611.16009`), *UniCraft* (`arXiv:2611.26376`), *RoboDojo* (`arXiv:2607.04434`), *RoboWild* (`xlang-ai/RoboWild`).
  - Oct–Dec 2026 RUA RL post-training wave: *CaPtain* (`arXiv:2610.40799`, `waltstephen/CaPtain`), *AgenticRoboRL* (`arXiv:2610.28589`, `xinxinliu-ai/AgenticRoboRL`), *PEAR* (`arXiv:2611.18562`, `mit-han-lab/pear`), *RoboHarness-RL* (`arXiv:2611.32016`, `aim-uofa/RoboHarness-RL`), and *Neso* (`arXiv:2612.02557`, `molinx-ai/Neso`).
- **Premise check:** Neso is **already** an RL-post-trained RUA (not a separate paradigm to be combined with RUA), and is one of five Oct–Dec 2026 RUA RL papers. The real structural opportunity lies in the exposed bottlenecks of current RUA post-training (oracle termination leakage, cross-embodiment distillation collapse, privileged simulator rewards, and token/latency cost).

---

## 2. 2025–2026 Embodied AI / VLA Post-Training Landscape

1. **Online Outcome-Reward RL (GRPO / PPO / RLOO):**
   - *SimpleVLA-RL* (`arXiv:2509.09674`, ICLR 2026), *RL4VLA* (`arXiv:2505.19789`, NeurIPS 2025), *RIPT-VLA* (`arXiv:2505.17016`), *VLA-RL* (`arXiv:2505.18719`), *TGRPO* (`arXiv:2506.08440`), *iRe-VLA* (`arXiv:2501.16664`, ICRA 2025).
2. **Flow-Matching / Diffusion VLA RL:**
   - *Flow-GRPO* (`arXiv:2505.05470`, NeurIPS 2025), *$\pi_{\text{RL}}$* (`arXiv:2510.25889`), *ConRFT* (`arXiv:2502.05450`, RSS 2025), *DSRL* (Wagenmaker et al., `arXiv:2506.15799`, CoRL 2025).
3. **Offline / Advantage-Conditioned & Preference Alignment:**
   - *RECAP / $\pi^*_{0.6}$* (`arXiv:2511.14759`), *GRAPE* (`arXiv:2411.19309`), *CO-RFT* (`arXiv:2508.02219`).
4. **World-Model-in-the-Loop RL & Evaluation:**
   - *VLA-RFT* (`arXiv:2510.00406`), *WorldGym* (`arXiv:2506.00613`, ICLR 2026).
5. **Process / Generative Reward Models (PRM / GRM):**
   - *Robo-Dopamine* (`arXiv:2512.23703`, CVPR 2026) & *Robo-Dopamine 2.0* (`arXiv:2608.15680`).
6. **Test-Time Scaling (TTS) & Self-Correction / Reflection:**
   - *RoboMonkey* (`arXiv:2506.17811`, CoRL 2025), *ReflectVLM* (`arXiv:2502.16707`, ICML 2025).
7. **High-Throughput VLA-RL Systems:**
   - *RLinf-VLA* (`arXiv:2510.06710`, RSS 2026).

---

## 3. Forensic Audit of Neso (`arXiv:2612.02557`, `molinx-ai/Neso`)

### 3.1 Verified Facts & Artifacts
- **Team & release:** MolinX Team (`睦灵科技`, Alibaba DAMO spin-off: Mingxiu Chen, Xin Li, Deli Zhao, with NTU / Tongji collaborators), technical report `arXiv:2612.02557` (Dec 1, 2026).
- **Open artifacts:**
  - Code: `molinx-ai/Neso` (inference/eval, Codex CLI adapter, MCP server, LIBERO & RoboDojo backends, and `neso/environments/tasks/` verifiable task-graph progress evaluator; pinned `third_party/slime` at `b2182cc5`).
  - Weights (Apache-2.0): `molinx-ai/Neso-4B` (base: `Qwen3.5-4B`, ~9.3 GB BF16), `molinx-ai/Neso-27B` (base: `Qwen3.8-27B`, ~55.6 GB BF16).
  - Data (MIT): `molinx-ai/Neso-18K` (~18K successful multi-turn trajectories from Neso-27B RL rollouts).
- **Reported headline numbers (author-reported, verified against repo README):**
  - LIBERO-Spatial: **71.6%** (`Neso-4B`, 21,564 avg tok / 25 steps) vs **70.6%** (`Neso-27B`, 42,001 avg tok / 42 steps).
  - LIBERO-PRO (Spatial): **59.2%** (`Neso-4B`, −12.4 pp) vs **68.2%** (`Neso-27B`, −2.4 pp).
  - RoboDojo zero-shot transfer: **`Neso-27B` achieves 60.0% on General Pick-up alone, 25.1% 3-task average** (Solve Equation, General Pick-up, Stack Bowls); **`Neso-4B` collapses to 8.7% General Pick-up / 2.9% 3-task average**.
  - Training compute: ~1,000 H100-equivalent GPU-hours (run on 32× NVIDIA H20).
  - Consistency with peers: Stock `Qwen3.8-27B` (0.2%) / `Qwen3.5-4B` (0.0%) genuinely fail at RGB-only EEF control (independently confirmed by MIT `PEAR` 1.2% and CUHK `CaPtain` 0.0%); `Neso-27B` (70.6% @ medium, 65k ctx) sits plausibly below `PEAR-27B` (`arXiv:2611.18562`, 85.8% @ xhigh, 256k ctx).

### 3.2 Five Critical Red Flags Exposed by Forensic Audit
1. **Zero Independent Reproductions at Audit Time (Dec 3, 2026):** ~48 hours post-release, 0 third-party eval logs, 0 forks/issues, and <20 HF downloads per checkpoint.
2. **Live Simulator `task_success` Oracle Leaked to the Policy (Primary Technical Caveat):**
   - `neso/environments/mcp/control.py:582` returns `{"task_success": bool, "observation": ...}` on every action tool call (`move_by`, `move_to`, `set_gripper`), `neso/environments/mcp/schemas.py:29-30,65-73,341-345,461` documents this oracle flag in MCP server instructions and tool descriptions, and `neso/environments/worker.py:587-588` raises `RuntimeError("Task objective is already complete")` (`isError=true`) on any subsequent action after `task_success` becomes `True`.
   - `Neso-18K` trajectories confirm the policy explicitly conditions its retry/termination reasoning on `task_success`.
   - In real-world deployment—and in standard VLA / blind-termination benchmarks—no live simulator oracle exists. Exposing `task_success` eliminates RUA's notorious **"Done-is-Done" false-termination / over-run failure mode** during simulation evaluation.
3. **Zero Internal Ablations & No Variance Reporting:** Across 11 tables, no ablations isolate Tree Curriculum, Turn-Level Advantage $\lambda$, Context Annealing, Stagnation Stop, or Stage-4 SFT vs Stage-5 RL on 4B, and no multi-seed error bars are reported despite `temperature=1.0` decoding.
4. **Apples-to-Oranges & Selective Evaluations:** Table 1 stitches GPT-6 Astra scores across multiple harnesses/papers; RoboDojo evaluates only 3–6 of 42 tasks; OpenArm uses asymmetric trial counts (40 vs 20); `Neso-4B` is omitted from real-robot and plugin tables after collapsing to 2.9% avg on RoboDojo.
5. **Missing Training Scripts vs Peer Open-Source RUA Repos:** Among the 5 Oct–Dec 2026 RUA RL papers, Neso is the **only** repo missing its RL/SFT training scripts, curriculum scheduler, and 1,500 training init states (while `waltstephen/CaPtain`, `aim-uofa/RoboHarness-RL`, `mit-han-lab/pear`, and `xinxinliu-ai/AgenticRoboRL` release fuller pipelines).

---

## 4. Hardware Feasibility (8× Modded 48GB RTX 4090) & High-Value Research Directions

- **Compute profile:** 384 GB aggregate VRAM, 165.2 TFLOPS dense BF16/card (FP32 accum), 1,008 GB/s bandwidth, ~450 W TDP/card.
- **Fit:** Ideal for 4B–9B RUA inference & RL post-training (1× GPU per `Neso-4B` SGLang replica, ~41 GB allocated with 65k KV cache; 6–8 parallel replicas for fast rollouts), and feasible for `Neso-27B` inference at TP=2 (~28 GB weights/GPU + KV cache).
- **Three falsifiable CCF-A research angles surfaced by this audit:**
  1. **Oracle-Free RUA Post-Training & Visual Post-Condition Verification ("Done-is-Done"):** Directly motivated by our paired Run A (Vanilla) vs Run B (`task_success`-masked) ablation.
  2. **Diagnosing & Fixing 4B Cross-Embodiment Distillation Collapse:** Understanding why `Neso-4B` matches `Neso-27B` in-domain (71.6% vs 70.6%) yet collapses `25.1% → 2.9%` zero-shot on RoboDojo.
  3. **Token/Latency-Budgeted RUA Post-Training:** Compressing 21k–42k tokens/episode via budget-aware RL or adaptive System-2/System-1 handoff.
