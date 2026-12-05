# Research Proposal: Decoupling Reasoning Frequency from Control Frequency in Real-Time Robot-Use Agents

**Core First Principle (The Frequency-Bandwidth Gap):** *A Robot-Use Agent's brain thinking frequency must be decoupled from its motor control frequency, and its visual history must remain bounded.*

---

## 1. Motivation: Why Brute-Force Decoding Cannot Reach Real-Time Control

Vision-language reasoning models used natively as robot policies (**PEAR-27B**, **Neso**, **FlashRobo-27B**) demonstrate dramatic out-of-distribution generalization over specialized VLAs (`+10.3 pp` over $\pi_{0.5}$ on perturbed LIBERO-Pro and `+5.3 pp` zero-shot on an unseen RoboLab-120 arm), because general visual reasoning transfers across objects, layouts, and embodiments. Yet they remain fundamentally non-real-time: **PEAR-27B** generates `3.23k` tokens per decision (`~18.2 s` per single end-effector pose in standard serving), leaving the physical robot frozen in a stop-and-stare loop (`>90%` wait/stall ratio).

**FlashRobo** (Dec 2026) attacks this latency via three brute-force levers—length-aware GRPO (`0.66×` tokens), a rollout-trained `DFlash2` drafter (`4.06` acceptance length), and an SM103 NVFP4 `MegaKernel-TP2`—reaching `1.37 Hz` on **2× NVIDIA B300 ($80k+)**. However, our forensic code audit of FlashRobo and its own §6 Limitations expose two deep, unsolved structural bottlenecks:
1. **Coupled Thinking & Control Rates (1 Pose per Decision):** Every reasoning round still commits to only a single end-effector pose; even at `1,000+ tok/s` on 2× B300, the arm halts after every move to re-think from scratch.
2. **Unbounded Multi-Image Context:** Raw camera frames accumulate monotonically across turns (`64k–256k` tokens), inflating prefill TTFT, eroding speculative acceptance length (`4.63 → 3.68`), and forcing `O(T^2)` token/KV-cache growth. *(Additionally, FlashRobo evaluates with privileged MuJoCo-segmented object `asset_cards` and simulator `done=True` auto-stopping rather than fair plain-prompt evaluation.)*

**Thesis:** Rather than throwing $80k+ B300 custom megakernels at an unbounded 1-pose-per-thought loop, **algorithmically decoupling thinking frequency from motor control frequency** while **bounding visual state memory** achieves superior **Success Rate per Wall-Clock Second** on **commodity RTX 4090 PCIe GPUs**.

---

## 2. Primary Evaluation Metric Suite

Every method is evaluated on **same-hardware commodity 4090s** using strictly fair, non-privileged observations (`PROMPT=plain`, zero `asset_cards`):

| Metric | Definition & Why It Matters |
| --- | --- |
| **End-to-End Time-to-Success (s)** | `LLM Thinking (Prefill TTFT + Decode)` + `Robot Physical Motion` (simulated trajectory duration reported separately from MuJoCo CPU render time). |
| **SR @ Wall-Clock Pareto Curve** | Success rate achieved within hard wall-clock budgets `T ∈ {10s, 20s, 30s, 45s, 60s, 90s, 120s, ∞}` — captures real-time responsiveness, not just asymptotic SR. |
| **Wait / Stall Ratio** | $\frac{t_{\text{LLM}}}{t_{\text{LLM}} + t_{\text{motion}}}$ — fraction of wall-clock time the physical arm sits frozen waiting for tokens. |
| **Hardware-Agnostic Efficiency** | **Decision Calls / Episode** and **Total (Prefill + Decode) Tokens / Episode** (invariant to GPU model). |

---

## 3. Core Method: Two Minimal, Orthogonal Mechanisms (Zero Trick-Stacking)

We introduce **two strictly orthogonal mechanisms** that compose cleanly at both inference and RL post-training without adding auxiliary perception tools, action heads, or Blackwell-only kernels:

1. **Adaptive Multi-Pose Action Chunking ($k_t \in [1, K]$) with Physical Safety Interrupt:**
   - Instead of emitting 1 EEF pose per reasoning round, the policy dynamically predicts a **variable-length horizon** of $k_t \in [1, K]$ sequential EEF waypoints in one JSON output: **large chunks ($k_t \in \{3, 4\}$)** during free-space approach/transport/retraction, and **single fine-grained steps ($k_t = 1$)** during contact-rich grasping and alignment.
   - **Zero-Parameter Physical Interrupt:** The low-level controller executes the chunk back-to-back without querying the VLM, immediately aborting the remaining queued poses and returning a fresh frame upon any physical trigger (IK/contact limit, gripper state transition, or task completion).
   - **RL Post-Training (Wall-Clock-Aware Chunked GRPO):** Optimizes $k_t$ directly via a wall-clock reward $R(\tau) = \mathbb{I}[\text{succ}] \cdot (1 - \lambda(p)(1 - \max(f, T_{\min}/T_i)))$ where $T_i$ explicitly prices *both* reasoning calls (`prefill + decode`) and physical execution time—automatically learning *when* to chunk coarsely vs. act cautiously.

2. **Bounded Visual State Folding (Constant-Size KV Cache):**
   - Retains only the **`[initial frame I_0]` + `[last W turns' RGB frames]`** ($W \in \{1, 2, 4\}$) as visual tokens; older turns' images are folded into 1-line textual proprioceptive state deltas (`[Folded Turn t: executed <action>, eef=<pos>, grip=<g>]`).
   - Caps visual token count at `O(W)` rather than `O(T)`, keeping TTFT flat, preserving high speculative/MTP acceptance rates across long episodes, and cutting total prefill tokens by `3×–6×`.

---

## 4. Backbone & Cross-Benchmark Evaluation Plan

- **Primary Apples-to-Apples Backbone (`PEAR-27B` BF16, TP=2 on 48GB RTX 4090s):** Zero cold-start risk (`~72%` LIBERO baseline); compared directly on identical 4090 hardware against **PEAR-27B (`W=∞, K=1`)** and **FlashRobo-27B (`PROMPT=plain`, fair comparison without privileged `asset_cards`)**.
- **Commodity Single-GPU Sparse MoE Instantiation (`Qwen4-35B-A3B-FP8`, 3B active):** Already live-verified by us at **`107.0 tok/s` text / `106.6 tok/s` 8-image multimodal on 1× 48GB RTX 4090** (`45.5 GiB` VRAM + `25.3 GiB` CPU PLE N-gram offload, zero slowdown across 4× longer context) — proving single-commodity-GPU real-time RUA viability once distilled/RL-adapted from `PEAR-27B` chunked rollouts.
- **Secondary Small-Model Validation (`Neso-4B`):** Verifies generality across model scales (`4B` vs `27B` vs `35B-A3B`) and connects cleanly to our oracle-free termination findings.
- **Four Open Benchmarks (matching FlashRobo's full suite):** **LIBERO** (`2,000` eps, 4 suites), **LIBERO-Pro** (`1,600` eps, perturbed instructions/objects/layouts), **RoboDojo** (`328` layouts, dual-arm Isaac Sim), and **RoboLab-120** (`120` unseen tasks, unseen Franka+Robotiq arm, zero-shot).

### Immediate Phase 12 Motivation Validation (Zero-Training Diagnostic Sweep)
Before launching RL post-training, we run a controlled **50-episode paired LIBERO-Spatial (`init 0..4`) motivation sweep** on `Neso-4B` and `PEAR-27B` measuring:
1. **Wall-Clock Breakdown (`W=∞, K=1`):** Quantifies exact `wait_stall_ratio` and `SR@WallClock` ceiling on 4090s.
2. **Visual Folding Curve (`W ∈ {∞, 4, 2, 1}`):** Locates the exact accuracy-vs-prefill-cost knee where folding hurts `<1–2 pp` SR while slashing prefill tokens and TTFT.
3. **Fixed vs. Adaptive Chunking (`K ∈ {1, 2, 3, 4}` & `adaptive 1..4`):** Quantifies zero-shot speedup vs. contact-precision failure modes—directly motivating **Wall-Clock-Aware Adaptive Chunked GRPO**.
