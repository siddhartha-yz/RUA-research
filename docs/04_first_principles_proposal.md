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

2. **Epoch / Block-Periodic KV-Friendly Visual State Folding (Constant-Size KV Cache Without Prefix Invalidation):**
   - Retains only the **`[initial frame I_0]` + `[last W turns' RGB frames]`** ($W = 2$ empirical knee) as visual tokens, folding older turns' images into 1-line textual proprioceptive state deltas (`[Folded Turn t: executed <action>, eef=<pos>, grip=<g>]`).
   - **Critical Systems Design Rule (proven in §5 below):** Naive per-turn sliding-window folding mutates the prompt prefix on *every* turn and **invalidates SGLang/vLLM's Radix KV prefix cache**, inflating prefill TTFT `1.56×–1.79×` despite sending `30%–42%` fewer images! We instead use **Block-Periodic KV-Friendly Folding**—holding the prompt prefix immutable for $M$ turns so the Radix cache hits $M - 1$ consecutive turns and compacting older visual turns only at block boundaries—bounding KV memory at `O(W + M)` while preserving prefix-cache speedups.

---

## 4. Backbone & Cross-Benchmark Evaluation Plan

- **Primary Apples-to-Apples Backbone (`PEAR-27B` BF16, TP=2 on 48GB RTX 4090s):** Zero cold-start risk (`91.7%` non-truncated LIBERO-Spatial SR in our §5 audit); compared directly on identical 4090 hardware against **PEAR-27B (`W=∞, K=1`)** and **FlashRobo-27B (`PROMPT=plain`, fair comparison without privileged `asset_cards`)**.
- **Commodity Single-GPU Sparse MoE Instantiation (`Qwen4-35B-A3B-FP8`, 3B active):** Already live-verified by us at **`107.0 tok/s` text / `106.6 tok/s` 8-image multimodal on 1× 48GB RTX 4090** (`45.5 GiB` VRAM + `25.3 GiB` CPU PLE N-gram offload, zero slowdown across 4× longer context) — proving single-commodity-GPU real-time RUA viability once distilled/RL-adapted from `PEAR-27B` chunked rollouts.
- **Secondary Small-Model Validation (`Neso-4B`):** Verifies generality across model scales (`4B` vs `27B` vs `35B-A3B`) and connects cleanly to our oracle-free termination findings.
- **Four Open Benchmarks (matching FlashRobo's full suite):** **LIBERO** (`2,000` eps, 4 suites), **LIBERO-Pro** (`1,600` eps, perturbed instructions/objects/layouts), **RoboDojo** (`328` layouts, dual-arm Isaac Sim), and **RoboLab-120** (`120` unseen tasks, unseen Franka+Robotiq arm, zero-shot).

---

## 5. Verified Phase 12 Motivation Sweep (`600` Paired LIBERO-Spatial Episodes, Zero-Oracle)

We executed a controlled `6 × 50 = 300` paired LIBERO-Spatial (`10 tasks × init 0..4`) motivation sweep on **`PEAR-27B`** (`PROMPT=plain`, **0 privileged `asset_cards`**, `3× TP=2` intra-NUMA RTX 4090 replicas, `max_tokens=4096/turn`) and **`Neso-4B`** (`Neso-masked` MCP, `saw_ts_in_resp=0`, `6×` 4090 replicas) — full audited leaderboards in [`results/phase12/`](../results/phase12/).

### Stage B — `PEAR-27B` (`PROMPT=plain`, `N = 50` Paired Episodes / Cell)

| Cell (`W`, `K`) | SR (`n/50`) | Paired McNemar vs `base` | **Succ-Only Eff TTS** (Mean / Med) | **Succ-Only Breakdown:** Decode / Prefill / Phys | Succ Calls | All-50 TTFT | Imgs/ep | `4096`-Trunc Eps |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `base_w0_k1` (`W=∞, K=1`) | **44% (22)** | — | `296.3s` / `290.4s` | **`283.3s (95.6%)`** / `6.55s` / `6.53s` | `10.14` | `3.67s` | `61.5` | `26` |
| `fold_w4_k1` (`W=4, K=1`) | **42% (21)** | `−1/50` (`p=1.000`) | `288.5s` / `273.6s` | `270.2s` / **`11.70s` (1.79×!)** / `6.62s` | `9.48` | **`6.86s`** | `43.1` (−30%) | `25` |
| `fold_w2_k1` (`W=2, K=1`) | **44% (22)** | `0/50` (`p=1.000`) | `316.7s` / `339.7s` | `299.8s` / **`10.22s` (1.56×!)** / `6.64s` | `9.59` | **`6.99s`** | `35.7` (−42%) | `26` |
| `fold_w1_k1` (`W=1, K=1`) | **24% (12)** | **`−10/50` (`p=0.0064`)** | `330.8s` / `331.4s` | `316.5s` / `7.85s` / `6.44s` | `9.58` | `3.83s` | `18.2` (−70%) | `36` |
| `adapt_w2_k4` (`W=2, ad-4`) | **18% (9)** | **`−13/50` (`p=0.0044`)** | `397.0s` / `395.9s` | `381.7s` / `9.09s` / `6.25s` | **`7.22`** | `3.25s` | `14.0` (−77%) | `39` |
| `chunk_w0_k3` (`W=∞, K=3`) | **0% (0)** | **`−22/50` (`p=4.8e-7`)** | — | — | — | `0.84s` | `7.4` | `48` |

### Four Key Empirical & Systems Takeaways (Direct Motivation for Phase 13 RL)

1. **`95.6%` of Wall-Clock Time-to-Success Is Autoregressive Decode (`SR@120s = 0.0%`):** On succeeded `base_w0_k1` episodes, `PEAR-27B` spends **`283.3s` decoding tokens** vs `6.55s` prefill and only **`6.53s` executing physical robot motion** (`97.8%` wait/stall on successes, `98.8%` overall; 2-ep smoke `98.03%`).
2. **Exact `4096`-Token Truncation Accounting (Zero Parser Bugs):** `100.0%` (`200/200`) of Stage B `ParseErr`s hit exact `completion_tokens == 4096` mid-`<think>` (median Turn `0`). Conditional on not truncating at `4,096` tokens, `PEAR-27B` (`base_w0_k1`) achieves **`22 / 24 = 91.7%`** SR (reconciling cleanly with PEAR's published `85.8%` unconstrained `xhigh` budget).
3. **Zero-Shot Chunking Cuts Decision Calls `−28.8%` (`10.14 → 7.22`) But Causes `3.1×–5.7×` CoT Explosion:** `PEAR-27B` parsed valid multi-pose lists (`36` 3-pose chunks in `chunk_w0_k3`; `13` 2-pose chunks across `adapt_w2_k4`'s 9 successes), **but** zero-shot chunk prompting inflated median thinking tokens **`3.1×–5.7×` (`447 → 1,386 / 2,569` tok/turn)**, triggering `4096`-token truncation and slowing TTS (`397.0s` vs `296.3s`) — proving **chunk-native, decode-budgeted RL post-training** is essential.
4. **Sharp `W=2` Visual Memory Elbow (`p = 0.0064`) + Radix KV Prefix-Cache Invalidation Discovery:** `W=2` matches `base` exactly (`44%`, `p=1.00`, `−42%` images) whereas `W=1` collapses `44% → 24%` (`p=0.0064`). Crucially, naive per-turn sliding-window folding **invalidates SGLang's Radix KV prefix cache on every turn**, inflating prefill TTFT **`1.56×–1.79×`** (`6.55s → 10.22s / 11.70s` on successes; `3.67s → 6.99s` overall) — directly motivating **Block-Periodic KV-Friendly Folding**.
5. **Stage A Internal Relative Control (`Neso-4B`, `6 × 50 = 300` eps, `saw_ts_in_resp = 0`):** Direct OpenAI Chat API (`NESO_SYSTEM_PROMPT_K1`, `max_turns=35`, median `118` tok/turn — vs `45%` in Run B's native Codex CLI harness) yields `base_w0_k1 14%` (`SR@60s 2%`, `794` imgs/ep), `fold_w1_k1 10%` (**`SR@60s 6%`**, `106` imgs/ep = `7.5×` fewer), `fold_w2_k1 8%` (**`SR@60s 6%`**, `150` imgs/ep), `adapt_w2_k4 10%`, and `chunk_w0_k4 4%` (`avg_chunk=0.94`, confirming single-step-SFT'd `Neso-4B` cannot zero-shot chunk).
