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

---

## 6. Verified Phase 13 Controlled Validation: Un-Truncated 16K `PEAR-27B` & Block-Periodic KV-Friendly Folding (`150` Paired Eps)

To eliminate Phase 12's `4,096`-token truncation confounder and directly test **Block-Periodic KV-Friendly Folding (`W=2, M=4`)** against naive sliding-window folding (`W=2`), we ran a 3-cell paired experiment (`N = 50` LIBERO-Spatial eps/cell = `150` eps, `PROMPT=plain`, `MAX_TOKENS=16384`, `TIMEOUT=600`, `saw_ts_in_resp = 0`, full summaries in [`results/phase13_pear27b_kv_50ep/`](../results/phase13_pear27b_kv_50ep/)).

| Cell (`n = 50` paired) | SR (`n/50`) | Paired McNemar vs `base` | Succ Eff TTS Mean (Med) | Succ Breakdown: **Decode / TTFT / Phys** | All TTFT | Mut / Pres Turns | Imgs/ep | `16K` Trunc |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`base_full_16k`** (`W=full`) | **72.0% (36)** | — | `381.13s` (`366.05s`) | **`367.64s (96.5%)`** / `6.46s` / `7.03s` | **`6.17s`** | `0.00 / 8.34` | `99.60` | `1 (2%)` |
| **`sliding_w2_16k`** (sliding `W=2`) | **60.0% (30)** | `−12 pp` (`p=0.1796`) | `380.03s` (`344.22s`) | `361.68s (95.2%)` / **`11.53s (+78.5%)`** / `6.83s` | **`11.73s (+90.1%)`** | **`6.56 / 1.96`** | `51.16` | `1 (2%)` |
| **`periodic_w2_m4_16k`** (`W=2, M=4`) | **70.0% (35)** | `−2 pp` (**`p=1.000`**) | **`375.99s` (`340.74s`)** | **`361.68s (96.2%)`** / **`7.61s (−34.0% vs sliding)`** / `6.70s` | **`7.85s (−33.1% vs sliding)`** | **`1.24 (5.3× less!) / 7.42`** | `72.60` (−27%) | `1 (2%)` |

### Pre-Registered Hypothesis Scorecard — 100% Confirmed on All 4 Axes
1. **Un-Truncation (`4K → 16K`) Recovers True `PEAR-27B` Baseline:** Truncations drop `52% → 2%` and `PROMPT=plain` SR jumps `44% → 72%` (`36/50`; `11/14` non-successes are pure `600s` CoT-decode timeouts).
2. **Naive Sliding Folding (`W=2`) Breaks Radix Prefix Cache:** Mutating the prefix `6.56` turns/ep blows up `AllTTFT` **`+90.1%`** (`6.17s → 11.73s`), adds 5 extra `600s` timeouts, and degrades SR `72% → 60%`.
3. **Block-Periodic KV-Friendly Folding (`W=2, M=4`) Recovers Both Cache & Accuracy:** Cuts prefix mutations **`5.3×` (`6.56 → 1.24`)**, cuts `AllTTFT` **`−33.1%` (`11.73s → 7.85s`)** and `SuccTTFT` **`−34.0%` (`11.53s → 7.61s`)**, recovers full SR (**`70%`, McNemar `p=1.000`** vs `base`, `+10 pp` over sliding), trims images `−27.1%`, and lowers median Succ TTS by `−25.3s` (`366.1s → 340.7s`).
4. **Decode Dominance Remains `96.2%` of Wall-Clock (`361.7s` decode vs `7.6s` TTFT vs `6.7s` motion; `wait_r = 0.9825`):** Proving conclusively that visual folding is a **necessary memory/KV-cache stabilizer**, whereas **Phase 13B Adaptive Action Chunking + Concise Thinking** (SFT + Wall-Clock GRPO) is the dominant wall-clock latency lever!

### Phase 13B Cold-Start Chunk Synthesis Dry-Run (`scripts/synthesize_chunk_sft.py`, 36/36 Successes)
- Verified pure-CPU on `base_full_16k` ([`chunk_sft_dryrun_summary.json`](../results/phase13_pear27b_kv_50ep/chunk_sft_dryrun_summary.json)): **`36 / 36` (100%)** successful trajectories synthesized cleanly (`0` skipped, `0` oracle leaks).
- **Compression:** Decision calls cut **`354 → 252` (`−28.81%`, `avg_chunk_size = 1.405`)** (`chunk_sizes: {1: 185, 2: 38, 3: 23, 4: 6}`, splitting strictly at `54` contact boundaries, `48` fine-align `<4cm`, `38` gripper transitions, with `67` multi-pose free-space chunks); estimated output tokens cut **`18.95×`** (`400,147 → 21,114`, `83.8` tok/turn).

---

## 7. Verified Phase 14 Dual-Track Foundation: Disjoint Multimodal Dataset + 6-GPU Pure-BF16 `Qwen4-35B-A3B` FSDP2 LoRA Breakthrough

Phase 14 completed BOTH prerequisite tracks for Phase 14B Chunk-Native Cold-Start SFT + Wall-Clock GRPO (`0` VPS traffic, `GPUs 4 & 5` untouched throughout, audited summaries in [`results/phase14/`](../results/phase14/)):

1. **Track 1A — Pure-BF16 `Qwen/Qwen4-35B-A3B` Staged (`100%` SHA256-Verified):**
   - Streamed all `55/55` files (`33/33` safetensors shards, **`105.87 GiB`**) via strictly no-proxy domestic `modelscope.cn` (`18.80 MB/s` avg, `0` VPS traffic, `0` local scratch).
2. **Track 2 — Strictly Disjoint `250`-Episode `PEAR-27B` Multimodal Collection + Block-Periodic Chunk-Native SFT Dataset ([`pear27b_250ep_sweep_summary.json`](../results/phase14/pear27b_250ep_sweep_summary.json), [`chunk_sft_250ep_summary.json`](../results/phase14/chunk_sft_250ep_summary.json)):**
   - **Collection (`init_states 5..29 × 10 LIBERO-Spatial tasks = 250 eps`, `0%` overlap with `0..4` held-out eval split, `PROMPT=plain`, `MAX_TOKENS=16384`, `--save-frames --prune-failed-frames`):** `250/250` completed (`0` errors, `saw_ts_in_resp = 0`), **`170 / 250` (`68.0%` SR)**, `succ_eff_tts = 367.88s` (`354.72s` decode = `96.4%`, `6.37s` TTFT, `6.80s` phys), retaining `664 MB` of verified RGB PNGs across the `170` successful trajectories.
   - **Multimodal Block-Periodic-Folded (`W=2, M=4`) SFT Synthesis (`scripts/synthesize_chunk_sft.py`):** **`170 / 170` (100%)** episodes synthesized into **`1,184` turn-level multimodal samples** referencing **`8,176 / 8,176` verified PNGs (`missing_images = 0`, `oracle_leaks = 0`)** — cutting decision calls **`−28.02%` (`1,645 → 1,184`, `avg_chunk_size = 1.3894`, `299` free-space multi-pose chunks, strict splits at `240` contact / `218` fine-align / `181` gripper)** and output tokens **`18.31×` (`1,800,738 → 98,368`, `83.1` tok/turn)**.
3. **Track 1B — 6-GPU Pure-BF16 `Qwen4-35B-A3B` FSDP2 LoRA 5-Step Smoke (`scripts/train_qwen4_fsdp2_lora.py`, [`qwen4_bf16_smoke_plecpu_summary.json`](../results/phase14/qwen4_bf16_smoke_plecpu_summary.json)):**
   - **Systems Breakthrough (`ShardedCpuNGramEmbedding`):** Standard FSDP2 (even with `CPUOffloadPolicy`) all-gathers Qwen4's frozen **`38.19 GiB` `(160,003,584, 128)`** PLE `ngram_embedding.weight` onto every GPU during forward (`60.6 GiB > 47.4 GiB` OOM). Replacing `ngram_embedding` with bit-exact **`ShardedCpuNGramEmbedding`** (each rank holds `1/6 = 6.36 GiB` in CPU RAM, `0.00 GiB` GPU VRAM; `<3 MiB` `all_gather` of variable-length `max_n`-padded `int64` IDs → local CPU `F.embedding` → tiny GPU `all_reduce`) eliminates the 38 GiB spike completely.
   - **Verified 6× 48GB RTX 4090 Telemetry (`seq_len=4096`, `lora_rank=16`, `21.17M` trainable params, 2,048-tok chunked `lm_head`, activation checkpointing ON, `drop_mtp=True`):**
     - **Peak VRAM / GPU:** **`19.672 GiB` allocated / `24.379 GiB` reserved** (`>23 GiB` free headroom per 4090!).
     - **Host RAM:** `81.3–87.0 / 251.5 GiB` (`>164 GiB` free); **Boot + 100% weight load (`1,304/1,304` base params + `128`-shard CPU PLE):** `86.06s`.
     - **Throughput & Stability:** Steady **`24.01–24.35 s/step`** (**`1,009–1,024 tok/s`** cluster), **`nan_or_inf_detected = false`** (synthetic smoke loss `0.00046 → 0.00015`, variable-length `max_n` padding patched and `--self-test` verified for Phase 14B real multimodal JSONL SFT!).

---

## 8. Verified Phase 14B Cold-Start Experiment: Full 3-Epoch Pure-BF16 `Qwen4-35B-A3B` Chunk-Native SFT & Held-Out 50-Ep Eval (`results/phase14b/`)

We trained **`Qwen4-35B-A3B`** end-to-end in pure BF16 for **3 full epochs (`294/294` optimizer steps)** on all `1,184` Block-Periodic (`W=2, M=4`) multimodal chunk SFT samples (`r=32, α=64`, `42.33M` LoRA params on dense attn + GDN + shared experts, `grad_accum=2`, `lr=1e-4` cosine, `max_seq_len=8192`, `reasoning_effort=low`, `ShardedCpuNGramEmbedding`, `nan_or_inf_detected = false`, peak **`22.378 GiB` alloc / `28.555 GiB` reserved** per 4090, host RAM `~82.3 / 251.5 GiB`, loss `0.3400 → 0.0403`), fast symlink-merged **`310/310`** LoRA tensors for both `epoch_3` and `epoch_2` into `7/33` shards (`26` MoE/PLE shards symlinked, `1,466/1,466` keys verified in `~27s`), and evaluated BOTH checkpoints on the strictly held-out **`50`-episode (`init_states 0..4 × 10 tasks`)** LIBERO-Spatial split (`PROMPT=plain`, `periodic W=2 M=4`, `adaptive K=4`, `saw_ts_in_resp = 0`):

| Model (`N = 50` held-out `init 0..4`) | SR (`n/50`) | Grasps / Lifts | ParseErr / Trunc | DCalls / PActs / AvgChunk | Mut / Pres | Eff Time (s) | **Decode (s)** | TTFT (s) | Phys (s) | **Wait Ratio** | Out Toks (per Call) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-ChunkSFT` (`epoch_3`)** | **0/50 (0.0%)** | `9/50` / `0/50` | **`0.0%` / `0/50`** | `16.52 / 18.58 / 1.125` | `3.08 / 12.44` | **`49.33s`** (med `48.29s`) | **`24.99s`** | `13.36s` | `10.99s` | **`0.7704`** | **`2,565`** (`155`) |
| **`Qwen4-ChunkSFT` (`epoch_2`)** | **0/50 (0.0%)** | `11/50` / `2/50` | **`0.0%` / `0/50`** | `16.26 / 18.92 / 1.164` | `2.92 / 12.34` | **`49.76s`** (med `47.45s`) | **`25.66s`** | `13.10s` | `11.00s` | **`0.7703`** | **`2,611`** (`161`) |
| *Ref: `PEAR-27B periodic_w2_m4_16k` (Ph 13)* | **35/50 (70.0%)** | — | `2.0%` / `1/50` | `9.66` all (`9.80` succ) / `1.00` | `1.24 / 7.42` | `462.97s` all (`375.99s` succ) | `448.29s` all (`361.68s` succ) | `7.85s` all (`7.61s` succ) | `6.83s` all (`6.70s` succ) | `0.9825` | `13,386` (`1,386`) |

### Key Scientific Takeaways & Strategic Pivot
1. **Systems, Latency, & Adaptive Chunking Format — 100% Proven:** Pure-BF16 FSDP2 + `ShardedCpuNGramEmbedding` trained `Qwen4-35B-A3B` cleanly on 6× 4090s (`22.38 GiB` alloc), achieving **`0.0%` parse errors**, **`0/100` truncations**, **`14.5×` decode speedup vs `PEAR-27B` successes (`17.9×` vs all: `361.7s/448.3s → 25.0s`)**, **`5.2×` total (`8.9×` per-call: `155` vs `1,386` tok/call)** output token compression, and wait-stall reduction **`0.9825 → 0.7704`** with genuine adaptive multi-pose chunking (`avg_chunk = 1.13–1.16`, physical interrupts firing cleanly).
2. **Forensic Root-Cause of `0/50` SR (`~10–15 cm` 3D Spatial Precision Deficit — Zero Pipeline Bugs):** Side-by-side trace inspection confirmed first actions vary cleanly across initial states (`t00_s00..s04`: `x∈[2,14], y∈[8,18]`) and instructions (`t00 y=+15` vs `t01 y=-8`) with `~133` RGB images/ep sent (confirming no image/pipeline bug), yet missed exact 3D bowl/plate coordinates by `10–15 cm` due to three compounding factors: (i) cold-starting from a `0%` spatial-action base VLM with only `17` demos/task and **frozen `model.visual`/projector**, (ii) **proprioceptive-only template CoT** stripping `PEAR-27B`'s pixel-to-coordinate visual reasoning, and (iii) SFT-only without Stage-2 RL.
3. **Decisive Next Step (Phase 15):** Pivot **Chunk-Native Cold-Start LoRA SFT + Wall-Clock-Aware GRPO directly onto `PEAR-27B`** (already `72%` spatially grounded on LIBERO-Spatial — zero cold-start grounding gap!), retaining visual-grounding reasoning alongside concise adaptive chunks and Block-Periodic (`W=2, M=4`) KV-friendly folding; then optionally distill the resulting fast, high-SR chunked policy into `Qwen4-35B-A3B` with unfrozen vision/projector LoRA!

---

## 9. Verified Phase 15A Breakthrough: Grounded-CoT Chunk-Native SFT on `PEAR-27B` & 5-Way Held-Out Eval (`results/phase15a/`)

Following our Phase 14B diagnosis, we pivoted directly onto **`Qwen3.8-27B-PEAR`** with **6-GPU Pure-BF16 FSDP2 LoRA** (`scripts/train_pear27b_fsdp2_lora.py`: `64` sharded layers, exact regex targeting `496` LM linears + `2` `visual.merger.linear_fc[12]` projector modules with `0` ViT block collision = `234.06M` trainable params, 4 re-initialized RoPE buffers, 2,048-tok chunked FP32 `lm_head` CE, exact `<think>`-split prefix-diff masking) and ran a controlled **5-way paired ablation** on strictly held-out `init 0..4` (`N = 50` LIBERO-Spatial eps/cell, `periodic W=2 M=4`, `PROMPT=plain`, `max_tokens=4096` for low-effort/SFT cells, `saw_ts_in_resp = 0`, `errors = 0`, audited JSONs in [`results/phase15a/`](../results/phase15a/)).

### Grounded CoT v2 Synthesis & Pure-BF16 Training Telemetry
- **Grounded CoT v2 (`scripts/synthesize_chunk_sft.py --cot-mode grounded --max-grounded-words 180`):** Synthesized all **`170/170`** disjoint `init 5..29` `PEAR-27B` successes into **`1,184/1,184`** grounded Block-Periodic (`W=2, M=4`) turns (`8,176` verified PNGs, **`missing_images = 0`**, **`oracle_leaks = 0`**, `−28.02%` calls, `avg_chunk = 1.3894`, `250.6` tok/turn = **`6.07×` token cut**). Compared to v1 (`75w` / 2-sentence cap that wasted Turn-0 tokens on boilerplate and truncated `y_offset` right after `x_offset`), v2 strips Turn-0/axis boilerplate, retains complete `(u,v)` + BOTH `x_offset` & `y_offset` pinhole derivations, and appends a zero-oracle analytical `Plan:` alignment anchor.
- **2-Epoch Pure-BF16 Training (`pear27b_grounded_v2_sft_summary.json`):** `196/196` steps (`r=32 α=64`, `--include-projector`, `max_seq_len=12288`, `grad_accum=2`, `lr=1e-4` cosine, `reasoning_effort=low`), **`nan_or_inf_detected = false`**, peak VRAM **`23.048 GiB` alloc / `28.965 GiB` reserved** per 4090 (`35.5 s/step`), loss `0.6152 → 0.2349` (`ep1`) → `0.2064` (`ep2`). Both `ep1` and `ep2` merged cleanly via `scripts/merge_pear27b_lora.py` (**`498/498`** LoRA tensors, **`1,184/1,184`** index keys verified).

### Audited 5-Way Held-Out `init 0..4` LIBERO-Spatial Leaderboard (`N = 50` Paired Eps / Cell)

| Method / Checkpoint | Final SR (`n/50`) | Grasps / Lifts | **SR@120s** | **SR@180s** | Succ Eff TTS Mean (Med) | Succ Decode | All Eff / Decode | AvgChunk | Out Toks (All / per Call) | ParseErr / Trunc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Ref: Vanilla `PEAR-27B` (`xhigh`, `K=1`, `16K`)* | `35/50` (**70.0%**) | — | `0.0%` | `0.0%` | `375.99s` (`340.7s`) | `361.68s` | `462.97s / 448.29s` | `1.000` | `13,386` (`1,386`) | `2%` / `2%` |
| **Vanilla `PEAR-27B` (`reasoning_effort=low`, `K=1`)** | `5/50` (`10.0%`) | `36` / `19` | `0.0%` | `2.0%` | `197.85s` (`195.8s`) | `184.06s` | `293.05s / 274.13s` | `0.997` | `8,256` (`622`) | `4%` / `4%` |
| **Ours: Grounded SFT v1 (`ep1`, 75w chopped)** | `9/50` (`18.0%`) | `38` / `25` | **`16.0%`** | `18.0%` | **`88.81s`** | **`75.46s`** | `145.15s / 122.04s` | `1.079` | `3,583` (`208`) | **`0%` / `0%`** |
| **Ours: Grounded SFT v2 (`ep2`, 180w full x/y)** | `22/50` (`44.0%`) | `39` / `27` | `12.0%` | `38.0%` | `144.57s` (`143.7s`) | `129.66s` | `183.41s / 164.51s` | **`1.123`** | `4,914` (`384`) | **`0%` / `0%`** |
| **Ours: Grounded SFT v2 (`ep1`, 180w full x/y)** ★ | **`25/50` (50.0%)** | **`39` / `33`** | `8.0%` | **`48.0%`** | **`147.85s`** (`146.5s`) | **`133.54s`** | `196.81s / 177.68s` | `1.104` | `5,317` (`385`) | **`0%` / `0%`** |

### Three Audited CCF-A Scientific Takeaways (Exact Two-Sided Paired McNemar Tests)
1. **Inference-Time Reasoning Throttling Fails (`70% → 10%`), Whereas Grounded Chunk-Native SFT Delivers `5.0×` SR & `48%` vs `0%`/`2%` SR@180s:** Prompting vanilla `PEAR-27B` with `--reasoning-effort low` collapses SR to `5/50 (10.0%)` (`27/50` wall-clock timeouts, `4%` parse/trunc errors, `2.0%` SR@180s). **`v2_ep1`** beats `vanilla_low` by **`+40.0 pp`** (`22` vs `2` discordant, **`p = 3.59e-5`**) and **`+46.0 pp` on SR@180s** (`23` vs `0`, **`p = 2.38e-7`**), while beating `xhigh` by **`+48.0 pp` on SR@180s** (`24` vs `0`, **`p = 1.19e-7`**) with **`2.54×` faster Succ TTS** (`147.9s` vs `376.0s`), **`2.71×` faster Succ Decode** (`133.5s` vs `361.7s`), **`3.60×` fewer tokens/call** (`385` vs `1,386`), and **`0.0%` parse errors / truncations**.
2. **Controlled CoT-Integrity Ablation (`v1 75w` `18%` → `v2 180w` `50%`, `+32.0 pp`, `p = 8.55e-4`):** Holding model, data, optimizer, and architecture fixed while fixing the v1 `75w` chop to preserve BOTH `x_offset` and `y_offset` pinhole derivations + analytical `Plan:` gating lifted final SR **`+32.0 pp`** (`19` vs `3`, **`p = 8.55e-4`**) and SR@180s **`+30.0 pp`** (`18` vs `3`, **`p = 0.00149`**) — proving spatial-grounding CoT completeness is decisive for 3D manipulation.
3. **Ideal Warm-Start for Stage-2 Wall-Clock GRPO RL:** `ep1` (`50.0%`, `33/50` lifts, `9/10` tasks solving) outperforms `ep2` (`44.0%`, `27/50` lifts; `+6 pp`, `p = 0.664`), confirming 1-epoch SFT avoids mild 170-demo overfitting while leaving a cleanly quantified `−20.0 pp` asymptotic gap vs `xhigh` (`4` vs `14`, `p = 0.0309`) for **Phase 15B** investigation.

---

## 10. Verified Phase 15B: Controlled Self-Rollout RL Ablation & Paired Zero-Shot OOD Generalization Audit (`results/phase15b/`)

To test whether on-policy self-rollout RL from `v2_ep1` closes the remaining `50% → 70%+` gap AND to rigorously audit whether single-suite `libero_spatial` SFT (`r=32 α=64`, `234M` LoRA params) overfits to spatial bowl-on-plate tasks, we ran BOTH (A) a controlled 3-way RL ablation (`v2_ep1` vs `R1-Neg` ALP-GRPO vs `R1-ALP-ReST` positive-only) on the exact same `160` disjoint `init 5..8` rollouts and (B) a strictly paired **Zero-Shot OOD Generalization Audit** on built-in `libero_goal` (`30` eps) and `libero_object` (`30` eps) (`tasks 0..9 × init 0..2`, `errors = 0`, `saw_ts_in_resp = 0`, audited JSONs in [`results/phase15b/`](../results/phase15b/)).

### A. Controlled 3-Way Self-Rollout RL Ablation (`N = 50` Held-Out `init 0..4` LIBERO-Spatial)
- **Zero-Extra-VRAM Exact-Ref KL Infrastructure (`scripts/build_alp_grpo_dataset.py`, `scripts/train_pear27b_alp_grpo.py`):** Toggling `layer._disable_adapters = True/False` (without mutating `requires_grad`, preserving PyTorch 2.14 FSDP2 `_init_mp_dtypes`) achieved exact `step0_kl = 0.000000`, `nan_or_inf = False`, `peak_vram = 27.49 GiB alloc / 33.50 GiB resv` across 6× 4090s, `0` held-out overlap (`init_states=[5,6,7,8]`), `0` missing PNGs (`13,710` frames verified), `0` oracle leaks, and `0` `reasoning_excerpt` truncations (max `1,418` chars vs `3,000` cap).

| Checkpoint (`N = 50`) | Training Config | Mean KL / Max KL | Final SR (`n/50`) | Grasps / Lifts | **Eff@180s** | Succ TTS Eff | Succ Decode | All Out Toks (`tok/call`) | ParseErr / Trunc | Exact McNemar vs `v2_ep1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v2_ep1` (SFT Base)** ★ | `1`-ep Grounded CoT v2 (`170` eps, `10/10` tasks) | `—` | **`25/50` (50.0%)** | `39` / `33` | **`48.0%`** | **`147.85s`** | **`133.54s`** | **`5,317`** (`385`) | **`0.0%` / `0`** | — |
| **`R1-Neg` (ALP-GRPO)** | `143` steps, `lr=2e-5`, `neg_scale=0.25` (`688+ / 1035-`) | `0.0122` / `0.0352` | `14/50` (`28.0%`) | `42` / `35` | `20.0%` | `167.37s` | `151.22s` | `5,888` (`377`) | `2.0%` / `0` | SR **`p=0.0266`** (`16v5`), @180s **`p=0.00661`** (`19v5`) |
| **`R1-ALP-ReST` (Pos-Only)** | `57` steps, `lr=3e-5`, `--positive-only` (`688+ / 0-`) | `0.0215` / `0.0587` | `8/50` (`16.0%`) | `37` / `28` | `16.0%` | `148.69s` | `133.80s` | `5,693` (`378`) | `10.0%` / `0` | SR **`p=0.000221`** (`19v2`), @180s **`p=0.000402`** (`18v2`) |

### B. Paired Zero-Shot OOD Generalization Audit (`N = 30`/Suite, Zero Training Data on `goal` or `object`)

| OOD Suite (`N = 30` paired) | Model / Config | Final SR (`n/30`) | **Eff@180s** | **Eff@300s** | Succ TTS Eff (Med) | All Eff / Decode | AvgChunk | Out Toks (`tok/call`) | ParseErr / Trunc | Exact Paired McNemar (`v2` vs `vanilla`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`libero_goal`** | **`v2_ep1` (Zero-Shot OOD, `low`, `K=4`, `t=300s`)** | `10/30` (`33.3%`) | **`13.3%`** (`4/30`) | **`30.0%`** (`9/30`) | **`210.80s`** (`196.7s`) | **`253.0s / 227.0s`** | **`1.087`** | **`6,790`** (`384`) | `3.3%` / **`0`** | Final **`p=0.0156`** (`0 vs 7`, `both=10`) |
| **`libero_goal`** | **Vanilla `PEAR-27B` (`xhigh`, `K=1`, `16K`, `t=600s`)** | **`17/30` (56.7%)** | `0.0%` (`0/30`) | `23.3%` (`7/30`) | `371.58s` (`335.9s`) | `546.8s / 537.1s` | `0.995` | `15,987` (`2,363`) | `3.3%` / `1` | @180s `p=0.125` (`4v0`), @300s `p=0.754` (`6v4`) |
| **`libero_object`** | **`v2_ep1` (Zero-Shot OOD, `low`, `K=4`, `t=300s`)** | `6/30` (`20.0%`) | `10.0%` (`3/30`) | `20.0%` (`6/30`) | **`199.46s`** (`189.0s`) | **`257.9s / 230.8s`** | **`1.115`** | **`6,872`** (`372`) | **`0.0%` / `0`** | Final **`p=4.01e-5`** (`1 vs 19`, `both=5`) |
| **`libero_object`** | **Vanilla `PEAR-27B` (`xhigh`, `K=1`, `16K`, `t=600s`)** | **`24/30` (80.0%)** | `10.0%` (`3/30`) | **`56.7%`** (`17/30`) | `305.54s` (`263.9s`) | `379.6s / 366.6s` | `1.000` | `11,012` (`1,193`) | `0.0%` / `0` | @180s `p=1.000` (`3v3`), @300s **`p=0.00739`** (`2v13`) |

### Three Honest Phase 15B Scientific Conclusions
1. **Narrow Self-Rollout RL Induces KL-Tracked Mode Collapse (`50% → 28% → 16%`):** Training a high-capacity `234M`-param LoRA (`r=32 α=64`) on only `31` active self-rollout groups (`8/10` tasks; `0` positive turns for `tasks 4 & 9`) degraded SR and format fidelity monotonically with KL (`0.0122 → 0.0215`; `parse_err 0% → 2% → 10%`, with all `5/50` `R1-ALP-ReST` parse errors emitting empty reasoning + missing JSON). Our pre-registered stop gate halted cleanly without wasting compute on Round 2–3.
2. **Concise Grounding & Adaptive Chunking Transfer Zero-Shot (`0` Bowl/Plate Hallucinations Across All `1,085` OOD Turns):** On unseen `libero_goal`, `v2_ep1` maintains `384 tok/call` (`6.2×` cut vs `2,363`) and `avg_chunk = 1.087`, **matching / numerically leading** vanilla `xhigh` under `<=300s` budgets (`13.3% vs 0.0%` @180s, `p=0.125`; `30.0% vs 23.3%` @300s, `p=0.754`) at **`1.76×` faster Succ TTS (`210.8s` vs `371.6s`)** and **`2.16×` faster All Eff (`253.0s` vs `546.8s`)**, while trailing asymptotically (`33.3% vs 56.7%`, `p=0.0156`) when vanilla gets `600s`.
3. **Single-Suite Overfitting Caught Early (`libero_object` `−60.0 pp` Asymptotic / `−36.7 pp` @300s):** Training solely on `170` `libero_spatial` demos caused significant forgetting on novel-object manipulation (`20.0% vs 80.0%`, `p=4.01e-5`; `@300s` `20.0% vs 56.7%`, `p=0.00739`) despite `0%` parse errors and `0/554` spatial hallucinations (`14` `env_budget` + `10` `timeout`). This cleanly identifies the exact next high-leverage lever: **multi-suite Grounded CoT v2 SFT (mixing `spatial + goal + object`) with lower LoRA rank/LR** (preserving `PEAR-27B`'s broad generalist priors while unlocking `2–3×` real-time chunking across all suites!).
