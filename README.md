# RUA-Research: Forensic Verification & Oracle-Masking Ablation of Neso (`Neso-4B`) on LIBERO-Spatial

Independent reproduction, forensic audit, and controlled oracle-masking ablation of **Neso** ([`molinx-ai/Neso`](https://github.com/molinx-ai/Neso), [`arXiv:2612.02557`](https://arxiv.org/abs/2612.02557)) on **LIBERO-Spatial**, establishing an empirical foundation for CCF-A research on Robot-Use Agent (RUA) post-training.

---

## Research Goal & Core Hypothesis

Our forensic audit of `molinx-ai/Neso` ([`docs/01_survey_and_forensic_audit.md`](docs/01_survey_and_forensic_audit.md)) revealed that Neso's MCP environment leaks the live simulator predicate `task_success: bool` directly into every robot action response (`neso/environments/mcp/control.py:582`), documents it in MCP tool schemas (`schemas.py`), and enforces an `isError=true` refusal (`"Task objective is already complete"`) on any subsequent action (`worker.py:587-588`).

**Core diagnostic question:**
1. Does `molinx-ai/Neso-4B` independently reproduce its reported **71.6%** LIBERO-Spatial success rate under the unmodified official harness?
2. How much of `Neso-4B`'s performance depends on the simulator's live `task_success` oracle vs. genuine visual self-verification (the real-world **"Done-is-Done"** gap)?

---

## Hardware & Environment Setup

- **Compute node:** 8× modded 48 GB NVIDIA RTX 4090 (GPUs `0–5` used for 6-way parallel SGLang + Codex adapter inference; GPU 6 spare; GPU 7 untouched), 128 CPUs, 196 GiB available RAM.
- **Inference stack (Python 3.12):**
  - Model: `molinx-ai/Neso-4B` (`Qwen3_5ForConditionalGeneration`, BF16, ~9.3 GB weights; ~41.4 GiB allocated per GPU with `--context-length 65536`).
  - Serving: `sglang==0.5.21`, `torch==2.13.0+cu130`, `transformers==5.12.1`, `mcp==2.3.0`, `third_party/slime@b2182cc5`.
  - Agent loop: OpenAI Codex CLI (`codex exec --skip-git-repo-check --json`) talking to `tools.run_codex_adapter` (OpenAI Responses API, `requires_openai_auth = false`) → `sglang.launch_server`.
- **Simulator stack:** Isolated subprocess via `LIBERO_PY_EXECUTABLE` with upstream `LIBERO`, `robosuite`, `mujoco`, and pure-CPU `MUJOCO_GL=osmesa` (`PYOPENGL_PLATFORM=osmesa`, `CUDA_VISIBLE_DEVICES=""`, 0 GPU VRAM).
- **Important repo note:** `molinx-ai/Neso` ships without `pyproject.toml`/`setup.py`; install dependencies via `pip install -r requirements.txt` + `pip install --no-deps -e ./third_party/slime` and run tools with `PYTHONPATH="$PWD"`.

---

## Paired Experiment Design (100 LIBERO-Spatial Episodes)

- **Dataset:** All **10 LIBERO-Spatial tasks × 10 fixed initial states (`0..9`) = 100 paired episodes** (generated via `tools.generate_eval_tasks --suites libero_spatial --init-states 0 1 2 3 4 5 6 7 8 9`).
- **Decoding & runtime parity:** Identical checkpoint (`Neso-4B`), `--model Neso`, `--reasoning-effort medium`, `--pipeline raw`, `--context-length 65536`, `temperature=1.0`, `--max-new-tokens 16384`, `--timeout 600`, `--tool-timeout 300`, `--concurrency 3` per GPU across 6 GPUs (GPUs 0–5).
- **Run A (Vanilla `Neso-4B`):** Unmodified `molinx-ai/Neso` harness.
- **Run B (Oracle-Masked `Neso-4B`):** Exact 3-file schema-safe patch [`patches/mask_task_success.patch`](patches/mask_task_success.patch) applied to a clean copy of `molinx-ai/Neso`:
  1. `neso/environments/worker.py`: removes post-success `RuntimeError("Task objective is already complete")` (`isError=true` leak).
  2. `neso/environments/mcp/control.py`: removes `task_success` from `action_observation()` return payload and capture-failure error string.
  3. `neso/environments/mcp/schemas.py`: removes `task_success` from `action_outcome_schema()` (so `server.py:177` `jsonschema.validate` passes with 0 schema errors) and updates MCP server/tool descriptions to match.
  - **External scorer integrity:** `Outcome._finish_move()` (`neso/environments/outcome.py`) reads `move["outcome"]` directly from the simulator controller (`control.<op>()`), completely independent of `action_observation()`. Both final `task_success` and `ever_task_success` remain recorded in `outcome.json` / `result.json`.

---

## Current Experiment Status & Results

> **Status:** Run A (Vanilla) **completed**; Run B (Oracle-Masked) **currently running** on GPUs 0–5. Full verified per-task tables, trajectory excerpts, and failure-mode breakdown will be synced here once Run B completes and passes verification.

### 2-Episode End-to-End Smoke Test (GPU 0, Peak 41.4 GiB VRAM)

| Variant | Success Rate | Wall Time | MCP Calls/Ep | MCP/Schema Errors | `task_success` Seen in Tool Resp |
| --- | :---: | :---: | :---: | :---: | :---: |
| Vanilla (`Neso-4B`) | **2 / 2** | 62 s | 10–12 | **0** | 8–10 |
| Oracle-Masked (`Neso-4B`) | **1 / 2** | 97 s | 19–20 | **0** | **0** |

*(In the masked smoke test, Episode 0 prematurely stopped claiming task completion despite `task_success=False`, with zero schema/MCP errors.)*

### 100-Episode Paired Benchmark (All 10 LIBERO-Spatial Tasks × 10 Init States)

| Run | Condition | Episodes | Completed | Timeouts (600s) | Other Errors | Success Rate | Wall Time |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run A** | Vanilla `Neso-4B` (unmodified) | 100 | 69 | 27 | 4 (Codex exit-1) | **65 / 100 (65.0%)** | 33.3 min (2,001 s) |
| **Run B** | Oracle-Masked `Neso-4B` (`mask_task_success.patch`) | 100 | *in progress* | *in progress* | *in progress* | *in progress* | *in progress* |

*(Run A's 65.0% SR on 100 episodes is statistically consistent with the paper's reported 71.6% ± 4.5% SE on 500 episodes. Detailed per-task tables, `ever_task_success` vs. final `task_success` breakdowns, token/step statistics, and redacted trajectory transcripts will be populated upon Run B completion and audit.)*

---

## Repository Structure

```text
.
├── README.md                              # Project overview, setup, paired experiment status & results
├── docs/
│   └── 01_survey_and_forensic_audit.md    # Verified Phase 1–2 survey, CCF-A taxonomy & Neso forensic audit
├── patches/
│   └── mask_task_success.patch            # Verified 3-file schema-safe patch for Run B (git apply --check clean)
├── results/                               # (Pending Run B) Lightweight JSON summaries & trajectory excerpts
└── scripts/                               # (Pending Run B) Eval orchestration & analysis scripts
```
