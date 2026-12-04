#!/usr/bin/env bash
# Stage-2 Oracle-Free Multi-Turn RL Smoke Test (1-round FSDP2 LoRA GRPO via RoboHarness-RL + veRL@8718ca30)
# Tuned for Qwen/Qwen3.5-4B on 1 or 2-4 idle 48GB RTX 4090 GPUs on `compute-node`.
#
# === One-time setup (stage locally + rsync to compute-node if offline) ===
#   git clone --depth 1 https://github.com/aim-uofa/RoboHarness-RL.git "$ROBOHARNESS_ROOT"
#   git -C "$ROBOHARNESS_ROOT" apply patches/roboharness_init_lora_zero_mtp.patch
#   git clone https://github.com/volcengine/verl.git "$VERL_SOURCE_ROOT"
#   git -C "$VERL_SOURCE_ROOT" checkout --detach 8718ca30a3f002f93b7c4fd99b9b2506718681bc
#   git -C "$VERL_SOURCE_ROOT" apply "$ROBOHARNESS_ROOT/third_party/verl/roboharness_rl.patch"
#   git -C "$VERL_SOURCE_ROOT" apply patches/verl_sglang0521_compat.patch
#   pip install --no-deps -e "$VERL_SOURCE_ROOT"
#   pip install --no-deps -e "$ROBOHARNESS_ROOT"
#   # Extra deps needed by veRL/RoboHarness-RL: ray, hydra-core, omegaconf, tensordict, TransferQueue, pandas, pyarrow, codetiming, peft, liger-kernel
#
# === Usage ===
#   CUDA_VISIBLE_DEVICES=6 \
#   VERL_PY=~/data/neso-verify/envs/neso312/bin/python \
#   ROBOHARNESS_ROOT=~/data/neso-verify/runC/stage2/RoboHarness-RL \
#   VERL_SOURCE_ROOT=~/data/neso-verify/runC/stage2/verl \
#   BASE_MODEL=~/data/neso-verify/runC/models/Qwen3.5-4B \
#   REPLAY_DIR=~/data/neso-verify/runC/rl_smoke/replay \
#   OUT_DIR=~/data/neso-verify/runC/rl_smoke/out \
#   NGPU=1 N_ROLLOUTS=6 STEPS=2 bash scripts/run_rl_stage2_smoke.sh

set -euo pipefail

: "${VERL_PY:?Set VERL_PY to Python interpreter with patched veRL + RoboHarness-RL}"
: "${ROBOHARNESS_ROOT:?Set ROBOHARNESS_ROOT to RoboHarness-RL checkout}"
: "${VERL_SOURCE_ROOT:?Set VERL_SOURCE_ROOT to patched verl@8718ca30 checkout}"
: "${BASE_MODEL:?Set BASE_MODEL to local Qwen3.5-4B (or Stage-1 SFT merged) dir}"
: "${REPLAY_DIR:?Set REPLAY_DIR to output dir of scripts/build_verl_replay.py}"
: "${OUT_DIR:?Set OUT_DIR to new smoke-test output dir}"

NGPU=${NGPU:-1}
N_ROLLOUTS=${N_ROLLOUTS:-6}          # Episodes replayed per group (must be <= min_episodes_per_eligible_group)
STEPS=${STEPS:-1}                    # 1-2 veRL outer steps for smoke test
PPO_MINI=${PPO_MINI:-2}              # Prompts per mini-batch
LR=${LR:-1.5e-5}
PROMPT_LEN=${PROMPT_LEN:-16384}      # 16K for fast 1-GPU 48GB smoke; 32768-49152 for multi-GPU full RL
RESP_LEN=${RESP_LEN:-2048}
MAX_TOK=${MAX_TOK:-$((PROMPT_LEN + RESP_LEN))}
ROWS_PER_EPISODE=${ROWS_PER_EPISODE:-4}
ROLLOUT_BACKEND=${ROLLOUT_BACKEND:-sglang} # Verified on sglang 0.5.21 + patches/verl_sglang0521_compat.patch
ROLLOUT_GPU_UTIL=${ROLLOUT_GPU_UTIL:-0.25} # Keep low for 48GB 4090 (rollout engine is bypassed by replay loop!)
CKPT_DIR=${CKPT_DIR:-$OUT_DIR/ckpt}

mkdir -p "$OUT_DIR/logs" "$CKPT_DIR"
unset PYTORCH_CUDA_ALLOC_CONF        # Required by sglang 0.5.21 memory pool compatibility
export PYTHONPATH="$ROBOHARNESS_ROOT:$VERL_SOURCE_ROOT:${PYTHONPATH:-}"
# Ensure libcudart.so.13 from torch cu130 site-packages is visible to Ray/SGLang workers
SITE_DIR=$("$VERL_PY" -c 'import site; print(site.getsitepackages()[0])')
if [ -d "$SITE_DIR/nvidia/cu13/lib" ]; then
  export LD_LIBRARY_PATH="$SITE_DIR/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export VLLM_NO_USAGE_STATS=1 RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
export ROBOHARNESS_REPLAY_ROOT="$REPLAY_DIR/replay_root"
export ROBOHARNESS_REPLAY_STRICT_PROMPT=0   # 0 for codex.jsonl smoke replay; set 1 with adapter --record-dir
export ROBOHARNESS_ROWS_PER_EPISODE="$ROWS_PER_EPISODE"
export ROBOHARNESS_REPLAY_ROW_CONCURRENCY=8
export ROBOHARNESS_EPISODE_WEIGHT=episode
export ROBOHARNESS_GROUP_MEAN=episode
export ROBOHARNESS_INVALID_PENALTY=0.05
export ROBOHARNESS_INVALID_CAP=0.5

# 1. Initialize zero-delta LoRA starter adapter (rank=16, alpha=32, all 12 Qwen3.5 projections, excluding visual & mtp)
ADAPTER_INIT="$OUT_DIR/lora_zero"
if [ ! -f "$ADAPTER_INIT/adapter_config.json" ]; then
  "$VERL_PY" -m roboharness_rl.rl.init_lora_zero --base "$BASE_MODEL" --out "$ADAPTER_INIT" --rank 16 --alpha 32
fi

# Determine train_batch_size from replay_pool.parquet (cap at 2 groups for fast smoke test if >2)
BATCH_GROUPS=$("$VERL_PY" -c "
import pyarrow.parquet as pq
t = pq.read_table('$REPLAY_DIR/replay_pool.parquet')
print(min(t.num_rows, int('${MAX_GROUPS:-2}')))
")
echo "[stage2-smoke] GPUs=$NGPU backend=$ROLLOUT_BACKEND groups=$BATCH_GROUPS N=$N_ROLLOUTS rows/ep=$ROWS_PER_EPISODE prompt_len=$PROMPT_LEN"

trap '"$VERL_PY" -m ray.scripts.scripts stop --force > /dev/null 2>&1 || true' EXIT

# 2. Launch 1-round FSDP2 LoRA GRPO update via patched veRL (verified on 1x 48GB RTX 4090: 25.9 GiB alloc / 35.6 GiB smi)
"$VERL_PY" -m verl.trainer.main_ppo \
  hydra.run.dir="$OUT_DIR/logs/hydra" hydra.job.chdir=False \
  algorithm.adv_estimator=roboharness_grpo algorithm.use_kl_in_reward=False \
  data.train_files="$REPLAY_DIR/replay_pool.parquet" data.val_files="$REPLAY_DIR/val_dummy.parquet" \
  data.shuffle=False data.train_batch_size="$BATCH_GROUPS" \
  data.max_prompt_length="$PROMPT_LEN" data.max_response_length="$RESP_LEN" \
  data.dataloader_num_workers=0 data.filter_overlong_prompts=False \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path="$BASE_MODEL" \
  actor_rollout_ref.model.lora_adapter_path="$ADAPTER_INIT" \
  actor_rollout_ref.model.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 actor_rollout_ref.model.lora.merge=True \
  "actor_rollout_ref.model.target_modules=[in_proj_a,o_proj,k_proj,in_proj_qkv,gate_proj,v_proj,in_proj_b,up_proj,out_proj,q_proj,down_proj,in_proj_z]" \
  "actor_rollout_ref.model.exclude_modules=.*(?:visual|mtp).*" \
  actor_rollout_ref.model.use_fused_kernels=True \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_TOK" \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_TOK" \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$MAX_TOK" \
  actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.shuffle=True \
  actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
  actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_c=3.0 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0.001 \
  actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
  actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name="$ROLLOUT_BACKEND" actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.calculate_log_probs=False \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_GPU_UTIL" \
  actor_rollout_ref.rollout.n="$N_ROLLOUTS" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.prompt_length="$PROMPT_LEN" actor_rollout_ref.rollout.response_length="$RESP_LEN" \
  actor_rollout_ref.rollout.agent.num_workers=4 \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$ROBOHARNESS_ROOT/configs/agent_loop.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=roboharness_replay \
  trainer.logger="[console]" trainer.project_name=rua_stage2_smoke trainer.experiment_name=smoke1 \
  trainer.n_gpus_per_node="$NGPU" trainer.nnodes=1 trainer.val_before_train=False trainer.test_freq=-1 \
  trainer.save_freq=1 trainer.max_actor_ckpt_to_keep=1 \
  +actor_rollout_ref.actor.checkpoint.save_lora_only=True \
  trainer.total_training_steps="$STEPS" \
  +roboharness.lora_export_dir="$OUT_DIR" \
  trainer.default_local_dir="$CKPT_DIR" 2>&1 | tee "$OUT_DIR/verl_smoke.log"

# 3. Verify LoRA adapter export & merge back into BF16 weights
if [ -f "$OUT_DIR/lora_step1/adapter_config.json" ]; then
  echo "[stage2-smoke] Merging exported LoRA adapter..."
  "$VERL_PY" -m roboharness_rl.rl.merge_lora \
    --base "$BASE_MODEL" --adapter "$OUT_DIR/lora_step1" --out "$OUT_DIR/merged_step1"
  echo "[stage2-smoke] MERGE_OK -> $OUT_DIR/merged_step1"
fi
