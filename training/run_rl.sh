#!/usr/bin/env bash
# SearchShortQA GRPO on a single RTX 5090 Laptop (24GB): multi-turn search agent, LoRA, vLLM async server.
#
# Differences from the author's 8xH100 script (verl/scripts/run_grpo.sh):
#   - rollout.name=vllm (author: sglang; SGLang has no sm_120 build in our env). Requires the [SSQA-PATCH]es:
#     stop at </google_search> + return text, and LoRA support in the async server.
#   - LoRA instead of full fine-tuning; smaller batch / response length; judge = DeepSeek API instead of local 32B.
#
# Usage:  EXP=<name> [MODEL=..] [STEPS=..] [BS=..] [N=..] bash run_rl.sh [extra hydra overrides]
set -x
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
MODEL=${MODEL:-$HOME/models/Qwen3-1.7B}
EXP=${EXP:?set EXP}
STEPS=${STEPS:-100}
BS=${BS:-16}            # questions per step
N=${N:-8}               # samples per question (GRPO group size)
RESP=${RESP:-4096}      # whole multi-turn response incl. tool responses (tokens)
TOK=${TOK:-8192}        # token budget per micro-batch for actor update (must be >= prompt+response)
LR=${LR:-1e-5}
LORA=${LORA:-64}
VAL=${VAL:-data/val200.parquet}
TEST_FREQ=${TEST_FREQ:-25}
VAL_BEFORE=${VAL_BEFORE:-True}
REWARD=${REWARD:-search_reward.py}
# Memory: in async mode the vLLM engine lives in the SAME process as the FSDP actor, and vLLM sizes its KV cache as
# GPU_UTIL * total - (everything this process already holds, incl. the actor's fp32 weights).
# 1.7B: actor fp32 6.8GB + vLLM bf16 weights 3.4GB -> with GPU_UTIL=0.4 only 0.6GB KV is left (fails).
# Offloading actor params to CPU during rollout + GPU_UTIL=0.6 gives several GB of KV.
# vLLM also refuses to start unless FREE memory >= GPU_UTIL * total: at startup only ~15.2/23.9GB is free
# (Windows desktop ~1.6GB + actor process ~7GB), so 0.7 (16.7GB) fails and 0.6 (14.3GB) fits.
GPU_UTIL=${GPU_UTIL:-0.6}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}

export HYDRA_FULL_ERROR=1
export VLLM_USE_V1=1
export TOKENIZERS_PARALLELISM=false
export TENSORBOARD_DIR=$WORK_DIR/tb/$EXP
export VERL_ROLLOUT_STOP="</google_search>"
export SEARCH_CACHE_PATH=${SEARCH_CACHE_PATH:-$WORK_DIR/cache/search.sqlite}
export SEARCH_BACKEND=${SEARCH_BACKEND:-yandex}   # measured: yandex 13.6 q/s; ddgs hard-disables bing; auto wastes time on blocked engines
export SEARCH_TIMEOUT=${SEARCH_TIMEOUT:-20}
export JUDGE_CACHE_PATH=${JUDGE_CACHE_PATH:-$WORK_DIR/cache/judge.sqlite}
export JUDGE_API_KEY_FILE=${JUDGE_API_KEY_FILE:-$HOME/.secrets/deepseek_key}
if [ -z "$JUDGE_MODE" ]; then
  if [ -s "$JUDGE_API_KEY_FILE" ]; then export JUDGE_MODE=llm; else export JUDGE_MODE=rule; fi
fi
echo "JUDGE_MODE=$JUDGE_MODE"
# Host RAM (WSL 24GB) is tight with actor params offloaded to CPU: cap Ray's shared-memory object store (default
# ~30% of RAM; batches here are a few hundred MB) and let swap absorb short spikes instead of OOM-killing workers.
export RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.97}
# Ray's memory monitor kills whole worker PROCESSES near the threshold; it killed tasks hosted in the actor/vLLM
# process twice (-> "Pointer argument cannot be accessed from Triton (cpu tensor?)" crash). Disable it and let the
# kernel push idle processes to swap (16GB) instead.
export RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms:-0}
OBJ_STORE=${OBJ_STORE:-4000000000}
AGENT_WORKERS=${AGENT_WORKERS:-1}   # each agent-loop worker process costs ~1.4GB host RAM
# vLLM concurrency cap (verl default 1024). With fast search, ~200 trajectories hit their 2nd turn at once and the
# LoRA (punica) kernels crashed on the huge batch ("Pointer argument ... cpu tensor?" / "CUDA error: invalid
# argument"). The KV cache (~100k tokens) cannot hold more than ~25-60 such sequences anyway.
MAX_SEQS=${MAX_SEQS:-64}
# host-memory sampler (one line / 30s) -> mem_$EXP.log, stops with the run
( while true; do echo "$(date +%T) $(free -m | awk '/Mem:/{printf "used=%dM avail=%dM", $3, $7}') $(free -m | awk '/Swap:/{printf "swap=%dM", $3}')"; sleep 30; done ) > $WORK_DIR/mem_$EXP.log 2>&1 &
MEM_PID=$!
trap "kill $MEM_PID 2>/dev/null" EXIT

ray stop --force 2>/dev/null
cd $WORK_DIR
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files=$WORK_DIR/data/train.parquet \
    data.val_files=$WORK_DIR/$VAL \
    data.prompt_key=prompt \
    data.return_raw_chat=True \
    data.train_batch_size=$BS \
    data.max_prompt_length=2048 \
    data.max_response_length=$RESP \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=True \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.model.lora_rank=$LORA \
    actor_rollout_ref.model.lora_alpha=$LORA \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.ppo_mini_batch_size=$BS \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$TOK \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_UTIL \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.max_num_seqs=$MAX_SEQS \
    actor_rollout_ref.rollout.n=$N \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=custom \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=5 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$WORK_DIR/tool_config.yaml \
    actor_rollout_ref.rollout.agent.num_workers=$AGENT_WORKERS \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$TOK \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$TOK \
    reward_model.reward_manager=batch \
    custom_reward_function.path=$WORK_DIR/$REWARD \
    custom_reward_function.name=compute_score_batch \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=SearchShortQA-local \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir=$HOME/ckpts/ssqa/$EXP \
    trainer.rollout_data_dir=$WORK_DIR/rollouts/$EXP \
    trainer.validation_data_dir=$WORK_DIR/val_gen/$EXP \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.test_freq=$TEST_FREQ \
    trainer.val_before_train=$VAL_BEFORE \
    trainer.resume_mode=auto \
    trainer.total_training_steps=$STEPS \
    trainer.total_epochs=1 \
    +ray_kwargs.ray_init.object_store_memory=$OBJ_STORE "$@"
