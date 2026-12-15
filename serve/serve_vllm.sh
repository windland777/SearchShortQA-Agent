#!/bin/bash
# Serve the models with vLLM 0.10.0 from the training environment.
#   bash serve/serve_vllm.sh ssqa   port 8000: "ssqa-sft" = Qwen3-1.7B-ssqa-sft (our SFT model)
#                                             "ssqa-calib" = + RL LoRA (calibrated reward, step 50), UNMERGED
#                                   (merging an RL LoRA into bf16 weights loses most of the update; see SearchShortQA
#                                    README finding 5)
#   bash serve/serve_vllm.sh base   port 8001: "qwen3-1.7b" = untrained Qwen3-1.7B, native tool calling (hermes parser)
# Runs in the foreground; start it in tmux:  tmux new -d -s vllm-ssqa "bash serve/serve_vllm.sh ssqa"
# Prefix caching is OFF: in vLLM 0.10.0 it corrupts multi-turn agent generations under concurrency (20 parallel
# agents: 4-6 of 20 trajectories degenerate into "the the the ..." / whitespace; 0 of 20 with it off or sequential).
set -e
WHICH=${1:-ssqa}
VLLM=$HOME/venvs/verl/bin/vllm
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-WARNING}
case $WHICH in
  ssqa)
    exec $VLLM serve $HOME/models/Qwen3-1.7B-ssqa-sft --host 127.0.0.1 --served-model-name ssqa-sft --port ${PORT:-8000} \
      --enable-lora --max-lora-rank 64 --max-loras 1 \
      --lora-modules ssqa-calib=$HOME/ckpts/ssqa/rl-calib-1.7b/global_step_50/actor/lora_adapter \
      --gpu-memory-utilization ${GPU_UTIL:-0.45} --max-model-len 8192 --max-num-seqs ${MAX_SEQS:-64} \
      --no-enable-prefix-caching --seed 0 --disable-log-requests
    ;;
  base)
    exec $VLLM serve $HOME/models/Qwen3-1.7B --host 127.0.0.1 --served-model-name qwen3-1.7b --port ${PORT:-8001} \
      --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
      --gpu-memory-utilization ${GPU_UTIL:-0.30} --max-model-len 16384 --max-num-seqs ${MAX_SEQS:-64} \
      --no-enable-prefix-caching --seed 0 --disable-log-requests
    ;;
  *) echo "usage: $0 ssqa|base"; exit 1;;
esac
