#!/bin/bash
# Evaluate RL checkpoints on the full test set EXACTLY as the policy ran during training: SFT base weights + the
# trained LoRA applied by vLLM as a separate low-rank path (unmerged), via verl val_only + resume from checkpoint.
#
# Why not merge: merging the RL LoRA into bf16 weights loses 74-89% of the update (merge_loss.py) -- typical
# |dW| ~1e-5 is below the bf16 resolution of weights ~2e-2, so round-to-nearest drops most elements' change
# (only 8-21% of weights change at all). The merged model is a heavily attenuated policy.
#
# Usage: bash run_eval_lora.sh <run-name>:<.../global_step_N> [...]
# Run in the same Python environment as run_rl.sh.
cd "$(dirname "$0")"
for spec in "$@"; do
  RUN_NAME=${spec%%:*}; CK=${spec#*:}
  if [ ! -f "$CK/actor/model_world_size_1_rank_0.pt" ]; then echo "[eval] $RUN_NAME: no actor weights in $CK -> skip"; continue; fi
  if [[ ! $RUN_NAME =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ || -e "val_gen/$RUN_NAME" || -e "tb/$RUN_NAME" || -e "$RUN_NAME.log" ]]; then
    echo "Choose a new run name (letters, digits, hyphen, underscore)" >&2
    continue
  fi
  echo "[eval] $(date +%T) $RUN_NAME <- $CK (SFT base + unmerged LoRA)"
  RUN_NAME=$RUN_NAME MODEL=$HOME/models/Qwen3-1.7B-ssqa-sft LORA=64 VAL=data/test_full.parquet VAL_BEFORE=True STEPS=200 \
    bash run_rl.sh trainer.val_only=True trainer.rollout_data_dir=null \
    trainer.resume_mode=resume_path trainer.resume_from_path=$CK trainer.del_local_ckpt_after_load=False \
    > $RUN_NAME.log 2>&1
  echo "[eval] $(date +%T) $RUN_NAME exit=$? : $(grep -a -o "val-core/[^ ]*acc/mean@1:[0-9.]*" $RUN_NAME.log | tail -1)" \
       "| first LoRA sync: $(grep -a -o 'sum|B|=[0-9.]*' $RUN_NAME.log | head -1)"
  grep -a -n -E "Traceback|Error executing" $RUN_NAME.log | head -3
done
echo "[eval] DONE"
