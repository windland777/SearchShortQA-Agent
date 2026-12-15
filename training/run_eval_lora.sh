#!/bin/bash
# Evaluate RL checkpoints on the full test set EXACTLY as the policy ran during training: SFT base weights + the
# trained LoRA applied by vLLM as a separate low-rank path (unmerged), via verl val_only + resume from checkpoint.
#
# Why not merge: merging the RL LoRA into bf16 weights loses 74-89% of the update (merge_loss.py) -- typical
# |dW| ~1e-5 is below the bf16 resolution of weights ~2e-2, so round-to-nearest drops most elements' change
# (only 8-21% of weights change at all). The merged model is a heavily attenuated policy.
#
# Usage: bash run_eval_lora.sh <exp-name>:<.../global_step_N> [...]
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib"
source ~/venvs/verl/bin/activate
cd "$(dirname "$0")"
for spec in "$@"; do
  EXP=${spec%%:*}; CK=${spec#*:}
  if [ ! -f "$CK/actor/model_world_size_1_rank_0.pt" ]; then echo "[eval] $EXP: no actor weights in $CK -> skip"; continue; fi
  if [[ ! $EXP =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ || -e "val_gen/$EXP" || -e "tb/$EXP" || -e "$EXP.log" ]]; then
    echo "Choose a new experiment name (letters, digits, hyphen, underscore)" >&2
    continue
  fi
  echo "[eval] $(date +%T) $EXP <- $CK (SFT base + unmerged LoRA)"
  EXP=$EXP MODEL=$HOME/models/Qwen3-1.7B-ssqa-sft LORA=64 VAL=data/test_full.parquet VAL_BEFORE=True STEPS=200 \
    bash run_rl.sh trainer.val_only=True trainer.rollout_data_dir=null \
    trainer.resume_mode=resume_path trainer.resume_from_path=$CK trainer.del_local_ckpt_after_load=False \
    > $EXP.log 2>&1
  echo "[eval] $(date +%T) $EXP exit=$? : $(grep -a -o "val-core/[^ ]*acc/mean@1:[0-9.]*" $EXP.log | tail -1)" \
       "| first LoRA sync: $(grep -a -o 'sum|B|=[0-9.]*' $EXP.log | head -1)"
  grep -a -n -E "Traceback|Error executing" $EXP.log | head -3
done
echo "[eval] DONE"
