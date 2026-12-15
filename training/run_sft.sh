#!/usr/bin/env bash
# SFT (cold start) for the search agent: Qwen3-1.7B + LoRA on the author's 3k search trajectories, single 5090.
# Loss only on assistant turns (verl MultiTurnSFTDataset); tool responses are context, not targets.
# Author: LlamaFactory full FT of Qwen3-8B, ZeRO-3, lr 1e-5, 4 epochs, cutoff 10240.
#
# Usage: EXP=sft-1.7b [MODEL=..] [EPOCHS=2] [LR=1e-4] bash run_sft.sh
set -x
WORK_DIR=$(cd "$(dirname "$0")" && pwd)
MODEL=${MODEL:-$HOME/models/Qwen3-1.7B}
EXP=${EXP:?set EXP}
EPOCHS=${EPOCHS:-2}
LR=${LR:-1e-4}            # LoRA: ~10x the full-FT learning rate
LORA=${LORA:-64}
BS=${BS:-16}

export TENSORBOARD_DIR=$WORK_DIR/tb/$EXP
cd $WORK_DIR
torchrun --standalone --nnodes=1 --nproc_per_node=1 -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$WORK_DIR/data/sft_train.parquet \
    data.val_files=$WORK_DIR/data/sft_val.parquet \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.multiturn.enable_thinking_key=enable_thinking \
    data.train_batch_size=$BS \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=6144 \
    data.truncation=error \
    model.partial_pretrain=$MODEL \
    model.enable_gradient_checkpointing=True \
    model.strategy=fsdp2 \
    model.lora_rank=$LORA \
    model.lora_alpha=$LORA \
    model.target_modules=all-linear \
    optim.lr=$LR \
    optim.lr_scheduler=cosine \
    optim.warmup_steps_ratio=0.05 \
    use_remove_padding=True \
    trainer.default_local_dir=$HOME/ckpts/ssqa/$EXP \
    trainer.project_name=SearchShortQA-local \
    trainer.experiment_name=$EXP \
    trainer.logger='["console","tensorboard"]' \
    trainer.total_epochs=$EPOCHS \
    trainer.save_freq=-1 \
    trainer.test_freq=50 \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 "$@"
