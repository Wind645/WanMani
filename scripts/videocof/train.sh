#!/usr/bin/env bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-datasets/videocof}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-datasets/videocof/metadata.json}"
export OUTPUT_DIR="${OUTPUT_DIR:-output_videocof}"
export EXCLUDE_ACTION_SUBSTRING="${EXCLUDE_ACTION_SUBSTRING:-Failed_Interaction}"
export PROMPT_MODE="${PROMPT_MODE:-target}"
export TRACKER_BACKEND="${TRACKER_BACKEND:-wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-wan-move}"
export WANDB_ENTITY="${WANDB_ENTITY:-wind645-southern-university-of-science-and-technology}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-$(basename "${OUTPUT_DIR}")}"

accelerate launch --mixed_precision="bf16" scripts/videocof/train.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${TRAIN_DATA_DIR}" \
  --train_data_meta="${TRAIN_DATA_META}" \
  --output_dir="${OUTPUT_DIR}" \
  --tracker_backend="${TRACKER_BACKEND}" \
  --tracker_project_name="${WANDB_PROJECT}" \
  --tracker_entity="${WANDB_ENTITY}" \
  --tracker_run_name="${WANDB_RUN_NAME}" \
  --video_sample_size=640 \
  --video_sample_stride=1 \
  --source_frames=25 \
  --reasoning_frames=25 \
  --target_frames=25 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=100 \
  --learning_rate=2e-5 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --use_lora \
  --lora_rank=32 \
  --lora_alpha=32 \
  --lora_dropout=0.0 \
  --seed=42 \
  --gradient_checkpointing \
  --low_vram \
  --exclude_action_substring="${EXCLUDE_ACTION_SUBSTRING}" \
  --prompt_mode="${PROMPT_MODE}"
