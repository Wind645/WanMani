#!/usr/bin/env bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
# export CACHED_DATA_DIR="${CACHED_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_cache_ssv2_motion25_template_pairs_10k}"
export CACHED_DATA_DIR="${CACHED_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_cache_robotwin_bridgev2_ssv2_dataset7_mixed_40k}"
export CACHED_DATA_META="${CACHED_DATA_META:-${CACHED_DATA_DIR}/manifest.json}"
# export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/ssv2_finetune}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/bridgev2_ssv2_robotwin_human2robot_v2}"
export NUM_GPUS="${NUM_GPUS:-8}"
export ROPE_SEGMENT_GAP="${ROPE_SEGMENT_GAP:-5}"
export NUM_EPOCHS="${NUM_EPOCHS:-4}"
export TRACKER_BACKEND="${TRACKER_BACKEND:-wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-WanWorld}"
export WANDB_ENTITY="${WANDB_ENTITY:-wind645-southern-university-of-science-and-technology}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-$(basename "${OUTPUT_DIR}")}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}}"
export WANDB_RESUME="${WANDB_RESUME:-allow}"
export RESUME_FROM="${RESUME_FROM:-}"

accelerate launch --num_processes="${NUM_GPUS}" --mixed_precision="bf16" scripts/videocof/train.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --cached_data_dir="${CACHED_DATA_DIR}" \
  --cached_data_meta="${CACHED_DATA_META}" \
  --output_dir="${OUTPUT_DIR}" \
  --tracker_backend="${TRACKER_BACKEND}" \
  --tracker_project_name="${WANDB_PROJECT}" \
  --tracker_entity="${WANDB_ENTITY}" \
  --tracker_run_name="${WANDB_RUN_NAME}" \
  --tracker_resume "${WANDB_RESUME}" \
  --source_frames=25 \
  --reasoning_frames=25 \
  --target_frames=25 \
  --use_motion_transfer_temporal_positions \
  --motion_transfer_temporal_index_mode="shared_source_ground" \
  --triplet_attention_mode="source_self_only" \
  --rope_segment_gap="${ROPE_SEGMENT_GAP}" \
  --source_future_noise_prob=0.0 \
  --source_future_noise_latents=0 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs="${NUM_EPOCHS}" \
  --checkpointing_steps=100 \
  --learning_rate=1e-4 \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=100 \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --max_grad_norm=0.2 \
  --use_lora \
  --lora_rank=32 \
  --lora_alpha=32 \
  --lora_dropout=0.0 \
  --seed=42 \
  --resume_from_checkpoint "${RESUME_FROM}" \
  --gradient_checkpointing
# Before 17600, no prediction, after 17600, predict the future conditionally. Then 19400, from 0.3 to 0.5 prob
# Then at 21800, from 0.5 to 1
# --resume_from_checkpoint "latest" \
  # --resume_from_checkpoint "${RESUME_FROM}" \
