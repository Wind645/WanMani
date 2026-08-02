#!/usr/bin/env bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/generated/motion_transfer}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-/mnt/dataset/yumi/wzk/robot_MT/generated/motion_transfer/motion_transfer_metadata_cycle.json}"
export OUTPUT_DIR="${OUTPUT_DIR:-output_videocof_cache}"
export NUM_GPUS="${NUM_GPUS:-8}"
export VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-640}"
export PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
export PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
export EXCLUDE_ACTION_SUBSTRING="${EXCLUDE_ACTION_SUBSTRING:-Failed_Interaction}"
export PROMPT_MODE="${PROMPT_MODE:-target}"
export CACHE_MODE="${CACHE_MODE:-all}"

torchrun --nproc_per_node="${NUM_GPUS}" scripts/videocof/preprocess_cached_training_data.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${TRAIN_DATA_DIR}" \
  --train_data_meta="${TRAIN_DATA_META}" \
  --output_dir="${OUTPUT_DIR}" \
  --video_sample_size="${VIDEO_SAMPLE_SIZE}" \
  --video_sample_stride=1 \
  --preprocess_batch_size="${PREPROCESS_BATCH_SIZE}" \
  --dataloader_num_workers="${PREPROCESS_WORKERS}" \
  --source_frames=25 \
  --reasoning_frames=25 \
  --target_frames=25 \
  --tokenizer_max_length=512 \
  --vae_mini_batch=1 \
  --dtype=bf16 \
  --vae_encode_mode=mode \
  --exclude_action_substring="${EXCLUDE_ACTION_SUBSTRING}" \
  --prompt_mode="${PROMPT_MODE}" \
  --cache_mode="${CACHE_MODE}"
