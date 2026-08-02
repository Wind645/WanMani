#!/usr/bin/env bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/ssv2/cleaned_easy_templates_v1_h264_motion25_pairs}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-/mnt/dataset/yumi/wzk/robot_MT/ssv2/cleaned_easy_templates_v1_h264_motion25_pairs/videocof_ssv2_template_pairs_10k/videocof_metadata.json}"
export OUTPUT_DIR="${OUTPUT_DIR:-output_videocof_cache_ssv2_motion25_template_pairs_10k}"
export NUM_GPUS="${NUM_GPUS:-8}"
export VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
export PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
export PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
export PROMPT_MODE="${PROMPT_MODE:-target}"
export CACHE_MODE="${CACHE_MODE:-all}"
export SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
export REASONING_FRAMES="${REASONING_FRAMES:-25}"
export TARGET_FRAMES="${TARGET_FRAMES:-25}"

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
  --source_frames="${SOURCE_FRAMES}" \
  --reasoning_frames="${REASONING_FRAMES}" \
  --target_frames="${TARGET_FRAMES}" \
  --tokenizer_max_length=512 \
  --vae_mini_batch=1 \
  --dtype=bf16 \
  --vae_encode_mode=mode \
  --prompt_mode="${PROMPT_MODE}" \
  --cache_mode="${CACHE_MODE}"
