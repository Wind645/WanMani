#!/usr/bin/env bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export BRIDGEV2_GROUNDED_META="${BRIDGEV2_GROUNDED_META:-/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated_bridgev2_scripted_raw_h264_grounded.json}"
export PAIR_OUTPUT_DIR="${PAIR_OUTPUT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/bridgev2/videocof_action_direction_sequence_pairs_10k}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-${PAIR_OUTPUT_DIR}/videocof_metadata.json}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-}"
export OUTPUT_DIR="${OUTPUT_DIR:-output_videocof_cache_bridgev2_action_direction_sequence_pairs_10k}"
export NUM_PAIRS="${NUM_PAIRS:-10000}"
export PAIR_SEED="${PAIR_SEED:-42}"
export NUM_GPUS="${NUM_GPUS:-8}"
export VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
export PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
export PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
export PROMPT_MODE="${PROMPT_MODE:-target}"
export CACHE_MODE="${CACHE_MODE:-all}"
export SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
export REASONING_FRAMES="${REASONING_FRAMES:-25}"
export TARGET_FRAMES="${TARGET_FRAMES:-25}"
export INCLUDE_EMPTY_ACTION_SEQUENCE="${INCLUDE_EMPTY_ACTION_SEQUENCE:-0}"
export INCLUDE_EMPTY_DIRECTION_SEQUENCE="${INCLUDE_EMPTY_DIRECTION_SEQUENCE:-0}"
export ALLOW_MISSING_FILES="${ALLOW_MISSING_FILES:-0}"

BUILD_ARGS=(
  --input-json "${BRIDGEV2_GROUNDED_META}"
  --output-dir "${PAIR_OUTPUT_DIR}"
  --num-pairs "${NUM_PAIRS}"
  --seed "${PAIR_SEED}"
  --group-by action_direction
  --dataset-name BridgeV2ActionDirectionSequencePairs
)

if [[ "${INCLUDE_EMPTY_ACTION_SEQUENCE}" == "1" ]]; then
  BUILD_ARGS+=(--include-empty-action-sequence)
fi

if [[ "${INCLUDE_EMPTY_DIRECTION_SEQUENCE}" == "1" ]]; then
  BUILD_ARGS+=(--include-empty-direction-sequence)
fi

if [[ "${ALLOW_MISSING_FILES}" == "1" ]]; then
  BUILD_ARGS+=(--allow-missing-files)
fi

python scripts/videocof/build_bridgev2_action_sequence_pairs.py "${BUILD_ARGS[@]}"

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
