#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
PAIR_ROOT="${PAIR_ROOT:-${ROOT_DIR}/dataset7_human_robot_pairs_mix_i3h2r_i1epic_25f_10k/hf_pair_export}"
TRAIN_DATA_META="${TRAIN_DATA_META:-${PAIR_ROOT}/manifest.json}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/output_videocof_cache_dataset7_human_robot_pairs_mix_i3h2r_i1epic_25f_10k}"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29610}"
VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
PROMPT_MODE="${PROMPT_MODE:-default}"
CACHE_MODE="${CACHE_MODE:-all}"
SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
REASONING_FRAMES="${REASONING_FRAMES:-25}"
TARGET_FRAMES="${TARGET_FRAMES:-25}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

if [[ ! -f "${TRAIN_DATA_META}" ]]; then
  echo "TRAIN_DATA_META does not exist: ${TRAIN_DATA_META}" >&2
  exit 1
fi

cd "${ROOT_DIR}"

PREPROCESS_ARGS=(
  --config_path="config/wan2.1/wan_civitai.yaml"
  --pretrained_model_name_or_path="${MODEL_NAME}"
  --train_data_dir="${TRAIN_DATA_DIR}"
  --train_data_meta="${TRAIN_DATA_META}"
  --output_dir="${OUTPUT_DIR}"
  --video_sample_size="${VIDEO_SAMPLE_SIZE}"
  --video_sample_stride=1
  --preprocess_batch_size="${PREPROCESS_BATCH_SIZE}"
  --dataloader_num_workers="${PREPROCESS_WORKERS}"
  --source_frames="${SOURCE_FRAMES}"
  --reasoning_frames="${REASONING_FRAMES}"
  --target_frames="${TARGET_FRAMES}"
  --tokenizer_max_length=512
  --vae_mini_batch=1
  --dtype=bf16
  --vae_encode_mode=mode
  --prompt_mode="${PROMPT_MODE}"
  --cache_mode="${CACHE_MODE}"
)

if [[ -n "${MAX_SAMPLES}" ]]; then
  PREPROCESS_ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

echo "Preprocessing cached dataset7 human/robot mixed pairs"
echo "Manifest: ${TRAIN_DATA_META}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS}"
echo "Prompt mode: ${PROMPT_MODE}"
echo "Cache mode: ${CACHE_MODE}"

if [[ "${NUM_GPUS}" == "1" ]]; then
  python scripts/videocof/preprocess_cached_training_data.py "${PREPROCESS_ARGS[@]}"
else
  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    scripts/videocof/preprocess_cached_training_data.py \
    "${PREPROCESS_ARGS[@]}"
fi
