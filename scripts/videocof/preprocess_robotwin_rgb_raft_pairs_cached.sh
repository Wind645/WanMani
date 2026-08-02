#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-/mnt/dataset/yumi/wzk/robot_MT/robotwin_data/rgb_raft_dataset_copy}"
PAIR_OUTPUT_DIR="${PAIR_OUTPUT_DIR:-${ROOT_DIR}/run_manifests/robotwin_rgb_raft_pairs_10k}"
TRAIN_DATA_META="${TRAIN_DATA_META:-${PAIR_OUTPUT_DIR}/videocof_metadata.json}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/output_videocof_cache_robotwin_rgb_raft_pairs_10k}"
NUM_PAIRS="${NUM_PAIRS:-10000}"
PAIR_SEED="${PAIR_SEED:-42}"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
PROMPT_MODE="${PROMPT_MODE:-target}"
CACHE_MODE="${CACHE_MODE:-all}"
SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
REASONING_FRAMES="${REASONING_FRAMES:-25}"
TARGET_FRAMES="${TARGET_FRAMES:-25}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

if [[ ! -d "${ROBOTWIN_ROOT}" ]]; then
  echo "ROBOTWIN_ROOT does not exist: ${ROBOTWIN_ROOT}" >&2
  exit 1
fi

BUILD_ARGS=(
  --input-root "${ROBOTWIN_ROOT}"
  --output-dir "${PAIR_OUTPUT_DIR}"
  --num-pairs "${NUM_PAIRS}"
  --seed "${PAIR_SEED}"
  --dataset-name RobotWinRGBRaftPairs
)

python scripts/videocof/build_robotwin_rgb_raft_pairs.py "${BUILD_ARGS[@]}"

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

if [[ "${NUM_GPUS}" == "1" ]]; then
  python scripts/videocof/preprocess_cached_training_data.py "${PREPROCESS_ARGS[@]}"
else
  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    scripts/videocof/preprocess_cached_training_data.py \
    "${PREPROCESS_ARGS[@]}"
fi
