#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${ROOT_DIR}/bridgev2_plus_ssv2}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-latest}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cases/hybrid_paired_cache_infer_v2}"
CACHED_DATA_DIR="${CACHED_DATA_DIR:-${ROOT_DIR}/output_videocof_cache_hybrid_browse_cache_zip_gt10000_odd_bidir}"
CACHED_DATA_META="${CACHED_DATA_META:-${CACHED_DATA_DIR}/manifest.json}"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPU_MEMORY_MODE="${GPU_MEMORY_MODE:-model_cpu_offload}"
SEED="${SEED:-0}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-75}"
SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
REASONING_FRAMES="${REASONING_FRAMES:-25}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
SHIFT="${SHIFT:-3}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-5.0}"
ROPE_SEGMENT_GAP="${ROPE_SEGMENT_GAP:-5}"
SOURCE_CONDITION_LATENTS="${SOURCE_CONDITION_LATENTS:-4}"
FUTURE_PREDICTION_MODE="${FUTURE_PREDICTION_MODE:-0}"
USE_MOTION_TRANSFER_TEMPORAL_POSITIONS="${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS:-1}"
INCLUDE_SOURCE_IN_COT_OUTPUT="${INCLUDE_SOURCE_IN_COT_OUTPUT:-1}"
REPEAT_ROPE="${REPEAT_ROPE:-0}"
OVERWRITE="${OVERWRITE:-0}"
SHOW_STEP_PROGRESS="${SHOW_STEP_PROGRESS:-0}"
PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
INDICES="${INDICES:-}"
OFFSET="${OFFSET:-0}"
LIMIT="${LIMIT:-}"
LORA_PATH="${LORA_PATH:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/bridgev2_plus_ssv2_newattnrope/checkpoint-3300/pytorch_lora_weights.safetensors}"
ENABLE_ACCELERATION_LORA="${ENABLE_ACCELERATION_LORA:-0}"
ACCELERATION_LORA_PATH="${ACCELERATION_LORA_PATH:-}"

cd "${ROOT_DIR}"

if [[ ! -d "${MODEL_NAME}" ]]; then
  echo "Model directory not found: ${MODEL_NAME}" >&2
  exit 1
fi
if [[ ! -d "${CACHED_DATA_DIR}" ]]; then
  echo "CACHED_DATA_DIR does not exist: ${CACHED_DATA_DIR}" >&2
  exit 1
fi
if [[ ! -f "${CACHED_DATA_META}" ]]; then
  echo "CACHED_DATA_META does not exist: ${CACHED_DATA_META}" >&2
  exit 1
fi

if [[ "${CHECKPOINT_STEP}" == "latest" ]]; then
  CHECKPOINT_DIR="$(find "${TRAIN_OUTPUT_DIR}" -maxdepth 1 -mindepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
else
  CHECKPOINT_DIR="${TRAIN_OUTPUT_DIR}/checkpoint-${CHECKPOINT_STEP}"
fi
if [[ -z "${CHECKPOINT_DIR}" || ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Checkpoint directory not found under ${TRAIN_OUTPUT_DIR} for step ${CHECKPOINT_STEP}" >&2
  exit 1
fi
VIDEOCOF_PATH="${VIDEOCOF_PATH:-${CHECKPOINT_DIR}/pytorch_lora_weights.safetensors}"
if [[ ! -f "${VIDEOCOF_PATH}" ]]; then
  echo "VideoCoF checkpoint not found: ${VIDEOCOF_PATH}" >&2
  exit 1
fi
if [[ -n "${LORA_PATH}" && ! -f "${LORA_PATH}" ]]; then
  echo "LORA_PATH does not exist: ${LORA_PATH}" >&2
  exit 1
fi
if [[ -n "${ACCELERATION_LORA_PATH}" && ! -f "${ACCELERATION_LORA_PATH}" ]]; then
  echo "ACCELERATION_LORA_PATH does not exist: ${ACCELERATION_LORA_PATH}" >&2
  exit 1
fi

COMMON_ARGS=(
  --model_name "${MODEL_NAME}"
  --videocof_path "${VIDEOCOF_PATH}"
  --gpu_memory_mode "${GPU_MEMORY_MODE}"
  --output_dir "${OUTPUT_DIR}"
  --seed "${SEED}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --num_frames "${NUM_FRAMES}"
  --source_frames "${SOURCE_FRAMES}"
  --reasoning_frames "${REASONING_FRAMES}"
  --num_inference_steps "${NUM_INFERENCE_STEPS}"
  --shift "${SHIFT}"
  --guidance_scale "${GUIDANCE_SCALE}"
  --rope_segment_gap "${ROPE_SEGMENT_GAP}"
  --source_condition_latents "${SOURCE_CONDITION_LATENTS}"
  --cached_data_dir "${CACHED_DATA_DIR}"
  --cached_data_meta "${CACHED_DATA_META}"
)

if [[ -n "${LORA_PATH}" ]]; then
  COMMON_ARGS+=(--lora_path "${LORA_PATH}")
fi
if [[ "${ENABLE_ACCELERATION_LORA}" == "1" ]]; then
  COMMON_ARGS+=(--enable_acceleration_lora)
fi
if [[ -n "${ACCELERATION_LORA_PATH}" ]]; then
  COMMON_ARGS+=(--acceleration_lora_path "${ACCELERATION_LORA_PATH}")
fi
if [[ "${FUTURE_PREDICTION_MODE}" == "1" ]]; then
  COMMON_ARGS+=(--future_prediction_mode)
fi
if [[ "${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS}" == "1" ]]; then
  COMMON_ARGS+=(--use_motion_transfer_temporal_positions)
fi
if [[ "${INCLUDE_SOURCE_IN_COT_OUTPUT}" == "1" ]]; then
  COMMON_ARGS+=(--include_source_in_cot_output)
fi
if [[ "${REPEAT_ROPE}" == "1" ]]; then
  COMMON_ARGS+=(--repeat_rope)
fi
if [[ "${OVERWRITE}" == "1" ]]; then
  COMMON_ARGS+=(--overwrite)
fi
if [[ "${SHOW_STEP_PROGRESS}" == "1" ]]; then
  COMMON_ARGS+=(--show_step_progress)
fi
if [[ -n "${INDICES}" ]]; then
  COMMON_ARGS+=(--indices "${INDICES}")
fi
if [[ "${OFFSET}" != "0" ]]; then
  COMMON_ARGS+=(--offset "${OFFSET}")
fi
if [[ -n "${LIMIT}" ]]; then
  COMMON_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "${OUTPUT_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Mode: hybrid paired cache inference via standard cache path"
echo "Model: ${MODEL_NAME}"
echo "Checkpoint: ${VIDEOCOF_PATH}"
if [[ -n "${LORA_PATH}" ]]; then
  echo "LoRA override: ${LORA_PATH}"
fi
echo "Output dir: ${OUTPUT_DIR}"
echo "Cache: ${CACHED_DATA_DIR}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES} (nproc=${NUM_GPUS})"
echo "GPU memory mode: ${GPU_MEMORY_MODE}"
if [[ -n "${INDICES}" ]]; then
  echo "Selection: explicit INDICES=${INDICES}"
elif [[ -n "${LIMIT}" ]]; then
  echo "Selection: full manifest with OFFSET=${OFFSET}, LIMIT=${LIMIT}"
elif [[ "${OFFSET}" != "0" ]]; then
  echo "Selection: full manifest with OFFSET=${OFFSET}"
else
  echo "Selection: full manifest"
fi

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED

if [[ "${NUM_GPUS}" == "1" ]]; then
  python scripts/videocof/ssv2_cache_infer.py "${COMMON_ARGS[@]}" "$@"
else
  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    scripts/videocof/ssv2_cache_infer.py \
    "${COMMON_ARGS[@]}" \
    "$@"
fi
