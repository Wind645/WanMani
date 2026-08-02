#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
HYBRID_MANIFEST="${HYBRID_MANIFEST:-${ROOT_DIR}/hybrid_manifests/bridge_browse_cache_zip_gt10000_odd_bidir.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cases/hybrid_browse_cache_zip_gt10000_odd_bidir}"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-latest}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${ROOT_DIR}/bridgev2_plus_ssv2}"
GPU_MEMORY_MODE="${GPU_MEMORY_MODE:-model_cpu_offload}"
MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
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
LORA_PATH="${LORA_PATH:-}"
ENABLE_ACCELERATION_LORA="${ENABLE_ACCELERATION_LORA:-0}"
ACCELERATION_LORA_PATH="${ACCELERATION_LORA_PATH:-}"
INDICES="${INDICES:-}"
OFFSET="${OFFSET:-0}"
LIMIT="${LIMIT:-}"

cd "${ROOT_DIR}"

if [[ ! -f "${HYBRID_MANIFEST}" ]]; then
  python scripts/videocof/build_hybrid_zip_manifest.py --output "${HYBRID_MANIFEST}"
fi

if [[ "${CHECKPOINT_STEP}" == "latest" ]]; then
  CHECKPOINT_DIR="$(find "${TRAIN_OUTPUT_DIR}" -maxdepth 1 -mindepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
else
  CHECKPOINT_DIR="${TRAIN_OUTPUT_DIR}/checkpoint-${CHECKPOINT_STEP}"
fi
VIDEOCOF_PATH="${VIDEOCOF_PATH:-${CHECKPOINT_DIR}/pytorch_lora_weights.safetensors}"

COMMON_ARGS=(
  --mode hybrid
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
  --hybrid_manifest "${HYBRID_MANIFEST}"
  --offset "${OFFSET}"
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
if [[ -n "${INDICES}" ]]; then
  COMMON_ARGS+=(--indices "${INDICES}")
fi
if [[ -n "${LIMIT}" ]]; then
  COMMON_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "${OUTPUT_DIR}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

torchrun \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT}" \
  scripts/videocof/handtrack_infer.py \
  "${COMMON_ARGS[@]}" \
  "$@"
