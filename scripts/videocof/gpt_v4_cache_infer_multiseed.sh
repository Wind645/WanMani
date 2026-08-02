#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,3,5,6}"
NUM_GPUS="${NUM_GPUS:-5}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPU_MEMORY_MODE="${GPU_MEMORY_MODE:-model_full_load}"

MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/robotwin_bridgev2_ssv2_mixed_finetune/}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-latest}"
SEEDS="${SEEDS:-4 5 6 7 8 9}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/cases/robotwin_swapobject}"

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
OVERWRITE_TARGET_FIRST_LATENTS="${OVERWRITE_TARGET_FIRST_LATENTS:-0}"
SHOW_STEP_PROGRESS="${SHOW_STEP_PROGRESS:-0}"
PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

LORA_PATH="${LORA_PATH:-}"
ENABLE_ACCELERATION_LORA="${ENABLE_ACCELERATION_LORA:-0}"
ACCELERATION_LORA_PATH="${ACCELERATION_LORA_PATH:-}"

GPT_V4_INPUT_DIR="${GPT_V4_INPUT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/robot2robot_last25_first_frames}"
TARGET_FIRST_LATENT_DIR="${TARGET_FIRST_LATENT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/robot2robot_last25_first_frames_latent}"
CACHED_DATA_DIR="${CACHED_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_cache_robotwin_rgb_raft_pairs_10k}"
CACHED_DATA_META="${CACHED_DATA_META:-${CACHED_DATA_DIR}/manifest.json}"
OFFSET="${OFFSET:-0}"
LIMIT="${LIMIT:-}"

if [[ ! -d "${MODEL_NAME}" ]]; then
  echo "Model directory not found: ${MODEL_NAME}" >&2
  exit 1
fi
if [[ ! -d "${GPT_V4_INPUT_DIR}" ]]; then
  echo "GPT_V4_INPUT_DIR does not exist: ${GPT_V4_INPUT_DIR}" >&2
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

mkdir -p "${OUTPUT_ROOT}" "${TARGET_FIRST_LATENT_DIR}"
cd "${ROOT_DIR}"

shopt -s nullglob
PNG_PATHS=("${GPT_V4_INPUT_DIR}"/*.png)
shopt -u nullglob
if [[ "${#PNG_PATHS[@]}" -eq 0 ]]; then
  echo "No PNG files found in ${GPT_V4_INPUT_DIR}" >&2
  exit 1
fi

INDICES="$(
  printf '%s\n' "${PNG_PATHS[@]}" \
  | xargs -n 1 basename \
  | sed -E 's/\.png$//' \
  | grep -E '^[0-9]+$' \
  | sort -n \
  | paste -sd,
)"
if [[ -z "${INDICES}" ]]; then
  echo "No numeric PNG stems found in ${GPT_V4_INPUT_DIR}" >&2
  exit 1
fi

ENCODE_ARGS=(
  --config_path "config/wan2.1/wan_civitai.yaml"
  --pretrained_model_name_or_path "${MODEL_NAME}"
  --input_dir "${GPT_V4_INPUT_DIR}"
  --output_dir "${TARGET_FIRST_LATENT_DIR}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --resize_mode pad
)
if [[ "${OVERWRITE_TARGET_FIRST_LATENTS}" == "1" ]]; then
  ENCODE_ARGS+=(--overwrite)
fi

python scripts/videocof/encode_target_first_pngs_to_latents.py "${ENCODE_ARGS[@]}"

read -r -a SEED_LIST <<< "${SEEDS}"
if [[ "${#SEED_LIST[@]}" -eq 0 ]]; then
  echo "No seeds provided in SEEDS" >&2
  exit 1
fi

echo "Mode: gpt_v4 cache inference with overridden target-first latents"
echo "Model: ${MODEL_NAME}"
echo "Checkpoint: ${VIDEOCOF_PATH}"
echo "Output root: ${OUTPUT_ROOT}"
echo "Cache: ${CACHED_DATA_DIR}"
echo "GPT v4 input dir: ${GPT_V4_INPUT_DIR}"
echo "Target-first latent dir: ${TARGET_FIRST_LATENT_DIR}"
echo "Indices: ${INDICES}"
echo "Seeds: ${SEEDS}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES} (nproc=${NUM_GPUS})"
echo "GPU memory mode: ${GPU_MEMORY_MODE}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED

for SEED in "${SEED_LIST[@]}"; do
  OUTPUT_DIR="${OUTPUT_ROOT}/seed_${SEED}"
  mkdir -p "${OUTPUT_DIR}"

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
    --motion_transfer_temporal_index_mode "shared_source_ground"
    --triplet_attention_mode "source_self_only"
    --rope_segment_gap "${ROPE_SEGMENT_GAP}"
    --source_condition_latents "${SOURCE_CONDITION_LATENTS}"
    --cached_data_dir "${CACHED_DATA_DIR}"
    --cached_data_meta "${CACHED_DATA_META}"
    --target_first_latent_dir "${TARGET_FIRST_LATENT_DIR}"
    --indices "${INDICES}"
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
  if [[ "${OFFSET}" != "0" ]]; then
    COMMON_ARGS+=(--offset "${OFFSET}")
  fi
  if [[ -n "${LIMIT}" ]]; then
    COMMON_ARGS+=(--limit "${LIMIT}")
  fi

  echo "========== seed ${SEED} -> ${OUTPUT_DIR}"
  if [[ "${NUM_GPUS}" == "1" ]]; then
    python scripts/videocof/ssv2_cache_infer.py "${COMMON_ARGS[@]}"
  else
    torchrun \
      --nproc_per_node="${NUM_GPUS}" \
      --master_port="${MASTER_PORT}" \
      scripts/videocof/ssv2_cache_infer.py \
      "${COMMON_ARGS[@]}"
  fi
done
