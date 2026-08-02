#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"
GPU_MEMORY_MODE="${GPU_MEMORY_MODE:-model_full_load}"

MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${ROOT_DIR}/bridgev2_plus_ssv2_newattnrope}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-latest}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/cases/newattn_newrope}"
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

LORA_PATH="${LORA_PATH:-}"
ENABLE_ACCELERATION_LORA="${ENABLE_ACCELERATION_LORA:-0}"
ACCELERATION_LORA_PATH="${ACCELERATION_LORA_PATH:-}"

CACHED_DATA_DIR="${CACHED_DATA_DIR:-${ROOT_DIR}/output_videocof_cache_ssv2_bridgev2_action_direction_mixed_20k}"
CACHED_DATA_META="${CACHED_DATA_META:-${CACHED_DATA_DIR}/manifest.json}"
RUN_FIRST_N="${RUN_FIRST_N:-2000}"
SELECTION_MODE="${SELECTION_MODE:-balanced_uniform}"
INDICES="${INDICES:-}"
OFFSET="${OFFSET:-0}"
LIMIT="${LIMIT:-}"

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

if [[ -z "${INDICES}" && -n "${RUN_FIRST_N}" && "${RUN_FIRST_N}" != "0" ]]; then
  INDICES="$(python - "${CACHED_DATA_META}" "${RUN_FIRST_N}" "${SELECTION_MODE}" <<'PY'
import json
import sys
from collections import defaultdict

manifest_path = sys.argv[1]
run_first_n = max(int(sys.argv[2]), 0)
selection_mode = sys.argv[3]
with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

def evenly_spaced_positions(length, count):
    if count <= 0 or length <= 0:
        return []
    if count >= length:
        return list(range(length))
    if count == 1:
        return [0]
    positions = []
    for i in range(count):
        pos = round(i * (length - 1) / (count - 1))
        positions.append(pos)
    deduped = []
    last = None
    for pos in positions:
        if pos != last:
            deduped.append(pos)
            last = pos
    if len(deduped) < count:
        used = set(deduped)
        for pos in range(length):
            if pos not in used:
                deduped.append(pos)
                used.add(pos)
            if len(deduped) == count:
                break
    return sorted(deduped[:count])

if selection_mode == "first_n":
    count = min(run_first_n, len(manifest))
    selected = list(range(count))
elif selection_mode == "balanced_uniform":
    groups = defaultdict(list)
    group_order = []
    for manifest_index, entry in enumerate(manifest):
        group_name = entry.get("source_dataset", "default")
        if group_name not in groups:
            group_order.append(group_name)
        groups[group_name].append(manifest_index)
    n_groups = len(group_order)
    if n_groups == 0:
        selected = []
    else:
        base = run_first_n // n_groups
        remainder = run_first_n % n_groups
        selected = []
        for group_idx, group_name in enumerate(group_order):
            manifest_indices = groups[group_name]
            target = base + (1 if group_idx < remainder else 0)
            target = min(target, len(manifest_indices))
            local_positions = evenly_spaced_positions(len(manifest_indices), target)
            selected.extend(manifest_indices[pos] for pos in local_positions)
        selected = sorted(selected)
else:
    raise ValueError(f"Unknown SELECTION_MODE: {selection_mode}")

print(",".join(str(i) for i in selected))
PY
)"
fi

mkdir -p "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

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

echo "Mode: bridgev2+ssv2 mixed cache inference"
echo "Model: ${MODEL_NAME}"
echo "Checkpoint: ${VIDEOCOF_PATH}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Cache: ${CACHED_DATA_DIR}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES} (nproc=${NUM_GPUS})"
echo "GPU memory mode: ${GPU_MEMORY_MODE}"
if [[ -n "${INDICES}" ]]; then
  echo "Selection: explicit INDICES set (default generated by SELECTION_MODE=${SELECTION_MODE}, RUN_FIRST_N=${RUN_FIRST_N})"
else
  echo "Selection: python-side default rule"
fi

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED

if [[ "${NUM_GPUS}" == "1" ]]; then
  python scripts/videocof/ssv2_cache_infer.py "${COMMON_ARGS[@]}"
else
  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    scripts/videocof/ssv2_cache_infer.py \
    "${COMMON_ARGS[@]}"
fi
