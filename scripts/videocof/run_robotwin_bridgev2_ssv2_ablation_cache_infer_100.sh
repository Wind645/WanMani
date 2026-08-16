#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NUM_GPUS="${NUM_GPUS:-4}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29600}"
GPU_MEMORY_MODE="${GPU_MEMORY_MODE:-model_full_load}"

MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
CACHED_DATA_DIR="${CACHED_DATA_DIR:-${ROOT_DIR}/output_videocof_cache_robotwin_bridgev2_ssv2_mixed_30k}"
CACHED_DATA_META="${CACHED_DATA_META:-${CACHED_DATA_DIR}/manifest.json}"

SAMPLE_COUNT="${SAMPLE_COUNT:-100}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
SEED="${SEED:-0}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-1500}"

HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-75}"
SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
REASONING_FRAMES="${REASONING_FRAMES:-25}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
SHIFT="${SHIFT:-3}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-5.0}"
SOURCE_CONDITION_LATENTS="${SOURCE_CONDITION_LATENTS:-4}"
USE_MOTION_TRANSFER_TEMPORAL_POSITIONS="${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS:-1}"
INCLUDE_SOURCE_IN_COT_OUTPUT="${INCLUDE_SOURCE_IN_COT_OUTPUT:-1}"
REPEAT_ROPE="${REPEAT_ROPE:-0}"
OVERWRITE="${OVERWRITE:-0}"
SHOW_STEP_PROGRESS="${SHOW_STEP_PROGRESS:-0}"
PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

NROPEINDEX_TRAIN_DIR="${NROPEINDEX_TRAIN_DIR:-${ROOT_DIR}/ablation/noropeindex}"
NOATTN_TRAIN_DIR="${NOATTN_TRAIN_DIR:-${ROOT_DIR}/ablation/noattn}"
NOFLOW_TRAIN_DIR="${NOFLOW_TRAIN_DIR:-${ROOT_DIR}/ablation/noflow}"
NROPEGAP_TRAIN_DIR="${NROPEGAP_TRAIN_DIR:-${ROOT_DIR}/ablation/noropegap}"
ORIGINAL_VIDEOCOF_PATH="${ORIGINAL_VIDEOCOF_PATH:-${ROOT_DIR}/robotwin_bridgev2_ssv2_mixed_finetune/checkpoint-2100/pytorch_lora_weights.safetensors}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/ablation/cache_infer_random100}"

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

INDICES="${INDICES:-}"
if [[ -z "${INDICES}" ]]; then
  INDICES="$(python - "${CACHED_DATA_META}" "${SAMPLE_COUNT}" "${SAMPLE_SEED}" <<'PY'
import json
import random
import sys

manifest_path = sys.argv[1]
sample_count = max(int(sys.argv[2]), 0)
sample_seed = int(sys.argv[3])

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

population = list(range(len(manifest)))
if sample_count >= len(population):
    selected = population
else:
    rng = random.Random(sample_seed)
    selected = sorted(rng.sample(population, sample_count))

print(",".join(str(i) for i in selected))
PY
)"
fi

INDICES_COUNT="$(python -c 'import sys; text=sys.argv[1].strip(); print(0 if not text else len([x for x in text.split(",") if x.strip()]))' "${INDICES}")"

mkdir -p "${OUTPUT_ROOT}"
cd "${ROOT_DIR}"

run_one() {
  local name="$1"
  local train_dir="$2"
  local master_port="$3"
  shift 3

  local checkpoint_dir
  if [[ "${CHECKPOINT_STEP}" == "latest" ]]; then
    checkpoint_dir="$(find "${train_dir}" -maxdepth 1 -mindepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
  else
    checkpoint_dir="${train_dir}/checkpoint-${CHECKPOINT_STEP}"
  fi
  if [[ -z "${checkpoint_dir}" || ! -d "${checkpoint_dir}" ]]; then
    echo "[${name}] checkpoint directory not found under ${train_dir} for step ${CHECKPOINT_STEP}" >&2
    exit 1
  fi

  local videocof_path="${checkpoint_dir}/pytorch_lora_weights.safetensors"
  if [[ ! -f "${videocof_path}" ]]; then
    echo "[${name}] VideoCoF checkpoint not found: ${videocof_path}" >&2
    exit 1
  fi

  local output_dir="${OUTPUT_ROOT}/${name}_step${CHECKPOINT_STEP}_seed${SAMPLE_SEED}_n${SAMPLE_COUNT}"
  mkdir -p "${output_dir}"

  local -a common_args=(
    --model_name "${MODEL_NAME}"
    --videocof_path "${videocof_path}"
    --gpu_memory_mode "${GPU_MEMORY_MODE}"
    --output_dir "${output_dir}"
    --seed "${SEED}"
    --height "${HEIGHT}"
    --width "${WIDTH}"
    --num_frames "${NUM_FRAMES}"
    --source_frames "${SOURCE_FRAMES}"
    --reasoning_frames "${REASONING_FRAMES}"
    --num_inference_steps "${NUM_INFERENCE_STEPS}"
    --shift "${SHIFT}"
    --guidance_scale "${GUIDANCE_SCALE}"
    --source_condition_latents "${SOURCE_CONDITION_LATENTS}"
    --cached_data_dir "${CACHED_DATA_DIR}"
    --cached_data_meta "${CACHED_DATA_META}"
    --indices "${INDICES}"
  )

  if [[ "${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS}" == "1" ]]; then
    common_args+=(--use_motion_transfer_temporal_positions)
  fi
  if [[ "${INCLUDE_SOURCE_IN_COT_OUTPUT}" == "1" ]]; then
    common_args+=(--include_source_in_cot_output)
  fi
  if [[ "${REPEAT_ROPE}" == "1" ]]; then
    common_args+=(--repeat_rope)
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    common_args+=(--overwrite)
  fi
  if [[ "${SHOW_STEP_PROGRESS}" == "1" ]]; then
    common_args+=(--show_step_progress)
  fi

  echo "[${name}] train_dir=${train_dir}"
  echo "[${name}] checkpoint=${videocof_path}"
  echo "[${name}] output_dir=${output_dir}"
  echo "[${name}] indices_count=${INDICES_COUNT}"
  echo "[${name}] master_port=${master_port}"

  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${master_port}" \
    scripts/videocof/ssv2_cache_infer.py \
    "${common_args[@]}" \
    "$@"
}

run_one_lora_path() {
  local name="$1"
  local videocof_path="$2"
  local master_port="$3"
  shift 3

  if [[ ! -f "${videocof_path}" ]]; then
    echo "[${name}] VideoCoF checkpoint not found: ${videocof_path}" >&2
    exit 1
  fi

  local output_dir="${OUTPUT_ROOT}/${name}_seed${SAMPLE_SEED}_n${SAMPLE_COUNT}"
  mkdir -p "${output_dir}"

  local -a common_args=(
    --model_name "${MODEL_NAME}"
    --videocof_path "${videocof_path}"
    --gpu_memory_mode "${GPU_MEMORY_MODE}"
    --output_dir "${output_dir}"
    --seed "${SEED}"
    --height "${HEIGHT}"
    --width "${WIDTH}"
    --num_frames "${NUM_FRAMES}"
    --source_frames "${SOURCE_FRAMES}"
    --reasoning_frames "${REASONING_FRAMES}"
    --num_inference_steps "${NUM_INFERENCE_STEPS}"
    --shift "${SHIFT}"
    --guidance_scale "${GUIDANCE_SCALE}"
    --source_condition_latents "${SOURCE_CONDITION_LATENTS}"
    --cached_data_dir "${CACHED_DATA_DIR}"
    --cached_data_meta "${CACHED_DATA_META}"
    --indices "${INDICES}"
  )

  if [[ "${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS}" == "1" ]]; then
    common_args+=(--use_motion_transfer_temporal_positions)
  fi
  if [[ "${INCLUDE_SOURCE_IN_COT_OUTPUT}" == "1" ]]; then
    common_args+=(--include_source_in_cot_output)
  fi
  if [[ "${REPEAT_ROPE}" == "1" ]]; then
    common_args+=(--repeat_rope)
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    common_args+=(--overwrite)
  fi
  if [[ "${SHOW_STEP_PROGRESS}" == "1" ]]; then
    common_args+=(--show_step_progress)
  fi

  echo "[${name}] checkpoint=${videocof_path}"
  echo "[${name}] output_dir=${output_dir}"
  echo "[${name}] indices_count=${INDICES_COUNT}"
  echo "[${name}] master_port=${master_port}"

  torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${master_port}" \
    scripts/videocof/ssv2_cache_infer.py \
    "${common_args[@]}" \
    "$@"
}

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED

# Important: do not pass --lora_path and do not enable acceleration LoRA here.
# That keeps inference on a single LoRA source: --videocof_path from the selected checkpoint.

run_one_lora_path \
  "original" \
  "${ORIGINAL_VIDEOCOF_PATH}" \
  "$((MASTER_PORT_BASE + 0))" \
  --rope_segment_gap 5 \
  --motion_transfer_temporal_index_mode shared_source_ground \
  --triplet_attention_mode source_self_only

run_one \
  "noropeindex" \
  "${NROPEINDEX_TRAIN_DIR}" \
  "$((MASTER_PORT_BASE + 1))" \
  --rope_segment_gap 5 \
  --motion_transfer_temporal_index_mode decoupled_monotonic \
  --triplet_attention_mode source_self_only

run_one \
  "noattn" \
  "${NOATTN_TRAIN_DIR}" \
  "$((MASTER_PORT_BASE + 2))" \
  --rope_segment_gap 5 \
  --motion_transfer_temporal_index_mode shared_source_ground \
  --triplet_attention_mode full_self_attention

# Old noflow (keeps 3-segment, fills flow with noise):
# run_one \
#   "noflow" \
#   "${NOFLOW_TRAIN_DIR}" \
#   "$((MASTER_PORT_BASE + 3))" \
#   --rope_segment_gap 5 \
#   --motion_transfer_temporal_index_mode shared_source_ground \
#   --triplet_attention_mode source_self_only \
#   --no_flow_reasoning

# New noflow (removes flow segment entirely, 2-segment source+target):
NOFLOW_NOSEG_TRAIN_DIR="${NOFLOW_NOSEG_TRAIN_DIR:-${ROOT_DIR}/ablation/noflow_nosegment}"
run_one \
  "noflow_nosegment" \
  "${NOFLOW_NOSEG_TRAIN_DIR}" \
  "$((MASTER_PORT_BASE + 3))" \
  --num_frames 50 \
  --reasoning_frames 0 \
  --rope_segment_gap 5 \
  --motion_transfer_temporal_index_mode shared_source_ground \
  --triplet_attention_mode source_self_only

run_one \
  "noropegap" \
  "${NROPEGAP_TRAIN_DIR}" \
  "$((MASTER_PORT_BASE + 4))" \
  --rope_segment_gap 1 \
  --motion_transfer_temporal_index_mode shared_source_ground \
  --triplet_attention_mode source_self_only
