#!/usr/bin/env bash

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

SUITE="${SUITE:-all}"
SUITES="${SUITES:-${SUITE}}"
if [[ "${SUITES}" == "all" ]]; then
  SUITES="libero_10,libero_90,libero_goal,libero_object,libero_spatial"
fi
NUM_DEMOS="${NUM_DEMOS:-10}"
DATA_ROOT="${DATA_ROOT:-data/atm_libero}"
CONFIG_NAME="${CONFIG_NAME:-libero_vilt_dino_siglip_wm}"
EXPERIMENT_SUITE_TAG="${SUITES//,/+}"
EXPERIMENT_SUITE_TAG="${EXPERIMENT_SUITE_TAG// /+}"
EXPERIMENT="${EXPERIMENT:-${EXPERIMENT_SUITE_TAG}_demo${NUM_DEMOS}_videocof_policy}"
WANDB_PROJECT="${WANDB_PROJECT:-DiffusionPolicy}"
WANDB_ENTITY="${WANDB_ENTITY:-wind645-southern-university-of-science-and-technology}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-}"
WANDB_GROUP="${WANDB_GROUP:-${EXPERIMENT}}"
WANDB_DIR="${WANDB_DIR:-}"
WANDB_RESUME="${WANDB_RESUME:-}"
WANDB_ID="${WANDB_ID:-}"

TRAIN_GPUS="${TRAIN_GPUS:-[0,1,2,3,4,5,6,7]}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
MIX_PRECISION="${MIX_PRECISION:-true}"
EPOCHS="${EPOCHS:-51}"
VAL_FREQ="${VAL_FREQ:-0}"
SAVE_FREQ="${SAVE_FREQ:-1}"
LOG_INTERVAL="${LOG_INTERVAL:-1}"
DRY="${DRY:-false}"
POLICY_LOAD_PATH="${POLICY_LOAD_PATH:-}"
RESUME_CKPT="${RESUME_CKPT:-}"
RESUME_STRICT="${RESUME_STRICT:-true}"
SAVE_TRAINING_STATE="${SAVE_TRAINING_STATE:-true}"
TRAINING_STATE_FREQ="${TRAINING_STATE_FREQ:-1}"

WM_MODE="${WM_MODE:-online}"
VIDEOCOF_CACHE_DIR="${VIDEOCOF_CACHE_DIR:-}"
VIDEOCOF_CACHE_MANIFEST="${VIDEOCOF_CACHE_MANIFEST:-}"
VIDEOCOF_CACHE_SHARDS="${VIDEOCOF_CACHE_SHARDS:-2}"
WAN_MODEL_PATH="${WAN_MODEL_PATH:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
VIDEOCOF_LORA_PATH="${VIDEOCOF_LORA_PATH:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_train_libero_image_only_gemini_target_only_source_as_target/checkpoint-540/pytorch_lora_weights.safetensors}"
VIDEOCOF_DEVICE="${VIDEOCOF_DEVICE:-cuda}"
VIDEOCOF_DTYPE="${VIDEOCOF_DTYPE:-bfloat16}"
VIDEOCOF_STEPS="${VIDEOCOF_STEPS:-1}"
VIDEOCOF_SOURCE_FRAMES="${VIDEOCOF_SOURCE_FRAMES:-13}"
VIDEOCOF_FUTURE_FRAMES="${VIDEOCOF_FUTURE_FRAMES:-12}"
VIDEOCOF_HEIGHT="${VIDEOCOF_HEIGHT:-480}"
VIDEOCOF_WIDTH="${VIDEOCOF_WIDTH:-832}"
VIDEOCOF_SOURCE_VIEW="${VIDEOCOF_SOURCE_VIEW:-agentview}"
VIDEOCOF_SOURCE_VIEW_INDEX="${VIDEOCOF_SOURCE_VIEW_INDEX:-0}"
VIDEOCOF_SOURCE_CONDITION_LATENTS="${VIDEOCOF_SOURCE_CONDITION_LATENTS:-4}"
VIDEOCOF_SAMPLER="${VIDEOCOF_SAMPLER:-Flow_Unipc}"
VIDEOCOF_SHIFT="${VIDEOCOF_SHIFT:-3}"
VIDEOCOF_GUIDANCE_SCALE="${VIDEOCOF_GUIDANCE_SCALE:-5.0}"
VIDEOCOF_ROPE_SEGMENT_GAP="${VIDEOCOF_ROPE_SEGMENT_GAP:-3}"
VIDEOCOF_REPEAT_ROPE="${VIDEOCOF_REPEAT_ROPE:-true}"
VIDEOCOF_CALL_FREQ="${VIDEOCOF_CALL_FREQ:-1}"

if [[ "${WM_MODE}" != "online" && "${WM_MODE}" != "offline" ]]; then
  echo "WM_MODE must be online or offline, got: ${WM_MODE}" >&2
  exit 1
fi

if [[ "${WM_MODE}" == "online" ]]; then
  if [[ ! -d "${WAN_MODEL_PATH}" ]]; then
    echo "Missing Wan model directory: ${WAN_MODEL_PATH}" >&2
    exit 1
  fi

  if [[ ! -f "${VIDEOCOF_LORA_PATH}" ]]; then
    echo "Missing VideoCoF LoRA checkpoint: ${VIDEOCOF_LORA_PATH}" >&2
    exit 1
  fi
else
  if [[ -z "${VIDEOCOF_CACHE_DIR}" ]]; then
    echo "WM_MODE=offline requires VIDEOCOF_CACHE_DIR" >&2
    exit 1
  fi
  if [[ ! -d "${VIDEOCOF_CACHE_DIR}" ]]; then
    echo "Missing VideoCoF cache directory: ${VIDEOCOF_CACHE_DIR}" >&2
    exit 1
  fi
fi

TRAIN_DATASET="$(DATA_ROOT="${DATA_ROOT}" SUITES="${SUITES}" NUM_DEMOS="${NUM_DEMOS}" python - <<'PY'
import os

def parse_suites(value):
    return [item for item in value.replace(",", " ").split() if item]

data_root = os.environ["DATA_ROOT"]
suites = parse_suites(os.environ["SUITES"])
num_demos = os.environ["NUM_DEMOS"]
paths = []
for suite in suites:
    root = os.path.join(data_root, suite)
    if not os.path.isdir(root):
        raise SystemExit(f"missing suite directory: {root}")
    paths.extend(
        os.path.join(root, task_dir, f"bc_train_{num_demos}")
        for task_dir in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, task_dir, f"bc_train_{num_demos}"))
    )
if not paths:
    raise SystemExit(f"no bc_train_{num_demos} folders found under {data_root} for suites {suites}")
print(paths)
PY
)"

VAL_DATASET="$(DATA_ROOT="${DATA_ROOT}" SUITES="${SUITES}" python - <<'PY'
import os

def parse_suites(value):
    return [item for item in value.replace(",", " ").split() if item]

data_root = os.environ["DATA_ROOT"]
suites = parse_suites(os.environ["SUITES"])
paths = []
for suite in suites:
    root = os.path.join(data_root, suite)
    if not os.path.isdir(root):
        raise SystemExit(f"missing suite directory: {root}")
    paths.extend(
        os.path.join(root, task_dir, "val")
        for task_dir in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, task_dir, "val"))
    )
if not paths:
    raise SystemExit(f"no val folders found under {data_root} for suites {suites}")
print(paths)
PY
)"

echo "Launching DP VideoCoF policy training"
echo "  suites: ${SUITES}"
echo "  train demos: bc_train_${NUM_DEMOS}"
echo "  train folders: $(python - <<PY
paths = ${TRAIN_DATASET}
print(len(paths))
PY
)"
echo "  val folders: $(python - <<PY
paths = ${VAL_DATASET}
print(len(paths))
PY
)"
echo "  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "  train_gpus: ${TRAIN_GPUS}"
echo "  wm_mode: ${WM_MODE}"
if [[ "${WM_MODE}" == "online" ]]; then
  echo "  Wan model: ${WAN_MODEL_PATH}"
  echo "  VideoCoF LoRA: ${VIDEOCOF_LORA_PATH}"
  echo "  VideoCoF call freq: every ${VIDEOCOF_CALL_FREQ} policy step(s)"
else
  echo "  VideoCoF cache: ${VIDEOCOF_CACHE_DIR}"
fi
echo "  wandb: ${WANDB_ENTITY}/${WANDB_PROJECT} (${WANDB_MODE})"
echo "  wandb log interval: ${LOG_INTERVAL}"
if [[ -n "${POLICY_LOAD_PATH}" ]]; then
  echo "  policy init ckpt: ${POLICY_LOAD_PATH}"
fi
if [[ -n "${RESUME_CKPT}" ]]; then
  echo "  resume ckpt: ${RESUME_CKPT}"
fi

hydra_args=(
  --config-name="${CONFIG_NAME}"
  train_gpus="${TRAIN_GPUS}"
  experiment="${EXPERIMENT}"
  train_dataset="${TRAIN_DATASET}"
  val_dataset="${VAL_DATASET}"
  batch_size="${BATCH_SIZE}"
  num_workers="${NUM_WORKERS}"
  mix_precision="${MIX_PRECISION}"
  epochs="${EPOCHS}"
  val_freq="${VAL_FREQ}"
  save_freq="${SAVE_FREQ}"
  log_interval="${LOG_INTERVAL}"
  dry="${DRY}"
  resume_strict="${RESUME_STRICT}"
  save_training_state="${SAVE_TRAINING_STATE}"
  training_state_freq="${TRAINING_STATE_FREQ}"
  wandb.project="${WANDB_PROJECT}"
  wandb.entity="${WANDB_ENTITY}"
  wandb.mode="${WANDB_MODE}"
  wandb.group="${WANDB_GROUP}"
  ++model_cfg.track_cfg.type=videocof
  model_cfg.track_cfg.track_fn=null
  ++model_cfg.track_cfg.wm_mode="${WM_MODE}"
  ++model_cfg.track_cfg.wan_model_path="${WAN_MODEL_PATH}"
  ++model_cfg.track_cfg.videocof_lora_path="${VIDEOCOF_LORA_PATH}"
  ++model_cfg.track_cfg.source_frames="${VIDEOCOF_SOURCE_FRAMES}"
  ++model_cfg.track_cfg.future_frames="${VIDEOCOF_FUTURE_FRAMES}"
  ++model_cfg.track_cfg.num_inference_steps="${VIDEOCOF_STEPS}"
  ++model_cfg.track_cfg.device="${VIDEOCOF_DEVICE}"
  ++model_cfg.track_cfg.weight_dtype="${VIDEOCOF_DTYPE}"
  ++model_cfg.track_cfg.inference_height="${VIDEOCOF_HEIGHT}"
  ++model_cfg.track_cfg.inference_width="${VIDEOCOF_WIDTH}"
  ++model_cfg.track_cfg.source_view_name="${VIDEOCOF_SOURCE_VIEW}"
  ++model_cfg.track_cfg.source_view_index="${VIDEOCOF_SOURCE_VIEW_INDEX}"
  ++model_cfg.track_cfg.source_condition_latents="${VIDEOCOF_SOURCE_CONDITION_LATENTS}"
  ++model_cfg.track_cfg.sampler_name="${VIDEOCOF_SAMPLER}"
  ++model_cfg.track_cfg.shift="${VIDEOCOF_SHIFT}"
  ++model_cfg.track_cfg.guidance_scale="${VIDEOCOF_GUIDANCE_SCALE}"
  ++model_cfg.track_cfg.rope_segment_gap="${VIDEOCOF_ROPE_SEGMENT_GAP}"
  ++model_cfg.track_cfg.repeat_rope="${VIDEOCOF_REPEAT_ROPE}"
  ++model_cfg.track_cfg.policy_context_refresh_interval="${VIDEOCOF_CALL_FREQ}"
  ++dataset_cfg.wm_policy_context_cache_shards="${VIDEOCOF_CACHE_SHARDS}"
)

if [[ -n "${WANDB_RUN_NAME}" ]]; then
  hydra_args+=(wandb.name="${WANDB_RUN_NAME}")
fi
if [[ -n "${WANDB_DIR}" ]]; then
  hydra_args+=(wandb.dir="${WANDB_DIR}")
fi
if [[ -n "${WANDB_RESUME}" ]]; then
  hydra_args+=(wandb.resume="${WANDB_RESUME}")
fi
if [[ -n "${WANDB_ID}" ]]; then
  hydra_args+=(wandb.id="${WANDB_ID}")
fi
if [[ -n "${RESUME_CKPT}" ]]; then
  hydra_args+=(resume_ckpt="${RESUME_CKPT}")
fi
if [[ -n "${POLICY_LOAD_PATH}" ]]; then
  hydra_args+=(model_cfg.load_path="${POLICY_LOAD_PATH}")
fi
if [[ "${WM_MODE}" == "offline" ]]; then
  hydra_args+=(++dataset_cfg.wm_policy_context_cache_dir="${VIDEOCOF_CACHE_DIR}")
  if [[ -n "${VIDEOCOF_CACHE_MANIFEST}" ]]; then
    hydra_args+=(++dataset_cfg.wm_policy_context_manifest="${VIDEOCOF_CACHE_MANIFEST}")
  fi
fi
hydra_args+=("$@")

python -m dp_training.engine.train_bc_diff_action "${hydra_args[@]}"
