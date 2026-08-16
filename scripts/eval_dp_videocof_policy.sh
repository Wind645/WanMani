#!/usr/bin/env bash

set -euo pipefail

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/numba_cache}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/tmp/libero_config}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EXP_DIR="${EXP_DIR:-}"
CHECKPOINT="${CHECKPOINT:-}"
SUITE="${SUITE:-libero_10}"
DATA_ROOT="${DATA_ROOT:-data/atm_libero}"
TRAIN_GPUS="${TRAIN_GPUS:-0}"
ENV_GPUS="${ENV_GPUS:-0}"
VEC_ENV_NUM="${VEC_ENV_NUM:-1}"
NUM_ENV_ROLLOUTS="${NUM_ENV_ROLLOUTS:-20}"
RESULT_SUFFIX="${RESULT_SUFFIX:-}"
RENDER_IMAGE_SIZE="${RENDER_IMAGE_SIZE:-}"
TASK_NAME="${TASK_NAME:-}"
TASK_NAMES="${TASK_NAMES:-${TASK_NAME}}"
TASK_LIMIT="${TASK_LIMIT:-}"
HORIZON="${HORIZON:-}"
VIDEO_SPEEDUP="${VIDEO_SPEEDUP:-1}"
LOOP_TIMES="${LOOP_TIMES:-0}"
SAVE_FIRST_VIDEO_ONLY="${SAVE_FIRST_VIDEO_ONLY:-false}"
DRY_RUN="${DRY_RUN:-false}"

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
VIDEOCOF_CALL_FREQ="${VIDEOCOF_CALL_FREQ:-100}"

if [[ -z "${EXP_DIR}" ]]; then
  echo "EXP_DIR is required and must point to a training output directory with config.yaml" >&2
  exit 1
fi
if [[ ! -f "${EXP_DIR}/config.yaml" ]]; then
  echo "Missing training config: ${EXP_DIR}/config.yaml" >&2
  exit 1
fi
if [[ ! -d "${DATA_ROOT}/${SUITE}" ]]; then
  echo "Missing processed LIBERO suite directory: ${DATA_ROOT}/${SUITE}" >&2
  exit 1
fi
if [[ ! -d "${WAN_MODEL_PATH}" ]]; then
  echo "Missing Wan model directory: ${WAN_MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${VIDEOCOF_LORA_PATH}" ]]; then
  echo "Missing VideoCoF LoRA checkpoint: ${VIDEOCOF_LORA_PATH}" >&2
  exit 1
fi
if [[ -n "${CHECKPOINT}" && ! -f "${CHECKPOINT}" ]]; then
  echo "Missing policy checkpoint: ${CHECKPOINT}" >&2
  exit 1
fi

if [[ -n "${RESULT_SUFFIX}" && "${RESULT_SUFFIX}" != _* ]]; then
  RESULT_DIR_SUFFIX="_${RESULT_SUFFIX}"
else
  RESULT_DIR_SUFFIX="${RESULT_SUFFIX}"
fi

wrapper_args=(
  --suite "${SUITE}"
  --exp-dir "${EXP_DIR}"
  --data-root "${DATA_ROOT}"
  --train-gpus "${TRAIN_GPUS}"
  --env-gpus "${ENV_GPUS}"
  --vec-env-num "${VEC_ENV_NUM}"
  --num-env-rollouts "${NUM_ENV_ROLLOUTS}"
  --video-speedup "${VIDEO_SPEEDUP}"
  --loop-times "${LOOP_TIMES}"
  --hydra-override "++model_cfg.track_cfg.type=videocof"
  --hydra-override "++model_cfg.track_cfg.track_fn=null"
  --hydra-override "++model_cfg.track_cfg.wm_mode=online"
  --hydra-override "++model_cfg.track_cfg.wan_model_path=${WAN_MODEL_PATH}"
  --hydra-override "++model_cfg.track_cfg.videocof_lora_path=${VIDEOCOF_LORA_PATH}"
  --hydra-override "++model_cfg.track_cfg.source_frames=${VIDEOCOF_SOURCE_FRAMES}"
  --hydra-override "++model_cfg.track_cfg.future_frames=${VIDEOCOF_FUTURE_FRAMES}"
  --hydra-override "++model_cfg.track_cfg.num_inference_steps=${VIDEOCOF_STEPS}"
  --hydra-override "++model_cfg.track_cfg.device=${VIDEOCOF_DEVICE}"
  --hydra-override "++model_cfg.track_cfg.weight_dtype=${VIDEOCOF_DTYPE}"
  --hydra-override "++model_cfg.track_cfg.inference_height=${VIDEOCOF_HEIGHT}"
  --hydra-override "++model_cfg.track_cfg.inference_width=${VIDEOCOF_WIDTH}"
  --hydra-override "++model_cfg.track_cfg.source_view_name=${VIDEOCOF_SOURCE_VIEW}"
  --hydra-override "++model_cfg.track_cfg.source_view_index=${VIDEOCOF_SOURCE_VIEW_INDEX}"
  --hydra-override "++model_cfg.track_cfg.source_condition_latents=${VIDEOCOF_SOURCE_CONDITION_LATENTS}"
  --hydra-override "++model_cfg.track_cfg.sampler_name=${VIDEOCOF_SAMPLER}"
  --hydra-override "++model_cfg.track_cfg.shift=${VIDEOCOF_SHIFT}"
  --hydra-override "++model_cfg.track_cfg.guidance_scale=${VIDEOCOF_GUIDANCE_SCALE}"
  --hydra-override "++model_cfg.track_cfg.rope_segment_gap=${VIDEOCOF_ROPE_SEGMENT_GAP}"
  --hydra-override "++model_cfg.track_cfg.repeat_rope=${VIDEOCOF_REPEAT_ROPE}"
  --hydra-override "++model_cfg.track_cfg.policy_context_refresh_interval=${VIDEOCOF_CALL_FREQ}"
  --hydra-override "++dataset_cfg.wm_mode=online"
  --hydra-override "++dataset_cfg.wm_source_frames=${VIDEOCOF_SOURCE_FRAMES}"
)

if [[ -n "${CHECKPOINT}" ]]; then
  wrapper_args+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${RESULT_SUFFIX}" ]]; then
  wrapper_args+=(--result-suffix "${RESULT_SUFFIX}")
fi
if [[ -n "${RENDER_IMAGE_SIZE}" ]]; then
  wrapper_args+=(--render-image-size "${RENDER_IMAGE_SIZE}")
fi
if [[ -n "${TASK_NAMES}" ]]; then
  IFS=',' read -r -a task_names <<< "${TASK_NAMES}"
  for task_name in "${task_names[@]}"; do
    wrapper_args+=(--task-name "${task_name}")
  done
fi
if [[ -n "${TASK_LIMIT}" ]]; then
  wrapper_args+=(--task-limit "${TASK_LIMIT}")
fi
if [[ -n "${HORIZON}" ]]; then
  wrapper_args+=(--horizon "${HORIZON}")
fi
if [[ "${SAVE_FIRST_VIDEO_ONLY}" == "true" ]]; then
  wrapper_args+=(--save-first-video-only)
fi
if [[ "${DRY_RUN}" == "true" ]]; then
  wrapper_args+=(--dry-run)
fi

echo "Launching DP VideoCoF policy evaluation"
echo "  exp dir: ${EXP_DIR}"
echo "  suite: ${SUITE}"
echo "  checkpoint: ${CHECKPOINT:-<unevaluated .ckpt files>}"
echo "  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "  train_gpus: ${TRAIN_GPUS}"
echo "  env_gpus: ${ENV_GPUS}"
echo "  vec_env_num: ${VEC_ENV_NUM}"
echo "  num_env_rollouts: ${NUM_ENV_ROLLOUTS}"
echo "  task_names: ${TASK_NAMES:-<all>}"
echo "  task_limit: ${TASK_LIMIT:-<none>}"
echo "  horizon: ${HORIZON:-<config>}"
echo "  LIBERO_CONFIG_PATH: ${LIBERO_CONFIG_PATH}"
echo "  results: ${EXP_DIR}/eval_results${RESULT_DIR_SUFFIX}/"
echo "  Wan model: ${WAN_MODEL_PATH}"
echo "  VideoCoF LoRA: ${VIDEOCOF_LORA_PATH}"
echo "  VideoCoF call freq: every ${VIDEOCOF_CALL_FREQ} policy step(s)"

python -m dp_training.scripts.eval_libero_policy_diff_action "${wrapper_args[@]}" "$@"
