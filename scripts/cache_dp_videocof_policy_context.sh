#!/usr/bin/env bash

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

SUITE="${SUITE:-all}"
SUITES="${SUITES:-${SUITE}}"
if [[ "${SUITES}" == "all" ]]; then
  SUITES="libero_10,libero_90,libero_goal,libero_object,libero_spatial"
fi
NUM_DEMOS="${NUM_DEMOS:-10}"
DATA_ROOT="${DATA_ROOT:-data/atm_libero}"
OUTPUT_DIR="${OUTPUT_DIR:-output_dp_videocof_policy_context_cache}"

WAN_MODEL_PATH="${WAN_MODEL_PATH:-models/Diffusion_Transformer/Wan2.1-T2V-14B}"
VIDEOCOF_LORA_PATH="${VIDEOCOF_LORA_PATH:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_train_libero_image_only_gemini_target_only_source_as_target/checkpoint-540/pytorch_lora_weights.safetensors}"
VIDEOCOF_DEVICE="${VIDEOCOF_DEVICE:-cuda}"
VIDEOCOF_DTYPE="${VIDEOCOF_DTYPE:-bf16}"
VIDEOCOF_CACHE_DTYPE="${VIDEOCOF_CACHE_DTYPE:-bf16}"
VIDEOCOF_STEPS="${VIDEOCOF_STEPS:-4}"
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
CACHE_BATCH_SIZE="${CACHE_BATCH_SIZE:-1}"
CACHE_LIMIT_DEMOS="${CACHE_LIMIT_DEMOS:-}"
DINO_PREWEIGHT="${DINO_PREWEIGHT:-models/pretrained/dinov2_vitb14_pretrain.pth}"
SIGLIP_PRETRAINED="${SIGLIP_PRETRAINED:-models/pretrained/siglip-base-patch16-224}"

if [[ ! -d "${WAN_MODEL_PATH}" ]]; then
  echo "Missing Wan model directory: ${WAN_MODEL_PATH}" >&2
  exit 1
fi

if [[ ! -f "${VIDEOCOF_LORA_PATH}" ]]; then
  echo "Missing VideoCoF LoRA checkpoint: ${VIDEOCOF_LORA_PATH}" >&2
  exit 1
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

echo "Generating DP VideoCoF policy-context cache"
echo "  suites: ${SUITES}"
echo "  train demos: bc_train_${NUM_DEMOS}"
echo "  output: ${OUTPUT_DIR}"
echo "  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "  Wan model: ${WAN_MODEL_PATH}"
echo "  VideoCoF LoRA: ${VIDEOCOF_LORA_PATH}"

args=(
  --dataset_dir "${TRAIN_DATASET}"
  --output_dir "${OUTPUT_DIR}"
  --wan_model_path "${WAN_MODEL_PATH}"
  --videocof_lora_path "${VIDEOCOF_LORA_PATH}"
  --dino_preweight "${DINO_PREWEIGHT}"
  --siglip_pretrained "${SIGLIP_PRETRAINED}"
  --device "${VIDEOCOF_DEVICE}"
  --weight_dtype "${VIDEOCOF_DTYPE}"
  --cache_dtype "${VIDEOCOF_CACHE_DTYPE}"
  --batch_size "${CACHE_BATCH_SIZE}"
  --source_frames "${VIDEOCOF_SOURCE_FRAMES}"
  --future_frames "${VIDEOCOF_FUTURE_FRAMES}"
  --source_condition_latents "${VIDEOCOF_SOURCE_CONDITION_LATENTS}"
  --num_inference_steps "${VIDEOCOF_STEPS}"
  --inference_height "${VIDEOCOF_HEIGHT}"
  --inference_width "${VIDEOCOF_WIDTH}"
  --sampler_name "${VIDEOCOF_SAMPLER}"
  --shift "${VIDEOCOF_SHIFT}"
  --guidance_scale "${VIDEOCOF_GUIDANCE_SCALE}"
  --rope_segment_gap "${VIDEOCOF_ROPE_SEGMENT_GAP}"
  --source_view "${VIDEOCOF_SOURCE_VIEW}"
  --source_view_index "${VIDEOCOF_SOURCE_VIEW_INDEX}"
)

if [[ "${VIDEOCOF_REPEAT_ROPE}" == "true" ]]; then
  args+=(--repeat_rope)
else
  args+=(--no-repeat_rope)
fi

if [[ -n "${CACHE_LIMIT_DEMOS}" ]]; then
  args+=(--limit_demos "${CACHE_LIMIT_DEMOS}")
fi

python scripts/cache_dp_videocof_policy_context.py "${args[@]}" "$@"
