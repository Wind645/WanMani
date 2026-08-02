#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
HANDTRACK_MANIFEST="${HANDTRACK_MANIFEST:-${ROOT_DIR}/manifests/dataset7_gemini_fast25f_clean_hand_recon_targetflow.json}"
CLEAN_MANIFEST="${CLEAN_MANIFEST:-${ROOT_DIR}/manifests/dataset7_gemini_fast25f_clean_hand_recon_target_flow_clean.json}"

export MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/dataset7}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-${CLEAN_MANIFEST}}"
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/output_videocof_cache_dataset7_gemini_handtrack_mixed_480x832}"
export NUM_GPUS="${NUM_GPUS:-8}"
export VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
export PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
export PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
export EXCLUDE_ACTION_SUBSTRING="${EXCLUDE_ACTION_SUBSTRING:-}"
export PROMPT_MODE="${PROMPT_MODE:-default}"
export CACHE_MODE="${CACHE_MODE:-all}"
export SOURCE_LATENT_MODE="${SOURCE_LATENT_MODE:-mixed}"
export MIXED_KEYPOINT_FRACTION="${MIXED_KEYPOINT_FRACTION:-0.5}"
export MIXED_KEYPOINT_SEED="${MIXED_KEYPOINT_SEED:-42}"
export TARGET_FLOW_KEY="${TARGET_FLOW_KEY:-target_optical_flow_video}"
export HAND_RECON_KEY="${HAND_RECON_KEY:-hand_reconstruction}"
export KEYPOINT_CONF_THRESHOLD="${KEYPOINT_CONF_THRESHOLD:-0.2}"
export MAX_KEYPOINT_HANDS="${MAX_KEYPOINT_HANDS:-2}"
export KEYPOINT_COPY_RADIUS="${KEYPOINT_COPY_RADIUS:-2}"
export MISSING_KEYPOINT_POLICY="${MISSING_KEYPOINT_POLICY:-fallback_original}"

cd "${ROOT_DIR}"

python3 - <<'PY' "${HANDTRACK_MANIFEST}" "${CLEAN_MANIFEST}" "${TARGET_FLOW_KEY}"
import json
import sys
from pathlib import Path

source_path = Path(sys.argv[1])
target_path = Path(sys.argv[2])
target_flow_key = sys.argv[3]

with source_path.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

if not isinstance(manifest, list):
    raise SystemExit(f"Expected list manifest at {source_path}, got {type(manifest).__name__}")

clean = []
bad = []
missing_target_flow = []
for index, item in enumerate(manifest):
    text = (item.get("text") or item.get("edit_instruction") or item.get("prompt") or "").strip()
    if not text or text.startswith("TODO:") or item.get("text_source") == "dataset7_metadata_placeholder":
        bad.append(index)
        continue
    if not item.get(target_flow_key):
        missing_target_flow.append(index)
    clean.append(item)

target_path.parent.mkdir(parents=True, exist_ok=True)
with target_path.open("w", encoding="utf-8") as f:
    json.dump(clean, f, indent=2, ensure_ascii=False)

print(f"Wrote clean manifest: {target_path}")
print(f"Clean rows: {len(clean)}")
print(f"Dropped placeholder/bad rows: {len(bad)}")
if bad:
    print("First dropped indices:", ",".join(str(i) for i in bad[:20]))
if missing_target_flow:
    print(f"Rows without {target_flow_key}: {len(missing_target_flow)}")
    print("First missing target-flow indices:", ",".join(str(i) for i in missing_target_flow[:20]))
PY

echo "Preprocessing mixed hand-track cache with clean captions"
echo "Manifest: ${TRAIN_DATA_META}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS}"
echo "Cache mode: ${CACHE_MODE}"
echo "Source latent mode: ${SOURCE_LATENT_MODE}"
echo "Target flow key: ${TARGET_FLOW_KEY}"

torchrun --nproc_per_node="${NUM_GPUS}" scripts/videocof/preprocess_cached_training_data_handtrack.py \
  --config_path="config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --train_data_dir="${TRAIN_DATA_DIR}" \
  --train_data_meta="${TRAIN_DATA_META}" \
  --output_dir="${OUTPUT_DIR}" \
  --video_sample_size="${VIDEO_SAMPLE_SIZE}" \
  --video_sample_stride=1 \
  --preprocess_batch_size="${PREPROCESS_BATCH_SIZE}" \
  --dataloader_num_workers="${PREPROCESS_WORKERS}" \
  --source_frames=25 \
  --reasoning_frames=25 \
  --target_frames=25 \
  --tokenizer_max_length=512 \
  --vae_mini_batch=1 \
  --dtype=bf16 \
  --vae_encode_mode=mode \
  --prompt_mode="${PROMPT_MODE}" \
  --cache_mode="${CACHE_MODE}" \
  --source_latent_mode="${SOURCE_LATENT_MODE}" \
  --mixed_keypoint_fraction="${MIXED_KEYPOINT_FRACTION}" \
  --mixed_keypoint_seed="${MIXED_KEYPOINT_SEED}" \
  --target_flow_key="${TARGET_FLOW_KEY}" \
  --hand_recon_key="${HAND_RECON_KEY}" \
  --keypoint_conf_threshold="${KEYPOINT_CONF_THRESHOLD}" \
  --max_keypoint_hands="${MAX_KEYPOINT_HANDS}" \
  --keypoint_copy_radius="${KEYPOINT_COPY_RADIUS}" \
  --missing_keypoint_policy="${MISSING_KEYPOINT_POLICY}"
