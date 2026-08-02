#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
GEMINI_MANIFEST="${GEMINI_MANIFEST:-/mnt/dataset/yumi/wzk/robot_MT/dataset_ready/videocof_motion_transfer/gemini_dataset7_half_trim97_target_only_fast25f_w8/updated_manifest.json}"
CLEAN_MANIFEST="${CLEAN_MANIFEST:-${ROOT_DIR}/manifests/dataset7_gemini_fast25f_clean.json}"

export MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/dataset7}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-${CLEAN_MANIFEST}}"
export OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/output_videocof_cache_dataset7_gemini_fast25f_clean_all}"
export NUM_GPUS="${NUM_GPUS:-8}"
export VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
export PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
export PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
export EXCLUDE_ACTION_SUBSTRING="${EXCLUDE_ACTION_SUBSTRING:-}"
export PROMPT_MODE="${PROMPT_MODE:-default}"
export CACHE_MODE="all"

cd "${ROOT_DIR}"

python3 - <<'PY' "${GEMINI_MANIFEST}" "${CLEAN_MANIFEST}"
import json
import sys
from pathlib import Path

source_path = Path(sys.argv[1])
target_path = Path(sys.argv[2])

with source_path.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

if not isinstance(manifest, list):
    raise SystemExit(f"Expected list manifest at {source_path}, got {type(manifest).__name__}")

clean = []
bad = []
for index, item in enumerate(manifest):
    text = (item.get("text") or item.get("edit_instruction") or item.get("prompt") or "").strip()
    if not text or text.startswith("TODO:") or item.get("text_source") == "dataset7_metadata_placeholder":
        bad.append(index)
        continue
    clean.append(item)

target_path.parent.mkdir(parents=True, exist_ok=True)
with target_path.open("w", encoding="utf-8") as f:
    json.dump(clean, f, indent=2)

print(f"Wrote clean manifest: {target_path}")
print(f"Clean rows: {len(clean)}")
print(f"Dropped placeholder/bad rows: {len(bad)}")
if bad:
    print("First dropped indices:", ",".join(str(i) for i in bad[:20]))
PY

echo "Preprocessing cache with clean captions"
echo "Manifest: ${TRAIN_DATA_META}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS}"
echo "Cache mode: ${CACHE_MODE}"

torchrun --nproc_per_node="${NUM_GPUS}" scripts/videocof/preprocess_cached_training_data.py \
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
  --cache_mode="${CACHE_MODE}"
