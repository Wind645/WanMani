#!/usr/bin/env bash

set -euo pipefail

# ROOT_DIR="/mnt/dataset/yumi/wzk/robot_MT/VideoCoF"
ROOT_DIR="/mnt/dataset/yumi/wzk/robot_MT/VideoCoF"
MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${ROOT_DIR}/output_videocof_train_dataset7_gemini_fast25f_newrope_newprompt_ropegap}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-25900}"
# OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/results/infer_dataset7_sample_10700_newrope_ropegap}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/results/cases_run_25900_newrope_ropegap_futurepred4_sourcecond4_again}"
SEED="${SEED:-0}"
NUM_GPUS="${NUM_GPUS:-8}"
INFER_SCRIPT="${INFER_SCRIPT:-inference.py}"
INCLUDE_SOURCE_IN_COT_OUTPUT="${INCLUDE_SOURCE_IN_COT_OUTPUT:-1}"
USE_MOTION_TRANSFER_TEMPORAL_POSITIONS="${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS:-1}"
ROPE_SEGMENT_GAP="${ROPE_SEGMENT_GAP:-3}"
FUTURE_PREDICTION_MODE="${FUTURE_PREDICTION_MODE:-1}"
SOURCE_CONDITION_LATENTS="${SOURCE_CONDITION_LATENTS:-4}"

# Default to the cleaned Gemini manifest, with placeholder-caption rows removed.
MANIFEST_PATH="${MANIFEST_PATH:-${ROOT_DIR}/manifests/dataset7_gemini_fast25f_clean.json}"
SAMPLE_COUNT="${SAMPLE_COUNT:-16}"
SAMPLE_OFFSET="${SAMPLE_OFFSET:-0}"
SAMPLE_INDICES="${SAMPLE_INDICES:-}"
MANIFEST_NAME="${MANIFEST_NAME:-dataset7_eval_samples}"

SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
REASONING_FRAMES="${REASONING_FRAMES:-25}"
NUM_FRAMES="${NUM_FRAMES:-75}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"

if [[ ! -d "${MODEL_NAME}" ]]; then
  echo "Model directory not found: ${MODEL_NAME}" >&2
  exit 1
fi

if [[ ! -d "${TRAIN_OUTPUT_DIR}" ]]; then
  echo "Training output directory not found: ${TRAIN_OUTPUT_DIR}" >&2
  exit 1
fi

if [[ ! -f "${MANIFEST_PATH}" ]]; then
  echo "Manifest not found: ${MANIFEST_PATH}" >&2
  exit 1
fi

if [[ "${CHECKPOINT_STEP}" == "latest" ]]; then
  CHECKPOINT_DIR="$(find "${TRAIN_OUTPUT_DIR}" -maxdepth 1 -mindepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
else
  CHECKPOINT_DIR="${TRAIN_OUTPUT_DIR}/checkpoint-${CHECKPOINT_STEP}"
fi

if [[ -z "${CHECKPOINT_DIR:-}" || ! -d "${CHECKPOINT_DIR}" ]]; then
  echo "Checkpoint directory not found for CHECKPOINT_STEP=${CHECKPOINT_STEP}" >&2
  exit 1
fi

VIDEOCOF_PATH="${VIDEOCOF_PATH:-${CHECKPOINT_DIR}/pytorch_lora_weights.safetensors}"
if [[ ! -f "${VIDEOCOF_PATH}" ]]; then
  echo "VideoCoF checkpoint not found: ${VIDEOCOF_PATH}" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required to extract target first frames but was not found in PATH." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

TASKS_JSON="${OUTPUT_DIR}/${MANIFEST_NAME}.json"
FRAMES_DIR="${OUTPUT_DIR}/target_first_frames"

python3 - <<'PY' "${MANIFEST_PATH}" "${TASKS_JSON}" "${FRAMES_DIR}" "${SAMPLE_COUNT}" "${SAMPLE_OFFSET}" "${SAMPLE_INDICES}"
import json
import os
import subprocess
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
tasks_json = Path(sys.argv[2])
frames_dir = Path(sys.argv[3])
sample_count = int(sys.argv[4])
sample_offset = int(sys.argv[5])
sample_indices_raw = sys.argv[6].strip()

with manifest_path.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

if not isinstance(manifest, list):
    raise SystemExit(f"Expected a list manifest at {manifest_path}, got {type(manifest).__name__}")

if sample_indices_raw:
    selected_indices = []
    for part in sample_indices_raw.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0 or idx >= len(manifest):
            raise SystemExit(f"SAMPLE_INDICES contains out-of-range index {idx} for manifest of size {len(manifest)}")
        selected_indices.append(idx)
else:
    if sample_count <= 0:
        raise SystemExit("SAMPLE_COUNT must be >= 1")
    if sample_offset < 0:
        raise SystemExit("SAMPLE_OFFSET must be >= 0")
    selected_indices = list(range(sample_offset, min(sample_offset + sample_count, len(manifest))))

if not selected_indices:
    raise SystemExit("No samples selected for inference")

frames_dir.mkdir(parents=True, exist_ok=True)
tasks = []

for idx in selected_indices:
    item = manifest[idx]
    original_video = item.get("original_video")
    grounded_video = item.get("grounded_video", item.get("ground_video"))
    edited_video = item.get("edited_video")
    text = (item.get("text") or item.get("edit_instruction") or item.get("prompt") or "").strip()

    missing = []
    for label, path in (
        ("original_video", original_video),
        ("grounded_video", grounded_video),
        ("edited_video", edited_video),
    ):
        if not path or not Path(path).is_file():
            missing.append(f"{label}={path}")
    if missing:
        raise SystemExit(f"Manifest index {idx} has missing files: {', '.join(missing)}")
    if not text or text.startswith("TODO:"):
        raise SystemExit(f"Manifest index {idx} does not have a usable caption")

    stem = Path(edited_video).stem
    first_frame_path = frames_dir / f"{idx:06d}_{stem}_first.png"
    if not first_frame_path.is_file():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                edited_video,
                "-vf",
                "select=eq(n\\,0)",
                "-vframes",
                "1",
                str(first_frame_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    tasks.append(
        {
            "task_type": item.get("dataset_name", "dataset7"),
            "sample_id": f"{idx:06d}_{stem}",
            "source_video_path": original_video,
            "grounded_video_path": grounded_video,
            "target_video_path": edited_video,
            "other_first_frame": str(first_frame_path),
            "text": text,
            "manifest_index": idx,
        }
    )

tasks_json.write_text(json.dumps(tasks, indent=2), encoding="utf-8")

print(f"Prepared {len(tasks)} inference tasks")
print(f"Task manifest: {tasks_json}")
for task in tasks:
    print(f"[{task['manifest_index']}] {task['sample_id']}: {task['text']}")
PY

echo "Model: ${MODEL_NAME}"
echo "Checkpoint: ${VIDEOCOF_PATH}"
echo "Manifest: ${MANIFEST_PATH}"
echo "Task manifest: ${TASKS_JSON}"
echo "Inference script: ${INFER_SCRIPT}"
echo "Inference resolution: ${WIDTH}x${HEIGHT}"
echo "Output dir: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS}"
echo "Future prediction mode: ${FUTURE_PREDICTION_MODE}"
echo "Source condition latents: ${SOURCE_CONDITION_LATENTS}"

cd "${ROOT_DIR}"

EXTRA_ARGS=()
if [[ "${INCLUDE_SOURCE_IN_COT_OUTPUT}" == "1" ]]; then
  EXTRA_ARGS+=(--include_source_in_cot_output)
fi
if [[ "${USE_MOTION_TRANSFER_TEMPORAL_POSITIONS}" == "1" ]]; then
  EXTRA_ARGS+=(--use_motion_transfer_temporal_positions)
fi
if [[ "${FUTURE_PREDICTION_MODE}" == "1" ]]; then
  EXTRA_ARGS+=(--future_prediction_mode --source_condition_latents "${SOURCE_CONDITION_LATENTS}")
fi
EXTRA_ARGS+=(--rope_segment_gap "${ROPE_SEGMENT_GAP}")

torchrun --nproc_per_node="${NUM_GPUS}" "${INFER_SCRIPT}" \
  --model_name "${MODEL_NAME}" \
  --videocof_path "${VIDEOCOF_PATH}" \
  --test_json "${TASKS_JSON}" \
  --output_dir "${OUTPUT_DIR}" \
  --seed "${SEED}" \
  --num_frames "${NUM_FRAMES}" \
  --source_frames "${SOURCE_FRAMES}" \
  --reasoning_frames "${REASONING_FRAMES}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  "${EXTRA_ARGS[@]}"
