#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
PAIR_ROOT="${PAIR_ROOT:-/mnt/dataset/yumi/wzk/robot_MT/sharepoint_gap_lab2/processed_flow_fast320_small_v2/motion_pairs_25f/pairs}"
SOURCE_MANIFEST="${SOURCE_MANIFEST:-/mnt/dataset/yumi/wzk/robot_MT/sharepoint_gap_lab2/processed_flow_fast320_small_v2/motion_pairs_25f/manifest.captioned_from_xlsx.jsonl}"
PREPROCESS_MANIFEST="${PREPROCESS_MANIFEST:-/mnt/dataset/yumi/wzk/robot_MT/sharepoint_gap_lab2/processed_flow_fast320_small_v2/motion_pairs_25f/preprocess_source_handtrack_flow_source_480x832.json}"
CLEAN_MANIFEST="${CLEAN_MANIFEST:-/mnt/dataset/yumi/wzk/robot_MT/sharepoint_gap_lab2/processed_flow_fast320_small_v2/motion_pairs_25f/preprocess_source_handtrack_flow_source_480x832.clean.json}"

export MODEL_NAME="${MODEL_NAME:-${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B}"
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-/mnt/dataset/yumi/wzk/robot_MT/sharepoint_gap_lab2}"
export TRAIN_DATA_META="${TRAIN_DATA_META:-${CLEAN_MANIFEST}}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_sharepoint_gap_lab2_source_handtrack_flow_source_480x832}"
export NUM_GPUS="${NUM_GPUS:-8}"
export VIDEO_SAMPLE_SIZE="${VIDEO_SAMPLE_SIZE:-480x832}"
export PREPROCESS_BATCH_SIZE="${PREPROCESS_BATCH_SIZE:-1}"
export PREPROCESS_WORKERS="${PREPROCESS_WORKERS:-4}"
export PROMPT_MODE="${PROMPT_MODE:-target}"
export CACHE_MODE="${CACHE_MODE:-all}"
export SOURCE_LATENT_MODE="${SOURCE_LATENT_MODE:-target_first_frame_keypoints}"
export TARGET_FLOW_KEY="${TARGET_FLOW_KEY:-target_optical_flow_video}"
export HAND_RECON_KEY="${HAND_RECON_KEY:-hand_reconstruction}"
export KEYPOINT_CONF_THRESHOLD="${KEYPOINT_CONF_THRESHOLD:-0.2}"
export MAX_KEYPOINT_HANDS="${MAX_KEYPOINT_HANDS:-2}"
export KEYPOINT_COPY_RADIUS="${KEYPOINT_COPY_RADIUS:-3}"
export MISSING_KEYPOINT_POLICY="${MISSING_KEYPOINT_POLICY:-error}"
export SOURCE_FRAMES="${SOURCE_FRAMES:-25}"
export REASONING_FRAMES="${REASONING_FRAMES:-25}"
export TARGET_FRAMES="${TARGET_FRAMES:-25}"

cd "${ROOT_DIR}"

python3 - <<'PY' "${PAIR_ROOT}" "${SOURCE_MANIFEST}" "${PREPROCESS_MANIFEST}" "${CLEAN_MANIFEST}" "${HAND_RECON_KEY}" "${TARGET_FLOW_KEY}"
import json
import sys
from pathlib import Path

pair_root = Path(sys.argv[1]).resolve()
source_manifest_path = Path(sys.argv[2]).resolve()
preprocess_manifest_path = Path(sys.argv[3]).resolve()
clean_manifest_path = Path(sys.argv[4]).resolve()
hand_recon_key = sys.argv[5]
target_flow_key = sys.argv[6]


def iter_source_rows(path: Path):
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise SystemExit(f"Expected list/jsonl manifest at {path}, got {type(payload).__name__}")
    for row in payload:
        yield row


rows_by_sample = {}
for row in iter_source_rows(source_manifest_path):
    sample_id = str(row.get("sample_id") or "")
    if sample_id:
        rows_by_sample[sample_id] = row

manifest = []
missing = {
    "caption": [],
    "flow_clip": [],
    "source_clip": [],
    "hamer": [],
    "hamer_no_hand": [],
    "hamer_failed": [],
    "meta": [],
}

for meta_path in sorted(pair_root.glob("*/meta.json")):
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        missing["meta"].append(str(meta_path))
        continue

    sample_id = str(meta.get("sample_id") or meta_path.parent.name)
    source_row = rows_by_sample.get(sample_id, {})
    source_clip = meta_path.parent / "source.mp4"
    flow_clip = meta_path.parent / "flow.mp4"
    caption = (source_row.get("text") or meta.get("text") or "").strip()
    hand_recon = meta.get("hamer_reconstruction")

    problems = False
    if not source_clip.is_file():
        missing["source_clip"].append(sample_id)
        problems = True
    if not flow_clip.is_file():
        missing["flow_clip"].append(sample_id)
        problems = True
    if not caption:
        missing["caption"].append(sample_id)
        problems = True
    if not isinstance(hand_recon, dict):
        missing["hamer"].append(sample_id)
        problems = True
    elif hand_recon.get("status") != "success":
        if hand_recon.get("status") == "no_hand_detected":
            missing["hamer_no_hand"].append(sample_id)
        else:
            missing["hamer_failed"].append(sample_id)
        problems = True
    elif int(hand_recon.get("num_detections") or 0) <= 0:
        missing["hamer_no_hand"].append(sample_id)
        problems = True
    if problems:
        continue

    item = {
        "type": "video",
        "dataset_name": "sharepoint_gap_lab2_source_handtrack_flow_source_480x832",
        "sample_id": sample_id,
        "text": caption,
        "text_source": source_row.get("text_source", meta.get("text_source", "")),
        "original_video": str(source_clip.resolve()),
        "edited_video": str(source_clip.resolve()),
        "grounded_video": str(flow_clip.resolve()),
        "ground_video": str(flow_clip.resolve()),
        target_flow_key: str(flow_clip.resolve()),
        hand_recon_key: hand_recon,
        "source_video": meta.get("source_video", ""),
        "flow_video": meta.get("flow_video", ""),
        "source_rel_path": meta.get("source_rel_path", ""),
        "pair_dir": str(meta_path.parent.resolve()),
        "pair_meta_path": str(meta_path.resolve()),
        "clip_frames": meta.get("clip_frames", 25),
        "fps": meta.get("fps", 10.0),
        "sample_stride": meta.get("sample_stride", 1),
        "start_frame": meta.get("start_frame"),
        "end_frame": meta.get("end_frame"),
        "caption_sheet": meta.get("caption_sheet", ""),
        "caption_scene": meta.get("caption_scene", ""),
        "source_latent_recipe": "first_frame_keypoints_from_source_clip",
        "reasoning_video_recipe": "optical_flow_clip",
        "target_video_recipe": "full_source_clip",
    }
    manifest.append(item)

preprocess_manifest_path.parent.mkdir(parents=True, exist_ok=True)
with preprocess_manifest_path.open("w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

clean = list(manifest)
with clean_manifest_path.open("w", encoding="utf-8") as f:
    json.dump(clean, f, indent=2, ensure_ascii=False)

print(f"Wrote preprocess manifest: {preprocess_manifest_path}")
print(f"Wrote clean manifest: {clean_manifest_path}")
print(f"Usable rows: {len(clean)}")
for key, values in missing.items():
    print(f"Missing {key}: {len(values)}")
    if values:
        print(f"First missing {key}: {','.join(values[:20])}")
PY

echo "Preprocessing source-handtrack + flow + source cache"
echo "Manifest: ${TRAIN_DATA_META}"
echo "Output: ${OUTPUT_DIR}"
echo "GPUs: ${NUM_GPUS}"
echo "Video sample size: ${VIDEO_SAMPLE_SIZE}"
echo "Source latent mode: ${SOURCE_LATENT_MODE}"
echo "Prompt mode: ${PROMPT_MODE}"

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
  --source_frames="${SOURCE_FRAMES}" \
  --reasoning_frames="${REASONING_FRAMES}" \
  --target_frames="${TARGET_FRAMES}" \
  --tokenizer_max_length=512 \
  --vae_mini_batch=1 \
  --dtype=bf16 \
  --vae_encode_mode=mode \
  --prompt_mode="${PROMPT_MODE}" \
  --cache_mode="${CACHE_MODE}" \
  --source_latent_mode="${SOURCE_LATENT_MODE}" \
  --mixed_keypoint_fraction=1.0 \
  --mixed_keypoint_seed=42 \
  --target_flow_key="${TARGET_FLOW_KEY}" \
  --hand_recon_key="${HAND_RECON_KEY}" \
  --keypoint_conf_threshold="${KEYPOINT_CONF_THRESHOLD}" \
  --max_keypoint_hands="${MAX_KEYPOINT_HANDS}" \
  --keypoint_copy_radius="${KEYPOINT_COPY_RADIUS}" \
  --missing_keypoint_policy="${MISSING_KEYPOINT_POLICY}"
