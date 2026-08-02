#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/mnt/dataset/yumi/wzk/robot_MT/VideoCoF"
CUDA_VISIBLE_DEVICES="0,1"
NUM_GPUS=2
MASTER_PORT="${MASTER_PORT:-29500}"

MODEL_NAME="${ROOT_DIR}/models/Diffusion_Transformer/Wan2.1-T2V-14B"
TRAIN_OUTPUT_DIR="/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/bridgev2_ssv2_robotwin_human2robot"
CACHED_DATA_DIR="/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/output_videocof_cache_robotwin_bridgev2_ssv2_dataset7_mixed_40k"
CACHED_DATA_META="${CACHED_DATA_DIR}/manifest.json"

CHECKPOINT_DIR="$(find "${TRAIN_OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
VIDEOCOF_PATH="${CHECKPOINT_DIR}/pytorch_lora_weights.safetensors"

INDICES="11542,11578,11506"
SEEDS="0 1 2 3 4 5 6 7 8 9"
OUTPUT_ROOT="${ROOT_DIR}/cases/robotwin_3index_10seeds"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
cd "${ROOT_DIR}"

echo "Checkpoint: ${VIDEOCOF_PATH}"
echo "Cache: ${CACHED_DATA_DIR}"
echo "Indices: ${INDICES}"
echo "Seeds: ${SEEDS}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES} (nproc=${NUM_GPUS})"

for SEED in ${SEEDS}; do
  OUTPUT_DIR="${OUTPUT_ROOT}/seed_${SEED}"
  mkdir -p "${OUTPUT_DIR}"

  echo "========== seed ${SEED} -> ${OUTPUT_DIR}"
  torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" \
    scripts/videocof/ssv2_cache_infer.py \
    --model_name "${MODEL_NAME}" \
    --videocof_path "${VIDEOCOF_PATH}" \
    --gpu_memory_mode model_full_load \
    --output_dir "${OUTPUT_DIR}" \
    --seed "${SEED}" \
    --height 480 --width 832 \
    --num_frames 75 --source_frames 25 --reasoning_frames 25 \
    --num_inference_steps 50 --shift 3 --guidance_scale 5.0 \
    --motion_transfer_temporal_index_mode shared_source_ground \
    --triplet_attention_mode source_self_only \
    --rope_segment_gap 5 \
    --source_condition_latents 4 \
    --cached_data_dir "${CACHED_DATA_DIR}" \
    --cached_data_meta "${CACHED_DATA_META}" \
    --indices "${INDICES}" \
    --use_motion_transfer_temporal_positions \
    --include_source_in_cot_output
done
