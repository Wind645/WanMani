#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
INPUT_ROOT="${INPUT_ROOT:-${ROOT_DIR}/dataset7_human_robot_pairs_i1_25f_10k/staging/raw}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/dataset7_human_robot_pairs_i1_25f_10k/staging/raft_flow}"
LOG_ROOT="${LOG_ROOT:-${ROOT_DIR}/dataset7_human_robot_pairs_i1_25f_10k/staging/raft_logs}"
PAIR_BATCH_SIZE="${PAIR_BATCH_SIZE:-16}"
MAX_FLOW="${MAX_FLOW:-20.0}"
MAX_SIZE="${MAX_SIZE:-384}"
WEIGHTS_PATH="${WEIGHTS_PATH:-/root/.cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth}"

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}"

PIDS=()
for idx in "${!GPU_ARR[@]}"; do
  gpu="${GPU_ARR[$idx]}"
  log_file="${LOG_ROOT}/shard_${idx}.log"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    cd "${ROOT_DIR}"
    python /mnt/dataset/yumi/wzk/robot_MT/tools/pred_raft_flow_videos_tree.py \
      --input-root "${INPUT_ROOT}" \
      --output-root "${OUTPUT_ROOT}" \
      --weights-path "${WEIGHTS_PATH}" \
      --device cuda:0 \
      --max-flow "${MAX_FLOW}" \
      --pair-batch-size "${PAIR_BATCH_SIZE}" \
      --max-size "${MAX_SIZE}" \
      --shard-index "${idx}" \
      --num-shards "${#GPU_ARR[@]}" \
      > "${log_file}" 2>&1
  ) &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  wait "${pid}"
done
