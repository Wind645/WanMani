#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
METADATA="${METADATA:-/mnt/dataset/yumi/wzk/robot_MT/metadata_train_enhance_failure_updated_bridgev2_scripted_raw_h264.json}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
FLOW_NAME="${FLOW_NAME:-raft_flow.mp4}"
PAIR_BATCH_SIZE="${PAIR_BATCH_SIZE:-16}"
MAX_FLOW="${MAX_FLOW:-20.0}"
WEIGHTS_PATH="${WEIGHTS_PATH:-/root/.cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth}"
LOG_DIR="${LOG_DIR:-/mnt/dataset/yumi/wzk/robot_MT/bridgev2/raft_flow_logs/metadata_train_enhance_failure}"
REPORT="${REPORT:-${LOG_DIR}/launcher_report.json}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-0}"

cd "${ROOT_DIR}"

CMD=(
  python
  scripts/videocof/bridgev2_raft_flow_from_metadata.py
  --metadata "${METADATA}"
  --weights-path "${WEIGHTS_PATH}"
  --gpus "${GPUS}"
  --flow-name "${FLOW_NAME}"
  --pair-batch-size "${PAIR_BATCH_SIZE}"
  --max-flow "${MAX_FLOW}"
  --log-dir "${LOG_DIR}"
  --report "${REPORT}"
)

if [[ -n "${LIMIT}" ]]; then
  CMD+=(--limit "${LIMIT}")
fi
if [[ "${OVERWRITE}" == "1" ]]; then
  CMD+=(--overwrite)
fi

echo "Metadata: ${METADATA}"
echo "GPUs: ${GPUS}"
echo "Flow name: ${FLOW_NAME}"
echo "Logs: ${LOG_DIR}"
echo "Report: ${REPORT}"
echo "Pair batch size: ${PAIR_BATCH_SIZE}"

"${CMD[@]}"
