#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/dataset/yumi/wzk/robot_MT/VideoCoF}"
ROBOTWIN_CACHE_DIR="${ROBOTWIN_CACHE_DIR:-${ROOT_DIR}/output_videocof_cache_robotwin_rgb_raft_pairs_10k}"
BRIDGEV2_CACHE_DIR="${BRIDGEV2_CACHE_DIR:-${ROOT_DIR}/output_videocof_cache_bridgev2_action_direction_sequence_pairs_10k}"
SSV2_CACHE_DIR="${SSV2_CACHE_DIR:-${ROOT_DIR}/output_videocof_cache_ssv2_motion25_template_pairs_10k}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/output_videocof_cache_robotwin_bridgev2_ssv2_mixed_30k}"
ORDER="${ORDER:-round_robin}"
SEED="${SEED:-42}"
VERIFY_FILES="${VERIFY_FILES:-0}"

ROBOTWIN_MANIFEST="${ROBOTWIN_MANIFEST:-${ROBOTWIN_CACHE_DIR}/manifest.json}"
BRIDGEV2_MANIFEST="${BRIDGEV2_MANIFEST:-${BRIDGEV2_CACHE_DIR}/manifest.json}"
SSV2_MANIFEST="${SSV2_MANIFEST:-${SSV2_CACHE_DIR}/manifest.json}"

for dir_path in "${ROBOTWIN_CACHE_DIR}" "${BRIDGEV2_CACHE_DIR}" "${SSV2_CACHE_DIR}"; do
  if [[ ! -d "${dir_path}" ]]; then
    echo "Cache dir does not exist: ${dir_path}" >&2
    exit 1
  fi
done

if [[ ! -f "${ROBOTWIN_MANIFEST}" ]]; then
  echo "ROBOTWIN_MANIFEST missing: ${ROBOTWIN_MANIFEST}" >&2
  exit 1
fi

if [[ ! -f "${BRIDGEV2_MANIFEST}" ]]; then
  python scripts/videocof/rebuild_cache_manifest.py \
    --cache-dir "${BRIDGEV2_CACHE_DIR}/cache" \
    --output-manifest "${BRIDGEV2_MANIFEST}" \
    --source-dataset "$(basename "${BRIDGEV2_CACHE_DIR}")"
fi

if [[ ! -f "${SSV2_MANIFEST}" ]]; then
  echo "SSV2_MANIFEST missing: ${SSV2_MANIFEST}" >&2
  exit 1
fi

MERGE_ARGS=(
  --inputs
  "${ROBOTWIN_MANIFEST}"
  "${BRIDGEV2_MANIFEST}"
  "${SSV2_MANIFEST}"
  --output-dir "${OUTPUT_DIR}"
  --order "${ORDER}"
  --seed "${SEED}"
)

if [[ "${VERIFY_FILES}" == "1" ]]; then
  MERGE_ARGS+=(--verify-files)
fi

python scripts/videocof/merge_cached_manifests.py "${MERGE_ARGS[@]}"

echo "Merged manifest ready at ${OUTPUT_DIR}/manifest.json"
