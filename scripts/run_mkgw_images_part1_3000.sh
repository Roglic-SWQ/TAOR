#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# Machine 1: fixed 3,000 pending entities, independently resumable.
export ENTITY_MANIFEST="${PROJECT_ROOT}/configs/mkgw-pending-20261216/part1-3000.json"
export EXPECTED_ENTITIES=3000
export RUN_NAME="${RUN_NAME:-mkgw_pending_20261216_part1_3000}"
export QWEN_GPU="${QWEN_GPU:-0}" PIPELINE_GPU="${PIPELINE_GPU:-1}"
exec bash "${SCRIPT_DIR}/run_mkgw_image_generation.sh" --auto-resume --start-qwen "$@"
