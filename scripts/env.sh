#!/usr/bin/env bash
# Source this file to use the existing environment and this project checkout.
MMKGC_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MMKGC_PYTHON="${MMKGC_PYTHON:-/mnt/data/LRJ/envs/kb/bin/python}"
export QWEN_PYTHON="${QWEN_PYTHON:-${MMKGC_PROJECT_ROOT}/.venv-qwen7b/bin/python}"
export PATH="$(dirname -- "${MMKGC_PYTHON}"):${PATH}"
export PYTHONPATH="${MMKGC_PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
