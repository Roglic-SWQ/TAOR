#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'HELP'
用法：bash scripts/run_qwen7b.sh

激活 conda 环境 kb，在前台启动本地 Qwen2-VL-7B 服务。
默认 GPU 0、端口 12345、单请求最多 4 张图片。
兼容解释器默认使用项目 .venv-qwen7b/bin/python；它共享 kb 包并覆盖千问所需的版本。

环境变量：
  CONDA_ENV        默认 /mnt/data/LRJ/envs/kb
  QWEN_PYTHON      千问兼容解释器路径
  QWEN_GPU         默认 0
  QWEN_PORT        默认 12345
  QWEN_MODEL_DIR   默认 Qwen/Qwen2-VL-7B-Instruct
  QWEN_GPU_MEMORY_UTILIZATION  默认 0.90
  QWEN_MAX_MODEL_LEN          默认 12288（输入与输出 token 总量）
  QWEN_MAX_NUM_SEQS           默认 4（同时处理的请求上限）
  QWEN_MAX_IMAGES_PER_PROMPT  默认 4

服务就绪后，在另一个终端执行：
  bash scripts/run_mkgy_text_completion.sh
HELP
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) echo "未知参数：$1；使用 --help 查看用法" >&2; exit 1 ;;
esac

CONDA_ENV="${CONDA_ENV:-/mnt/data/LRJ/envs/kb}"
QWEN_PYTHON="${QWEN_PYTHON:-${PROJECT_ROOT}/.venv-qwen7b/bin/python}"
QWEN_MODEL_DIR="${QWEN_MODEL_DIR:-${PROJECT_ROOT}/Qwen/Qwen2-VL-7B-Instruct}"
QWEN_HOST="${QWEN_HOST:-127.0.0.1}"
QWEN_PORT="${QWEN_PORT:-12345}"
QWEN_MODEL_NAME="${QWEN_MODEL_NAME:-Qwen/Qwen2-VL-7B-Instruct}"
QWEN_GPU="${QWEN_GPU:-0}"
QWEN_GPU_MEMORY_UTILIZATION="${QWEN_GPU_MEMORY_UTILIZATION:-0.90}"
QWEN_MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-12288}"
QWEN_MAX_NUM_SEQS="${QWEN_MAX_NUM_SEQS:-4}"
QWEN_MAX_IMAGES_PER_PROMPT="${QWEN_MAX_IMAGES_PER_PROMPT:-4}"
QWEN_DTYPE="${QWEN_DTYPE:-bfloat16}"
VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"

if [[ ! "${QWEN_MAX_IMAGES_PER_PROMPT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "QWEN_MAX_IMAGES_PER_PROMPT must be a positive integer" >&2
    exit 1
fi
if [[ ! "${QWEN_MAX_NUM_SEQS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "QWEN_MAX_NUM_SEQS must be a positive integer" >&2
    exit 1
fi

if [[ -x "${CONDA_ENV}/bin/python" ]]; then
    export PATH="${CONDA_ENV}/bin:${PATH}"
elif ! command -v conda >/dev/null 2>&1; then
    if [[ -x "${CONDA_EXE:-}" ]]; then
        CONDA_COMMAND="${CONDA_EXE}"
    elif [[ -x "${HOME}/miniconda3/bin/conda" ]]; then
        CONDA_COMMAND="${HOME}/miniconda3/bin/conda"
    else
        echo "conda was not found in PATH; initialize conda first" >&2
        exit 1
    fi
else
    CONDA_COMMAND=conda
fi

if [[ -n "${CONDA_COMMAND:-}" ]]; then
    CONDA_BASE="$("${CONDA_COMMAND}" info --base)"
    if [[ ! -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
        echo "conda activation script was not found under ${CONDA_BASE}" >&2
        exit 1
    fi
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
fi

if [[ ! -d "${QWEN_MODEL_DIR}" ]]; then
    echo "Qwen model directory does not exist: ${QWEN_MODEL_DIR}" >&2
    exit 1
fi

if [[ ! -x "${QWEN_PYTHON}" ]]; then
    echo "Qwen service Python was not found: ${QWEN_PYTHON}; see docs/stage1-stage2-runtime.zh.md" >&2
    exit 1
fi

export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${PROJECT_ROOT}/outputs/_cache/numba}"
export OUTLINES_CACHE_DIR="${OUTLINES_CACHE_DIR:-${PROJECT_ROOT}/outputs/_cache/outlines}"
mkdir -p "${NUMBA_CACHE_DIR}" "${OUTLINES_CACHE_DIR}"

"${QWEN_PYTHON}" -B - <<'PY'
import sys
try:
    from pyairports.airports import AIRPORT_LIST
    import outlines
    import vllm
    import transformers
except Exception as exc:
    print(f'千问依赖检查失败：{type(exc).__name__}: {exc}', file=sys.stderr)
    print('解释器：' + sys.executable, file=sys.stderr)
    print('修复说明见 docs/mkgy-text-completion.zh.md；此时尚未加载模型。', file=sys.stderr)
    raise SystemExit(1)
print('千问依赖检查通过；Transformers ' + transformers.__version__)
PY

echo "Starting Qwen service"
echo "  environment: ${CONDA_ENV}"
echo "  python:      ${QWEN_PYTHON}"
echo "  model:       ${QWEN_MODEL_DIR}"
echo "  endpoint:    http://${QWEN_HOST}:${QWEN_PORT}/v1"
echo "  model name:  ${QWEN_MODEL_NAME}"
echo "  attention:   ${VLLM_ATTENTION_BACKEND}"
echo "  GPU:         ${QWEN_GPU}"
echo "  memory use:  ${QWEN_GPU_MEMORY_UTILIZATION}"
echo "  max tokens:  ${QWEN_MAX_MODEL_LEN}"
echo "  max seqs:    ${QWEN_MAX_NUM_SEQS}"
echo "  max images:  ${QWEN_MAX_IMAGES_PER_PROMPT}"

export VLLM_ATTENTION_BACKEND
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
CUDA_VISIBLE_DEVICES="${QWEN_GPU}" exec "${QWEN_PYTHON}" -m vllm.entrypoints.openai.api_server \
    --model "${QWEN_MODEL_DIR}" \
    --served-model-name "${QWEN_MODEL_NAME}" \
    --host "${QWEN_HOST}" \
    --port "${QWEN_PORT}" \
    --dtype "${QWEN_DTYPE}" \
    --gpu-memory-utilization "${QWEN_GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${QWEN_MAX_MODEL_LEN}" \
    --max-num-seqs "${QWEN_MAX_NUM_SEQS}" \
    --middleware mmkgc.adapters.request_deadline.RequestDeadlineMiddleware \
    --limit-mm-per-prompt "image=${QWEN_MAX_IMAGES_PER_PROMPT}"
