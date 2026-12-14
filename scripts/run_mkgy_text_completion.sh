#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'HELP'
用法：bash scripts/run_mkgy_text_completion.sh [选项]

全量 MKG-Y 缺文补全：默认包含空描述和消歧义占位描述，每实体目标 3 条不同文本。
当前数据对应 505 个实体。先运行 bash scripts/run_qwen7b.sh 并等待服务就绪。
Sentence-BERT 30% + Judge 70%，执行逐事实检查和有界 Reflection。
文本专用短 ID 映射与缓存；最多两个在途实体、三个 Judge 请求。
生成结果先保存，评分失败后恢复任务会复用已有文本。

选项：
  --resume DIR     恢复已有任务，使用任务保存的代码和配置
  --skip-completed-from DIR  新任务跳过该任务已成功选稿的实体（包含有有效选中稿的部分评分实体）
  --foreground    前台运行，同时将输出追加到任务 worker.log
  --prepare-only  仅生成名单、代码和配置快照，不访问模型服务、不开始生成
  -h, --help      显示帮助

环境变量：
  CONDA_ENV        默认 /mnt/data/LRJ/envs/kb
  MMKGC_PYTHON     显式指定 Python 时跳过 conda 激活
  PIPELINE_GPU     补全进程的物理 GPU，默认 1；千问默认使用 GPU 0
  CANDIDATE_BUDGET 每实体文本目标数量，默认 3
  RUN_NAME         新任务名称，默认包含候选数量和启动时间
  JOB_DIR          新任务输出目录，默认 outputs/<RUN_NAME>

示例：
  bash scripts/run_mkgy_text_completion.sh
  bash scripts/run_mkgy_text_completion.sh --foreground
  bash scripts/run_mkgy_text_completion.sh --resume outputs/<任务名>

输出：candidates.tsv、selected_texts.tsv、逐实体五阶段结果及评分、progress.json、worker.log。
生成文本单独保存并标记来源；证据不足或无法获得 3 条不同文本时明确记录数量不足。
HELP
}

fail() { echo "ERROR: $*" >&2; exit 1; }

RESUME_DIR=""
SKIP_COMPLETED_FROM=""
FOREGROUND=0
PREPARE_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--resume 需要任务目录"
            RESUME_DIR="$2"; shift 2 ;;
        --skip-completed-from)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--skip-completed-from 需要任务目录"
            SKIP_COMPLETED_FROM="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "未知选项：$1（使用 --help 查看用法）" ;;
    esac
done
[[ -z "${RESUME_DIR}" || -z "${SKIP_COMPLETED_FROM}" ]] || fail "跳过旧成功实体需新建任务，不能与 --resume 同用"

CONDA_ENV="${CONDA_ENV:-/mnt/data/LRJ/envs/kb}"
PIPELINE_GPU="${PIPELINE_GPU:-1}"
CANDIDATE_BUDGET="${CANDIDATE_BUDGET:-3}"
RUN_NAME="${RUN_NAME:-mkgy_missing_text_${CANDIDATE_BUDGET}text_$(date +%Y%m%d_%H%M%S)}"
JOB_DIR="${RESUME_DIR:-${JOB_DIR:-${PROJECT_ROOT}/outputs/${RUN_NAME}}}"
RUNNER="${SCRIPT_DIR}/complete_mkgy_missing_texts.py"

if [[ -z "${MMKGC_PYTHON:-}" && -x "${CONDA_ENV}/bin/python" ]]; then
    MMKGC_PYTHON="${CONDA_ENV}/bin/python"
fi
if [[ -z "${MMKGC_PYTHON:-}" ]]; then
    if command -v conda >/dev/null 2>&1; then
        CONDA_COMMAND=conda
    elif [[ -x "${CONDA_EXE:-}" ]]; then
        CONDA_COMMAND="${CONDA_EXE}"
    elif [[ -x "${HOME}/miniconda3/bin/conda" ]]; then
        CONDA_COMMAND="${HOME}/miniconda3/bin/conda"
    else
        fail "找不到 conda；请初始化 conda 或设置 MMKGC_PYTHON"
    fi
    CONDA_BASE="$("${CONDA_COMMAND}" info --base)"
    [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]] || fail "找不到 conda 激活脚本"
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
    MMKGC_PYTHON="$(command -v python)"
fi
command -v "${MMKGC_PYTHON}" >/dev/null 2>&1 || fail "Python 不可用：${MMKGC_PYTHON}"
cd "${PROJECT_ROOT}"

if [[ -n "${RESUME_DIR}" && ! -f "${JOB_DIR}/job_config.json" ]]; then
    fail "恢复目录没有 job_config.json：${JOB_DIR}"
fi
if [[ ! -f "${JOB_DIR}/job_config.json" ]]; then
    [[ ! -e "${JOB_DIR}" ]] || fail "目录已存在但没有任务配置，不能覆盖：${JOB_DIR}"
    PREPARE_ARGS=()
    if [[ -n "${SKIP_COMPLETED_FROM}" ]]; then
        PREPARE_ARGS+=(--skip-completed-from "${SKIP_COMPLETED_FROM}")
    fi
    "${MMKGC_PYTHON}" -B "${RUNNER}" --job-dir "${JOB_DIR}" \
        --candidate-budget "${CANDIDATE_BUDGET}" --scope all --text-policy usable_description "${PREPARE_ARGS[@]}"
elif [[ -n "${SKIP_COMPLETED_FROM}" ]]; then
    fail "--skip-completed-from 仅用于新任务，请使用新的 JOB_DIR"
fi

FROZEN_RUNNER="${JOB_DIR}/config_snapshots/completion_runner.py"
[[ -f "${FROZEN_RUNNER}" ]] || fail "任务代码快照缺失：${FROZEN_RUNNER}"
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --job-dir "${JOB_DIR}" --check
echo "任务目录：${JOB_DIR}"
echo "查看进度：cat '${JOB_DIR}/progress.json'"
echo "查看日志：tail -f '${JOB_DIR}/worker.log'"
echo "恢复命令：bash scripts/run_mkgy_text_completion.sh --resume '${JOB_DIR}'"
if [[ "${PREPARE_ONLY}" -eq 1 ]]; then
    echo "准备和校验完成，尚未开始生成。"
    exit 0
fi

"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --job-dir "${JOB_DIR}" --check-services
export CUDA_VISIBLE_DEVICES="${PIPELINE_GPU}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

if [[ "${FOREGROUND}" -eq 1 ]]; then
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --job-dir "${JOB_DIR}" --worker \
        2>&1 | tee -a "${JOB_DIR}/worker.log"
else
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --job-dir "${JOB_DIR}" --launch
fi
