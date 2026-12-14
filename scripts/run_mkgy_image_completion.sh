#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'HELP'
用法：bash scripts/run_mkgy_image_completion.sh [选项]

全量 MKG-Y 缺图补全：519 个实体，每实体先生成 3 张候选，再由 Stage 4 评分选出最佳图。
保留全部候选、五阶段结果、评分及有界 Reflect 修复记录。
请先运行 bash scripts/run_qwen7b.sh 并等待千问服务就绪；Judge 读取项目 .env。

选项：
  --prepare-only   只核对名单和保存快照，不访问模型服务、不启动生成
  --resume DIR     恢复已有任务，复用任务保存的代码和配置
  --foreground     前台运行，日志同时保存
  --retry-failed   恢复时重试失败或没有合格图片的实体
  --skip-stage4    只运行 Stage 0–3，保存三张候选，不评分、不选最佳图、不执行 Reflect
  -h, --help       显示帮助

环境变量：
  CONDA_ENV        默认 /mnt/data/LRJ/envs/kb
  MMKGC_PYTHON     显式指定 Python 时跳过 conda 激活
  PIPELINE_GPU     Reranker / SDXL / CLIP / BLIP 的物理 GPU，默认 1；千问使用 GPU 0
  CANDIDATE_BUDGET 初始候选数，默认 3
  DATASET_DIR      默认 datasets/MKG-Y
  JOB_DIR          新任务输出目录，必须位于项目 outputs/ 下
  RUN_NAME         默认 mkgy_missing_image_519_3img_<北京时间>

输出：
  entities/<实体目录名>/generated_images/   候选图及生成参数
  entities/<实体目录名>/4_kg_aware_candidate_consistency_ranking.json  评分
  completed_images/<实体目录名>/image.png  通过评分门槛的最佳图
  completion_manifest.jsonl、progress.json、entity_timing.csv

原始 MKG-Y 图片和索引保持原样。无合格图片或初始生成不足 3 张时记录失败。
HELP
}
fail() { echo "ERROR: $*" >&2; exit 1; }

RESUME_DIR=""
FOREGROUND=0
PREPARE_ONLY=0
SKIP_STAGE4=0
MODE_ARGS=()
RETRY_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--resume 需要任务目录"
            RESUME_DIR="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        --retry-failed) RETRY_ARGS=(--retry-failed); shift ;;
        --skip-stage4) SKIP_STAGE4=1; MODE_ARGS=(--skip-stage4); shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "未知选项：$1（使用 --help 查看用法）" ;;
    esac
done
[[ -n "${RESUME_DIR}" || ${#RETRY_ARGS[@]} -eq 0 ]] || fail "--retry-failed 请与 --resume 一起使用"

CONDA_ENV="${CONDA_ENV:-/mnt/data/LRJ/envs/kb}"
CANDIDATE_BUDGET="${CANDIDATE_BUDGET:-3}"
[[ "${CANDIDATE_BUDGET}" =~ ^[1-9][0-9]*$ ]] || fail "CANDIDATE_BUDGET 必须为正整数"
RUN_PREFIX=mkgy_missing_image
if [[ "${SKIP_STAGE4}" -eq 1 ]]; then RUN_PREFIX=mkgy_image_stage03; fi
RUN_NAME="${RUN_NAME:-${RUN_PREFIX}_519_${CANDIDATE_BUDGET}img_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
JOB_DIR="${RESUME_DIR:-${JOB_DIR:-${PROJECT_ROOT}/outputs/${RUN_NAME}}}"
DATASET_DIR="${DATASET_DIR:-${PROJECT_ROOT}/datasets/MKG-Y}"
PIPELINE_GPU="${PIPELINE_GPU:-1}"
RUNNER="${SCRIPT_DIR}/complete_mkgy_missing_images.py"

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
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
    MMKGC_PYTHON="$(command -v python)"
fi
command -v "${MMKGC_PYTHON}" >/dev/null 2>&1 || fail "Python 不可用：${MMKGC_PYTHON}"
cd "${PROJECT_ROOT}"
if [[ -n "${RESUME_DIR}" ]]; then
    [[ -f "${JOB_DIR}/job_config.json" ]] || fail "恢复目录没有 job_config.json"
else
    [[ ! -e "${JOB_DIR}" ]] || fail "任务目录已存在，请使用 --resume"
    "${MMKGC_PYTHON}" -B "${RUNNER}" --dataset-dir "${DATASET_DIR}" --job-dir "${JOB_DIR}" \
        --expected-entities 519 --candidate-budget "${CANDIDATE_BUDGET}" "${MODE_ARGS[@]}"
fi
FROZEN_RUNNER="${JOB_DIR}/config_snapshots/completion_runner.py"
[[ -f "${FROZEN_RUNNER}" ]] || fail "任务代码快照缺失"
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --check "${JOB_DIR}" "${MODE_ARGS[@]}"
echo "任务目录：${JOB_DIR}"
echo "进度：${JOB_DIR}/progress.json"
if [[ "${SKIP_STAGE4}" -eq 1 ]]; then
    echo "恢复：bash scripts/run_mkgy_image_generation.sh --resume '${JOB_DIR}' --retry-failed"
else
    echo "恢复：bash scripts/run_mkgy_image_completion.sh --resume '${JOB_DIR}' --retry-failed"
fi
if [[ "${PREPARE_ONLY}" -eq 1 ]]; then
    echo "名单和快照已准备并通过校验，尚未生成图片。"
    exit 0
fi
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --check "${JOB_DIR}" --check-services "${MODE_ARGS[@]}"
export PIPELINE_GPU
export CUDA_VISIBLE_DEVICES="${PIPELINE_GPU}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
if [[ "${FOREGROUND}" -eq 1 ]]; then
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --worker "${JOB_DIR}" "${RETRY_ARGS[@]}" "${MODE_ARGS[@]}" \
        2>&1 | tee -a "${JOB_DIR}/worker.log"
else
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --worker "${JOB_DIR}" --launch "${RETRY_ARGS[@]}" "${MODE_ARGS[@]}"
fi
