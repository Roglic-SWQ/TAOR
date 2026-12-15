#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'HELP'
用法：bash scripts/run_mkgw_image_generation.sh [选项]

MKG-W 全量缺图补全：读取 image_alignment/missing_images.tsv，每实体生成 3 张候选。
先在另一个终端执行 QWEN_GPU=0 bash scripts/run_qwen7b.sh 并等待服务就绪。
本脚本默认让 Qwen3-Reranker 和 SDXL 常驻物理 GPU 1，顺序推理；OOM 时退回按阶段切换。
只运行 Stage 0–3；保留候选、事实、提示词和调用记录，暂不执行 Stage 4 评分。

选项：
  --prepare-only   仅核对全量缺图名单并冻结代码/配置，不访问模型服务
  --resume DIR     恢复已有 MKG-W 图片生成任务，复用冻结的代码/配置
  --foreground     前台运行，同时保存 worker.log；默认后台运行
  --retry-failed   配合 --resume 重试失败实体；partial 实体只补缺失图片
  --offload-image-models     新任务主动按阶段切换显存；默认两个模型常驻 GPU
  -h, --help       显示帮助

环境变量：
  MMKGC_PYTHON     默认优先 .venv-pipeline/bin/python，其次 CONDA_ENV/bin/python
  CONDA_ENV        默认 /mnt/data/LRJ/envs/kb
  PIPELINE_GPU     默认 1；进程内统一映射为 cuda:0
  QWEN_ENDPOINT    默认 http://127.0.0.1:${QWEN_PORT:-12345}/v1
  DATASET_DIR      默认 datasets/MKG-W
  CANDIDATE_BUDGET 默认 3
  SDXL_SEED       默认 20261215
  JOB_DIR          新任务目录，必须位于项目 outputs/ 下
  RUN_NAME         默认 mkgw_image_stage03_3img_<北京时间>

候选输出：outputs/<任务名>/entities/<QID>/generated_images/image_001.png 等。
progress.json 查看进度，completion_manifest.jsonl 查看逐实体结果。
源数据集保持原样；候选未评分，不指定最佳图。
HELP
}
fail() { echo "ERROR: $*" >&2; exit 1; }

RESUME_DIR=""
FOREGROUND=0
PREPARE_ONLY=0
RETRY_ARGS=()
MODEL_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--resume 需要任务目录"
            RESUME_DIR="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        --retry-failed) RETRY_ARGS=(--retry-failed); shift ;;
        --keep-image-models-on-gpu) MODEL_ARGS=(--keep-image-models-on-gpu); shift ;;
        --offload-image-models) MODEL_ARGS=(--no-keep-image-models-on-gpu); shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "未知选项：$1（使用 --help 查看用法）" ;;
    esac
done
[[ -n "${RESUME_DIR}" || ${#RETRY_ARGS[@]} -eq 0 ]] || fail "--retry-failed 请与 --resume 一起使用"
[[ -z "${RESUME_DIR}" || ${#MODEL_ARGS[@]} -eq 0 ]] || fail "恢复任务使用已保存的显存策略，不能添加显存策略选项"

CONDA_ENV="${CONDA_ENV:-/mnt/data/LRJ/envs/kb}"
if [[ -z "${MMKGC_PYTHON:-}" ]]; then
    if [[ -x "${PROJECT_ROOT}/.venv-pipeline/bin/python" ]]; then
        MMKGC_PYTHON="${PROJECT_ROOT}/.venv-pipeline/bin/python"
    else
        MMKGC_PYTHON="${CONDA_ENV}/bin/python"
    fi
fi
command -v "${MMKGC_PYTHON}" >/dev/null 2>&1 || fail "Python 不可用：${MMKGC_PYTHON}"
PIPELINE_GPU="${PIPELINE_GPU:-1}"
[[ "${PIPELINE_GPU}" =~ ^[0-9]+$ ]] || fail "PIPELINE_GPU 必须为单张物理 GPU 编号"
export PIPELINE_GPU CUDA_VISIBLE_DEVICES="${PIPELINE_GPU}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
cd "${PROJECT_ROOT}"

if [[ -n "${RESUME_DIR}" ]]; then
    [[ -f "${RESUME_DIR}/job_config.json" ]] || fail "恢复目录没有 job_config.json"
    JOB_DIR="$(cd -- "${RESUME_DIR}" && pwd)"
else
    CANDIDATE_BUDGET="${CANDIDATE_BUDGET:-3}"
    SDXL_SEED="${SDXL_SEED:-20261215}"
    [[ "${CANDIDATE_BUDGET}" =~ ^[1-9][0-9]*$ ]] || fail "CANDIDATE_BUDGET 必须为正整数"
    [[ "${SDXL_SEED}" =~ ^[0-9]+$ ]] || fail "SDXL_SEED 必须为非负整数"
    DATASET_DIR="${DATASET_DIR:-${PROJECT_ROOT}/datasets/MKG-W}"
    RUN_NAME="${RUN_NAME:-mkgw_image_stage03_${CANDIDATE_BUDGET}img_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
    JOB_DIR="${JOB_DIR:-${PROJECT_ROOT}/outputs/${RUN_NAME}}"
    [[ ! -e "${JOB_DIR}" ]] || fail "任务目录已存在，请使用 --resume"
    QWEN_ENDPOINT="${QWEN_ENDPOINT:-http://127.0.0.1:${QWEN_PORT:-12345}/v1}"
    "${MMKGC_PYTHON}" -B "${SCRIPT_DIR}/complete_mkgw_image_generation.py" \
        --dataset-dir "${DATASET_DIR}" --job-dir "${JOB_DIR}" \
        --qwen-endpoint "${QWEN_ENDPOINT}" --candidate-budget "${CANDIDATE_BUDGET}" \
        --sdxl-seed "${SDXL_SEED}" "${MODEL_ARGS[@]}"
    JOB_DIR="$(cd -- "${JOB_DIR}" && pwd)"
fi
FROZEN_RUNNER="${JOB_DIR}/config_snapshots/completion_runner.py"
[[ -f "${FROZEN_RUNNER}" ]] || fail "任务代码快照缺失"
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --check "${JOB_DIR}"
echo "任务目录：${JOB_DIR}"
echo "补全 GPU：${PIPELINE_GPU}（进程内 cuda:0）；千问沿用任务保存的服务地址"
echo "进度：${JOB_DIR}/progress.json"
echo "恢复：bash scripts/run_mkgw_image_generation.sh --resume '${JOB_DIR}' --retry-failed"
if [[ "${PREPARE_ONLY}" -eq 1 ]]; then
    echo "名单和快照已准备并通过校验，尚未生成图片。"
    exit 0
fi
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --check "${JOB_DIR}" --check-services
if [[ "${FOREGROUND}" -eq 1 ]]; then
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --worker "${JOB_DIR}" "${RETRY_ARGS[@]}" \
        2>&1 | tee -a "${JOB_DIR}/worker.log"
else
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --worker "${JOB_DIR}" --launch "${RETRY_ARGS[@]}"
fi
