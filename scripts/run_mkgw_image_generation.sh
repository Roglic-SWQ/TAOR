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
  --entity-manifest FILE  只处理指定 JSON 名单中的原始缺图实体
  --expected-entities N   校验本次名单实体数
  --resume DIR     恢复已有 MKG-W 图片生成任务，复用冻结的代码/配置
  --auto-resume    JOB_DIR 或 RUN_NAME 对应的任务已存在时自动恢复
  --start-qwen     本地千问未启动时调用 run_qwen7b.sh，默认使用 GPU 0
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
  ENTITY_MANIFEST  可选固定分片名单；恢复时检查与冻结名单一致
  EXPECTED_ENTITIES 可选实体数断言
  QWEN_GPU         --start-qwen 使用的显卡，默认 0
  QWEN_STARTUP_TIMEOUT_SECONDS 千问启动等待上限，默认 600 秒

候选输出：outputs/<任务名>/entities/<QID>/generated_images/image_001.png 等。
progress.json 查看进度，completion_manifest.jsonl 查看逐实体结果。
源数据集保持原样；候选未评分，不指定最佳图。
HELP
}
fail() { echo "ERROR: $*" >&2; exit 1; }

RESUME_DIR=""
FOREGROUND=0
PREPARE_ONLY=0
AUTO_RESUME=0
START_QWEN=0
ENTITY_MANIFEST="${ENTITY_MANIFEST:-}"
EXPECTED_ENTITIES="${EXPECTED_ENTITIES:-}"
RETRY_ARGS=()
MODEL_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--resume 需要任务目录"
            RESUME_DIR="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        --auto-resume) AUTO_RESUME=1; shift ;;
        --start-qwen) START_QWEN=1; shift ;;
        --entity-manifest)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "--entity-manifest 需要名单路径"
            ENTITY_MANIFEST="$2"; shift 2 ;;
        --expected-entities)
            [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || fail "--expected-entities 需要正整数"
            EXPECTED_ENTITIES="$2"; shift 2 ;;
        --retry-failed) RETRY_ARGS=(--retry-failed); shift ;;
        --keep-image-models-on-gpu) MODEL_ARGS=(--keep-image-models-on-gpu); shift ;;
        --offload-image-models) MODEL_ARGS=(--no-keep-image-models-on-gpu); shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "未知选项：$1（使用 --help 查看用法）" ;;
    esac
done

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
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,${NO_PROXY}}${no_proxy:+,${no_proxy}}"
export no_proxy="${NO_PROXY}"
cd "${PROJECT_ROOT}"

SCOPE_ARGS=()
if [[ -n "${ENTITY_MANIFEST}" ]]; then
    [[ -f "${ENTITY_MANIFEST}" ]] || fail "实体名单不存在：${ENTITY_MANIFEST}"
    SCOPE_ARGS+=(--entity-manifest "${ENTITY_MANIFEST}")
fi
if [[ -n "${EXPECTED_ENTITIES}" ]]; then
    [[ "${EXPECTED_ENTITIES}" =~ ^[1-9][0-9]*$ ]] || fail "EXPECTED_ENTITIES 必须为正整数"
    SCOPE_ARGS+=(--expected-entities "${EXPECTED_ENTITIES}")
fi
if [[ -z "${RESUME_DIR}" && "${AUTO_RESUME}" -eq 1 ]]; then
    [[ -n "${JOB_DIR:-}" || -n "${RUN_NAME:-}" ]] || fail "--auto-resume 需要固定 JOB_DIR 或 RUN_NAME"
    AUTO_JOB_DIR="${JOB_DIR:-${PROJECT_ROOT}/outputs/${RUN_NAME}}"
    if [[ -f "${AUTO_JOB_DIR}/job_config.json" ]]; then
        RESUME_DIR="${AUTO_JOB_DIR}"
    fi
fi
[[ -n "${RESUME_DIR}" || ${#RETRY_ARGS[@]} -eq 0 ]] || fail "--retry-failed 需要一个已有任务"
[[ -z "${RESUME_DIR}" || ${#MODEL_ARGS[@]} -eq 0 ]] || fail "恢复任务使用已保存的显存策略，不能添加显存策略选项"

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
        --sdxl-seed "${SDXL_SEED}" "${MODEL_ARGS[@]}" "${SCOPE_ARGS[@]}"
    JOB_DIR="$(cd -- "${JOB_DIR}" && pwd)"
fi
FROZEN_RUNNER="${JOB_DIR}/config_snapshots/completion_runner.py"
[[ -f "${FROZEN_RUNNER}" ]] || fail "任务代码快照缺失"
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --check "${JOB_DIR}" "${SCOPE_ARGS[@]}"
echo "任务目录：${JOB_DIR}"
echo "补全 GPU：${PIPELINE_GPU}（进程内 cuda:0）；千问沿用任务保存的服务地址"
echo "进度：${JOB_DIR}/progress.json"
echo "恢复：bash scripts/run_mkgw_image_generation.sh --resume '${JOB_DIR}' --retry-failed"
if [[ "${PREPARE_ONLY}" -eq 1 ]]; then
    echo "名单和快照已准备并通过校验，尚未生成图片。"
    exit 0
fi
if [[ "${START_QWEN}" -eq 1 ]]; then
    command -v curl >/dev/null 2>&1 || fail "自动启动千问需要 curl"
    SAVED_QWEN_ENDPOINT="$("${MMKGC_PYTHON}" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["qwen_endpoint"])' "${JOB_DIR}/job_config.json")"
    qwen_ready() {
        curl --fail --silent --noproxy '*' --connect-timeout 2 --max-time 5 \
            "${SAVED_QWEN_ENDPOINT%/}/models" >/dev/null 2>&1
    }
    if qwen_ready; then
        echo "沿用已有千问服务：${SAVED_QWEN_ENDPOINT}"
    else
        QWEN_GPU="${QWEN_GPU:-0}"
        [[ "${QWEN_GPU}" =~ ^[0-9]+$ && "${QWEN_GPU}" != "${PIPELINE_GPU}" ]] || fail "QWEN_GPU 必须为与 PIPELINE_GPU 不同的单张显卡"
        SERVICE_PORT="$("${MMKGC_PYTHON}" -B -c 'import sys; from urllib.parse import urlsplit; u=urlsplit(sys.argv[1]); assert u.scheme=="http" and u.hostname in {"127.0.0.1","localhost"} and u.path.rstrip("/")=="/v1", "自动启动仅支持本机 http://127.0.0.1:PORT/v1"; print(u.port or 80)' "${SAVED_QWEN_ENDPOINT}")"
        QWEN_STARTUP_TIMEOUT_SECONDS="${QWEN_STARTUP_TIMEOUT_SECONDS:-600}"
        [[ "${QWEN_STARTUP_TIMEOUT_SECONDS}" =~ ^[1-9][0-9]*$ ]] || fail "千问启动等待上限必须为正整数"
        mkdir -p "${PROJECT_ROOT}/outputs/_logs"
        QWEN_LOG="${PROJECT_ROOT}/outputs/_logs/$(basename -- "${JOB_DIR}").qwen.log"
        nohup env QWEN_GPU="${QWEN_GPU}" QWEN_PORT="${SERVICE_PORT}" QWEN_HOST=127.0.0.1 \
            bash "${SCRIPT_DIR}/run_qwen7b.sh" >>"${QWEN_LOG}" 2>&1 </dev/null &
        SERVICE_PID=$!
        echo "启动千问：GPU ${QWEN_GPU}，PID ${SERVICE_PID}，日志 ${QWEN_LOG}"
        SERVICE_DEADLINE=$((SECONDS + QWEN_STARTUP_TIMEOUT_SECONDS))
        until qwen_ready; do
            kill -0 "${SERVICE_PID}" 2>/dev/null || fail "千问启动进程已退出，请检查 ${QWEN_LOG}"
            [[ ${SECONDS} -lt ${SERVICE_DEADLINE} ]] || fail "等待千问超时，请检查 PID ${SERVICE_PID} 和 ${QWEN_LOG}"
            sleep 3
        done
    fi
fi
"${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --check "${JOB_DIR}" --check-services "${SCOPE_ARGS[@]}"
if [[ "${FOREGROUND}" -eq 1 ]]; then
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --worker "${JOB_DIR}" "${RETRY_ARGS[@]}" \
        2>&1 | tee -a "${JOB_DIR}/worker.log"
else
    "${MMKGC_PYTHON}" -B "${FROZEN_RUNNER}" --worker "${JOB_DIR}" --launch "${RETRY_ARGS[@]}"
fi
