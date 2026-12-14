#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for argument in "$@"; do
    case "${argument}" in
        -h|--help)
            cat <<'HELP'
用法：bash scripts/run_mkgy_image_generation.sh [选项]

MKG-Y 519 个缺图实体，每实体生成 3 张图片，只运行 Stage 0–3。
不调用 Judge / CLIP / BLIP 评分，不选择最佳图，不执行基于评分的 Reflect。
需要本地 Qwen 服务、Qwen3-Reranker 和 SDXL；无需配置评分服务。

先在独立终端运行 bash scripts/run_qwen7b.sh，服务就绪后启动本脚本。
默认激活 conda kb、后台运行，补全进程使用物理 GPU 1，千问使用 GPU 0。

选项：
  --prepare-only   仅核对 519 个实体并保存代码与配置快照，不开始生成
  --resume DIR     恢复已有 Stage 0–3 生成任务
  --retry-failed   恢复时重试失败或出图不足的实体
  --foreground     前台运行并保存日志
  -h, --help       显示帮助

环境变量：MMKGC_PYTHON、CONDA_ENV、PIPELINE_GPU、CANDIDATE_BUDGET、DATASET_DIR、JOB_DIR、RUN_NAME。
默认任务名：mkgy_image_stage03_519_3img_<北京时间>。
候选图片：outputs/<任务名>/entities/<实体目录名>/generated_images/image_00{1,2,3}.png。
事实、提示词、生成参数与调用记录随实体保存；progress.json 保存实时进度。
恢复会校验图片 SHA256，跳过已经生成成功的实体。
HELP
            exit 0 ;;
    esac
done

exec bash "${SCRIPT_DIR}/run_mkgy_image_completion.sh" --skip-stage4 "$@"
