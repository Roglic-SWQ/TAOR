# MKG-W 剩余任务分两台机器执行

固定名单来自 `mkgw_image_stage03_3img_20261216_104321` 的停止状态，导出时间为 2026-12-16。
只选择 checkpoint 状态为 `pending` 的 5,553 个实体，按原任务名单顺序拆分，两个名单没有交集。
原任务已生成的 129 个、失败的 16 个、中断的 1 个共 146 个实体保留在原任务中。

| 机器 | 启动脚本 | 固定名单 | 实体数 | 目标图片数 |
| --- | --- | --- | ---: | ---: |
| 机器一 | `scripts/run_mkgw_images_part1_3000.sh` | `configs/mkgw-pending-20261216/part1-3000.json` | 3,000 | 9,000 |
| 机器二 | `scripts/run_mkgw_images_part2_2553.sh` | `configs/mkgw-pending-20261216/part2-2553.json` | 2,553 | 7,659 |

两台机器分别使用自己的 GPU 0 和 GPU 1，每张显卡 24 GB。
GPU 0 运行千问；GPU 1 运行 Qwen3-Reranker-4B 与 SDXL，默认常驻显存、顺序推理。
每实体默认生成三张 1024×1024 候选，SDXL 20 步，只运行 Stage 0–3。
交付时两份任务仅完成准备校验，尚未启动模型或生成图片；下面的启动命令会实际执行生成。

## 两台机器分别启动

机器一进入项目目录后执行：

```bash
bash scripts/run_mkgw_images_part1_3000.sh
```

机器二进入各自的项目目录后执行：

```bash
bash scripts/run_mkgw_images_part2_2553.sh
```

脚本先核对固定名单、数据集实体 ID、缺图范围以及冻结文件指纹。
本机千问服务已就绪时直接复用；未就绪时调用现有 `scripts/run_qwen7b.sh` 在 GPU 0 后台启动，
默认最多等待 600 秒。千问健康检查通过后，在 GPU 1 后台启动图片补全。
本机模型请求绕过 HTTP 代理；其他地址沿用原代理设置。

再次执行同一命令会自动恢复对应任务，复用冻结代码和配置，跳过已成功生成的实体。
如果需要重试该分片内后来失败的实体，在同一命令后加 `--retry-failed`。
这不会把原全量任务中的 16 个失败实体加入分片。

需要前台运行并观察日志时加 `--foreground`。
仅准备或校验任务、暂不启动任何服务或生成图片时加 `--prepare-only`。

## 第二台机器需要的文件

把当前项目源码、`configs/`（含完整的 `mkgw-pending-20261216/`）、`scripts/`、
`datasets/MKG-W/` 和本地模型权重准备到第二台机器。
权重默认目录为 `Qwen/Qwen2-VL-7B-Instruct/`、`Qwen3-Reranker-4B/`、
`SDXL/stable-diffusion-xl-base-1.0/`，都相对于项目根目录。
数据集应保持同样的映射文件、文本、训练图谱与原始图片索引。

脚本不依赖原任务的 `outputs/`、checkpoint 或本机绝对路径；第二台在本机首次运行时重新准备自己的快照。
不要把第一台已经准备的任务目录当作第二台任务使用，冻结任务内部路径属于其创建机器。
两份固定名单应原样复制，不要在两台机器上分别重新计算 pending 范围。
不同项目路径也受支持，脚本从自身位置定位项目。

准备两个模型环境：千问默认使用 `.venv-qwen7b/bin/python`；补全默认使用 `.venv-pipeline/bin/python`。
千问兼容环境的现有说明见 `docs/stage1-stage2-runtime.zh.md`；补全环境需支持 Qwen3、Diffusers 和 SDXL，
本机已验证的配置为 Transformers 4.51.3、Diffusers 0.31.0、Torch 2.5.1。
如果解释器和基础 conda 环境安装在其他位置，可指定：

```bash
MMKGC_PYTHON=/path/to/pipeline/bin/python \
QWEN_PYTHON=/path/to/qwen/bin/python \
CONDA_ENV=/path/to/base-conda-env \
bash scripts/run_mkgw_images_part2_2553.sh
```

需要不同显卡或本地端口时，在首次创建任务时设置 `QWEN_GPU`、`PIPELINE_GPU`、`QWEN_PORT`。
默认分别为 0、1、12345。恢复使用任务保存的服务地址；显卡仍可通过环境变量指定。
若设置远程 `QWEN_ENDPOINT`，服务必须已启动，自动部署仅支持本机地址。

## 结果与日志

默认任务目录分别为：

```text
outputs/mkgw_pending_20261216_part1_3000/
outputs/mkgw_pending_20261216_part2_2553/
```

每个目录的 `progress.json` 查看进度，`completion_manifest.jsonl` 保存逐实体结果，
`entities/<QID>/generated_images/` 保存 PNG 和生成参数。
后台 worker 和自动启动的千问日志分别位于：

```text
outputs/_logs/<任务目录名>.log
outputs/_logs/<任务目录名>.qwen.log
```

两台机器的结果按不同 QID 合并到新的汇总目录即可，保留各自的任务记录和冻结快照。
两份新任务合计目标为 16,659 张候选，不会自动更改原全量任务的统计。
后续通过两个分片脚本继续执行这批 pending 实体，原全量任务保留作历史记录。
两份新任务创建时会冻结当前源码，包含已验证的身份复核、文本回退、重复输出控制修改。
导演关系方向问题仍沿用当前实现。

## 分片审计

`configs/mkgw-pending-20261216/split-summary.json` 保存源任务状态、数量、文件 SHA-256 及各分片边界。
`excluded-entities.json` 保存这次没有分配的 146 个实体及原状态。
分片导出工具会锁定原 worker 锁，拒绝正在运行的任务、状态计数不一致、重复实体及输出覆盖。

需要针对另一个已经停止的任务重新分片时，使用新的输出目录，例如：

```bash
.venv-pipeline/bin/python -B scripts/split_mkgw_pending_images.py \
  --source-job outputs/OTHER_STOPPED_JOB \
  --output-dir configs/OTHER_PARTITIONS \
  --first-size 3000 --expected-pending 5553
```

这里的两个启动脚本始终使用上表的固定名单；导出其他名单后，应明确指定对应名单和新任务名。

验证结果：277 项相关回归测试通过；两份真实名单均完成离线准备、输入校验和再次运行的自动恢复检查。
另行核对了交集为零、并集恰好等于 5,553 个 pending 实体、原任务文件指纹未改变。
验证记录：`outputs/runtime_checks/mkgw_two_machines_20261216/verification.json`。
