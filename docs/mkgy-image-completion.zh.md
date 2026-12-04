# MKG-Y 缺图实体补全

当前数据共 15,000 个实体，`image_alignment/missing_images.tsv` 的原始缺图名单包含
519 个实体；通过项目数据加载器检查，当前缺图实体与该名单一致。
这是全数据集范围，不能只取 `test.txt` 的 146 个缺图实体。

只生成图片时，使用专用入口：

```bash
bash scripts/run_mkgy_image_generation.sh
```

它只运行 Stage 0–3，每实体目标 3 张、共 1,557 张候选图；使用本地千问、
Qwen3-Reranker 和 SDXL。无需配置 Judge，不加载 CLIP / BLIP 评分器，
也不选最佳图或执行基于评分的 Reflect。Stage 1 的证据相关性 Reranker 仍属于生成流程。
千问服务须先在另一个终端通过 `bash scripts/run_qwen7b.sh` 启动。
任务默认名为 `mkgy_image_stage03_519_3img_<北京时间>`；代码和配置随任务保存。

支持仅准备、前台运行以及断点恢复：

```bash
bash scripts/run_mkgy_image_generation.sh --prepare-only
bash scripts/run_mkgy_image_generation.sh --foreground
bash scripts/run_mkgy_image_generation.sh --resume outputs/<生成任务名> --retry-failed
```

候选图保存在 `entities/<实体目录名>/generated_images/image_001.png` 至 `image_003.png`，
事实、提示词、种子和调用记录一并保留。`generation_checkpoint.json` 保存图片路径和 SHA256；
恢复时跳过已完成且图片指纹正确的实体，损坏图片会重新生成。
出图不足 3 张记为失败，可通过 `--retry-failed` 重试。
`progress.json` 中 `generated_entities`、`generated_image_count` 显示生成进度；
`stage4_deferred` 为 `true`。阶段 4 的 JSON 仅是 `not_evaluated` 占位记录，
不包含实际评分，不创建最佳图目录。
仅生成入口要求恢复同类生成任务；此前带评分任务的代码快照保持原样，请新建生成任务。

以下说明为包含 Stage 4 的完整评分入口。

每个实体先生成 3 张候选（目标共 1,557 张初始图片），再执行项目 Stage 4，
按 CLIP 20% + BLIP 30% + GPT Judge 50% 及事实一致性约束评分，选出通过门槛的最佳图。
Stage 0–2 使用训练集图谱和已有文本，Qwen2-VL、Qwen3-Reranker 和 SDXL 沿用项目实现。
流程保留项目的有界 Reflect；触发修复时会额外生成修复图并再次评分，最终图片数可能超过 3 张。
提示词多样性不足时，项目使用已接受提示词的不同随机种子补足初始候选，并明确记录来源。

先在独立终端启动本地千问服务，默认使用物理 GPU 0：

```bash
cd /mnt/data/LRJ/Knowledge-Bridger-main/MMKGC
bash scripts/run_qwen7b.sh
```

确认 `.env` 已配置项目 Judge 所需的接口和密钥，然后在另一个终端启动。
补全进程默认使用物理 GPU 1（进程内统一映射为 `cuda:0`）：

```bash
bash scripts/run_mkgy_image_completion.sh
```

默认激活 conda `kb` 并后台运行；可用 `--foreground` 前台运行，
或用 `MMKGC_PYTHON=/path/to/python` 指定解释器。脚本会打印实际任务目录和日志路径。

仅准备名单、配置和代码快照，不访问模型服务：

```bash
JOB_DIR="$PWD/outputs/mkgy_missing_image_519_3img" \
  bash scripts/run_mkgy_image_completion.sh --prepare-only
```

准备后启动，或中断后恢复并重试失败实体：

```bash
bash scripts/run_mkgy_image_completion.sh \
  --resume outputs/mkgy_missing_image_519_3img --retry-failed
```

恢复使用任务保存的代码和配置；核对输入指纹，跳过已有且 SHA256 正确的成功最佳图。
失败实体会重新执行该实体流程；没有合格图片或初始出图不足 3 张不会记为补全成功。
原始图片与索引不会被覆盖，所有生成图片单独保存：

| 路径（相对于任务目录） | 内容 |
| --- | --- |
| `entity_manifest.json` | 519 个实体、整数 ID、原始名称、训练集度数 |
| `entities/<实体目录名>/generated_images/` | 全部候选、可能的修复图及参数 |
| `entities/<实体目录名>/4_kg_aware_candidate_consistency_ranking.json` | 各候选评分和门槛结果 |
| `completed_images/<实体目录名>/image.png` | 每实体一张通过门槛的最佳图 |
| `completed_images/<实体目录名>/metadata.json` | 最佳候选 ID、SHA256 和来源 |
| `completion_manifest.jsonl` | 原始实体名称到结果、阶段目录的映射 |
| `progress.json` / `entity_timing.csv` / `failures.json` | 进度、耗时及失败原因 |
| `attempts/` / `config_snapshots/` / `code_snapshot/` | 历次尝试、配置与代码快照 |

实体目录名使用项目 `RunWriter` 的文件名规范化规则；原始名称始终保存在名单和元数据中。
后台日志路径记录在 `launch.json`；前台日志保存在任务目录的 `worker.log`。
