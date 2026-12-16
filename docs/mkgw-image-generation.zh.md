# MKG-W 图片补全（GPU 0 + GPU 1）

入口：`scripts/run_mkgw_image_generation.sh`。
默认读取 `datasets/MKG-W/image_alignment/missing_images.tsv` 的全量缺图名单，
当前为 5,699 个实体，每实体目标 3 张候选，共 17,097 张。
名单使用 `entity_qid` 与 `entity2id.txt` 核对，并核对当前图像覆盖；范围包含未在测试集出现的实体。

已将停止任务中的 5,553 个 pending 实体固定拆为 3,000 和 2,553 两份；
两台机器的独立启动、自动续跑和文件准备说明见 `docs/mkgw-two-machines.zh.md`。

在终端一启动已有千问服务，等待服务就绪：

```bash
cd /mnt/data/LRJ/MMKGC
QWEN_GPU=0 bash scripts/run_qwen7b.sh
```

在终端二启动补全，默认后台执行：

```bash
cd /mnt/data/LRJ/MMKGC
PIPELINE_GPU=1 bash scripts/run_mkgw_image_generation.sh
```

补全默认使用 `.venv-pipeline/bin/python`，该环境具有 Qwen3 所需的 Transformers 4.51.3。
千问继续使用 `run_qwen7b.sh` 配置的独立解释器，服务默认地址为 `http://127.0.0.1:12345/v1`。
自定义端口时，两侧分别设置 `QWEN_PORT`，或为补全侧设置 `QWEN_ENDPOINT`。

Qwen3-Reranker-4B 与 SDXL 在物理 GPU 1 上顺序运行，进程内统一映射为 `cuda:0`。
默认让两个模型常驻 GPU，减少阶段间的 CPU/GPU 权重搬运；显存不足时自动退回阶段切换策略。
新建任务时可加 `--offload-image-models` 主动按阶段将暂不使用的模型移到 CPU。
只运行 Stage 0–3，使用训练图谱和原始文本；候选未评分，不执行 Stage 4 或基于评分的 Reflect。

仅核对名单并准备代码、配置和输入指纹，不调用千问或加载 GPU 模型：

```bash
JOB_DIR="$PWD/outputs/mkgw_image_stage03_3img" \
  bash scripts/run_mkgw_image_generation.sh --prepare-only
```

启动已准备任务，或断点恢复并重试失败实体：

```bash
bash scripts/run_mkgw_image_generation.sh \
  --resume outputs/mkgw_image_stage03_3img --retry-failed
```

`--foreground` 可以前台执行并保存日志。`CANDIDATE_BUDGET=1` 可以调整新任务的每实体候选数。
恢复使用任务冻结的代码和配置，校验输入指纹及成功图片的 SHA256；已经成功的实体跳过，
`partial` 实体保留已生成图片并补齐空缺。原始数据集和图片索引不覆盖。

| 任务目录下路径 | 内容 |
| --- | --- |
| `entities/<QID>/generated_images/` | 候选 PNG、提示词、种子和生成参数 |
| `entities/<QID>/` | 各阶段结果、原始描述和模型调用 |
| `progress.json` | 实时进度、成功/失败/部分完成计数 |
| `completion_manifest.jsonl` | 逐实体结果和图片路径 |
| `launch.json` | 后台 PID 与日志路径 |
| `entity_timing.csv` / `timing_report.html` | 耗时与进度报告 |
| `config_snapshots/` / `code_snapshot/` | 恢复所用的脚本、模型配置与源码快照 |
