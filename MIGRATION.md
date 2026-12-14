# MMKGC 目录整理与迁移说明

迁移日期：2026-12-07。项目当前位置：`/mnt/data/LRJ/MMKGC`。

原 `Knowledge-Bridger-main` 中的 MMKGC 已整体移到这里，原父目录及其余工程保留，由用户自行处理。
同一文件系统内使用目录重命名完成主体迁移，模型、数据和实验结果保留原文件，没有重新下载。
`.git/`、未提交修改、未跟踪的新代码、`.env`、模型、所有数据集和历史输出均保留。

## 目录及依赖

| 目录或文件 | 用途及是否需要 |
| --- | --- |
| `mmkgc/` | 主程序；需要保留，包括 `ranking/prompts/*.txt`；参考图 `retrieval/` 已于 2026-12-12 移除 |
| `configs/` | 模型接口、生成流程、评分器和任务清单 |
| `scripts/` | 千问服务启动、图片与文本批处理、结果导出及评测 |
| `requirements.txt` | Python 依赖版本；不包含模型权重和数据 |
| `.env` | 本机接口凭据；已随项目保留 |
| `datasets/` | 全部现有数据，包含 MKG-W、MKG-Y、补全数据和特征，也保留 FB15k-237、IMDB 数据 |
| `Qwen/Qwen2-VL-7B-Instruct/` | 本地千问服务的模型和分词器 |
| `Qwen3-Reranker-4B/` | Stage 1 相关性排序模型 |
| `SDXL/stable-diffusion-xl-base-1.0/` | 图片生成模型；当前程序校验要求保留这个位置 |
| `SDXL/IP-Adapter/` | 历史参考图实验权重，当前流程已不再使用；保留本地资源 |
| `CLIP/`、`blip-itm-large-coco/` | 图片评分模型 |
| `Sentence-BERT/all-mpnet-base-v2/` | 文本评分及特征模型 |
| `models/bertscore/roberta-large/` | 可选 BERTScore 模型 |
| `outputs/` | 历史任务、候选、评分、日志、代码与配置快照，全部保留 |
| `tests/`、`docs/` | 测试、方法说明及实验记录 |
| `baselines/` | 独立基线工程和旧方法结果，主补全流程不直接导入这些工程 |
| `archive/` | 临时清单、旧配置、私有备份与项目笔记 |
| `migration/20261207/` | 迁移记录、路径修复前备份和检查结果；只用于本地审计 |

模型目录仍保留程序要求的布局，避免破坏 SDXL 和评分器的路径校验。
基线工程已从项目根目录集中到 `baselines/DHNS/`、`baselines/M-Hyper/`、
`baselines/SNAG/`、`baselines/NATIVE-main/`；原 `baselines/legacy_kb_mkgw_50/` 继续保留。
M-Hyper 评测脚本的默认入口相应更新。

论文移到 `docs/research/2604.28177.pdf`；临时 JSONL 清单移到 `archive/manifests/`；
旧 SD3.5 配置移到 `archive/unused-model-configs/SD3.5/`。

## 环境和入口

继续使用现有主环境 `/mnt/data/LRJ/envs/kb`。千问兼容环境仍位于 `.venv-qwen7b/`，
其解释器链接、`pyvenv.cfg`、激活脚本和命令入口已修正为当前路径。

在新终端中执行：

```bash
cd /mnt/data/LRJ/MMKGC
source scripts/env.sh
python -m mmkgc.run --help
```

启动脚本默认使用现有环境的完整路径，也支持原有的 `MMKGC_PYTHON`、
`QWEN_PYTHON`、`CONDA_ENV` 覆盖。

主要入口：

```bash
bash scripts/run_qwen7b.sh
bash scripts/run_mkgy_image_completion.sh --prepare-only
bash scripts/run_mkgy_text_completion.sh --prepare-only
```

`--prepare-only` 只准备任务和快照，不生成内容、不访问模型服务。
实际运行图片或文本补全需要先启动模型服务，并解决下面记录的环境版本差异。

## 已发现的现有运行限制

主环境当前 Transformers 为 `4.46.1`、Tokenizers 为 `0.20.1`。
`mmkgc/adapters/evidence_reranker.py` 明确要求 Transformers 至少 `4.51.0`；
项目 `requirements.txt` 固定主环境为 `4.51.3` / `0.21.4`。
千问兼容环境单独保留 `4.46.1` / `0.20.1`。
本次迁移只修正环境路径，没有更改现有环境的软件包。

Word、Excel 导出脚本还使用 `python-docx`、`openpyxl`，现有主环境未安装这两个可选包。
处理原始视频或音频时，代码还依赖 `ffmpeg` / `ffprobe`；普通图文任务不走这条路径。

部分旧测试仍依赖已经移除的 `both` 模式、旧 CLI 参数，以及原项目中就不存在的
`run_mkgw_image_test_{4,10,50}.sh`。这些问题与本次目录迁移分别记录。

37 个保存任务的输入路径已检查，仅对“迁移前哈希与原记录一致”的文件更新迁移后的
哈希，共 4134 项；原配置保存在迁移审计目录。
其中 3 个历史任务原本就缺少输入：两个旧 MKG-W 任务依赖已不存在的
`datasets/MKG-W bak/`，另一个旧 MKG-Y 文本任务依赖已不存在的 `entity_texts.tsv`。
这些任务的结果已保留，未用其他数据冒充原输入；具体清单见 `job_hash_updates.json`。

迁移当日，补全与参考图相关测试 124 项通过；两个实际入口的准备检查分别识别 519 个缺图实体
和 505 个缺文实体。模型文件与配置路径自检通过；280 个 Python 文件语法检查通过。
迁移时未执行模型生成或访问付费 API。参考图功能现已移除，上述测试数字仅记录迁移时的检查。

## 保留范围

本次迁移范围是完整 MMKGC 工程。旧父目录中的 `KGC/`、`KB_KGC/`、`src/`、COCO 数据、
旧工作树和其他文件没有迁入，也没有删除；它们属于其他工程或旧工程材料。
当前 MMKGC 主流程没有导入旧父目录的 `src/`、`KGC/` 或 `KB_KGC/`。

检查结论和数量见同目录的 `migration/20261207/validation_summary.json`。
