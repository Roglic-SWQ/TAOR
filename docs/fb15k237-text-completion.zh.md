# FB15k-237 单卡文本补全（暂不评分）

读取原始 `entities.txt`、实体名称、长描述、完整 Freebase 关系路径、训练三元组和对齐原图。
只处理实体清单中缺少非空长描述的实体；当前为 26 个，其中 24 个有原图。
图谱默认只读 `train.tsv`，不将 `dev.tsv` 或 `test.tsv` 作为补全事实。

本地 Qwen2-VL-7B 服务使用物理 GPU 0；Qwen3-Reranker 使用物理 GPU 1，
补全进程默认将流水线 GPU 1 映射为 `cuda:0`。
Stage 4、Judge、Sentence-BERT 以及依赖评分反馈的 Reflection 均不运行。
每实体默认生成 3 条候选，分别保留，不指定最佳稿，不覆盖原始文本。
事实不足、候选不足和请求失败分别记录，生成成功不代表通过事实评分。

千问服务使用其兼容环境，默认端口 12346：

```bash
QWEN_GPU=0 QWEN_PORT=12346 QWEN_MAX_NUM_SEQS=1 bash scripts/run_qwen7b.sh
```

补全进程需要 Transformers 4.51.3、Tokenizers 0.21.4，不能使用千问服务的 4.46.1 环境。
本次任务的独立环境位于 `outputs/_envs/fb15k-text`，继承 `kb` 的其余依赖。
准备任务后，输入、原图、代码和配置均通过 SHA256 固定：

```bash
outputs/_envs/fb15k-text/bin/python -B scripts/complete_fb15k237_missing_texts.py \
  --job-dir outputs/fb15k237_missing_text_3c_noscore_20261212
outputs/_envs/fb15k-text/bin/python -B scripts/complete_fb15k237_missing_texts.py \
  --job-dir outputs/fb15k237_missing_text_3c_noscore_20261212 --launch
```

`--launch` 在后台运行冻结代码；已生成足够候选的实体跳过，失败实体可以恢复。
再次运行同一条 `--launch` 命令即可恢复，须先确认旧进程已退出。
通过 `PIPELINE_GPU` 可选择 Reranker 使用的物理 GPU；默认值为 `1`，与千问服务卡分开。
冻结在 CPU 配置下的旧任务仍按旧配置恢复。

结果保存在任务目录：`candidates.tsv` 为候选文本，`progress.json` 为进度，
`worker.log` 为日志，`checkpoints/` 为事实准备和失败诊断，
`attempts/*/entities/` 为各实体阶段文件、候选和模型调用。
所有候选标记 `scoring_status=not_evaluated`，原始数据集不改写。

注意：`/m/03tp4`（Infectious disease）当前没有训练关系、原图或已有长描述。
若没有其他可信证据，应保留证据不足状态，不能将模型常识冒充训练图谱事实。
