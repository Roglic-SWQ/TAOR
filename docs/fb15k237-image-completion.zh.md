# FB15k-237 图片补全（暂不评分）

原始缺图范围为 244 个实体，按 `entities.txt` 和 `image_alignment/missing_images.tsv`
交叉核对。每实体生成目标为 3 张 SDXL 候选，不改写源图像索引或源数据。

千问服务沿用物理 GPU 0、端口 12346；流水线默认使用物理 GPU 1。
Qwen3-Reranker 和 SDXL 都在该卡上运行，并在 Stage 1／Stage 3 之间顺序移入和移出显存，
避免两套模型同时驻留。补全进程使用 `outputs/_envs/fb15k-text` 的
Transformers 4.51.3 环境。Stage 4、图片质量评分、最佳图选择及评分后的 Reflect 关闭。

生成证据只用原始长描述和 `train.tsv`，不使用验证/测试关系；
前一轮尚未评分的生成文本仍单独保留，不作为已验证事实输入。
242 个目标有原始描述，European Union Member States 没有原始描述但有训练关系；
Infectious disease 两者皆无，预计记录为证据不足。

新建任务采用 `grounded_image_focus_v6` 提示词流程：每张候选依次生成视觉重点、场景描述和压缩后的 SDXL 提示词，
程序检查格式、事实引用、重点实现和重复度，只对最终提示词做一次语义审查。可修复问题最多触发一次压缩修订并复审；
重复提示词最多重写两次，仍重复则跳过该槽并记录缺口。实体总请求预算为候选数乘以 10，空缺槽可由已接受提示词的不同种子变体补图，
并单独标记。FB15k-237 实体仍串行处理。

FB15k-237 本轮使用 `stage1_identity_mode=semantic`：

1. 千问根据原文概括目标类型，并引用连续原文作为身份依据，支持词表外类型与原文明确的别名。
2. 程序核对原文引用、字符位置与目标绑定，不用固定类型词表或固定定义句式挡住生成。
3. 同一千问模型另发请求核查目标指代、实体类型、限定条件、相关实体误用和原文冲突；
   需要布尔检查、原文引句和非空说明。复核格式失败最多纠正一次。
4. 身份提取最多两轮、共享 Stage 1 的总时间预算；未确认身份不能进入依赖阶段。
   通过后锁定类型和目标，事实提取继续使用逐事实的原文支持核查。

2026-12-13 的身份协议修复使用 `compact_identity_json_v2`：核心响应缩减为
`status`、`identity_quote`、`type_phrase`，兼容旧模板包装。
大小写、连续空白及标点两侧空白差异映射回原文；无效可选 `related_mentions` 被过滤，
不会使有效身份失败。该版仍检查类型短语包含关系；随后按用户要求切换到 `compact_identity_json_v3`，
取消类型必须出现在原文或身份引句中的限制，允许有原文依据的同义表达和概括类型。
类型没有字面位置时，其字符范围保存为 `null`；目标绑定、真实原文摘录及独立语义复核继续检查。
上次 v4 的 7 个身份失败响应离线回放均通过新协议处理；该回放没有重跑语义复核或生图。
记录见 `outputs/runtime_checks/identity_protocol_20261213/replay_summary.json`。

同日补充 Stage 1 抽取恢复：确认后的身份资料由程序写入；格式恢复最多两层，
无法继续切分的片段单独记录为 `partial`，保留经核查的事实并继续其他片段。
总时限保持原设置，超时仍终止。上次 6 个抽取失败的首轮响应离线回放中，
5 个不再触发 profile 重述错误；Nantes 保留 3 条结构合格行，另 1 条带额外 `value` 的行仍需修复或隔离。
这是结构回放结果，尚未重新审核这些事实或运行生图。
记录见 `outputs/runtime_checks/source_recovery_20261213/replay_summary.json`。

在取消类型字面限制之前，使用新代码快照真实复测 v4 的 13 个 Stage 1 失败实体，任务为
`outputs/fb15k237_failed13_retest_noscore_20261213_v5`：10 个实体各生成 3 张，共 30 张；
Glycine、Nantes 仍因身份复核协议失败，French First Republic 因类型短语不在身份引句内失败。
原 7 个身份失败有 6 个完成，原 6 个抽取失败有 4 个完成、2 个提前阻断于身份复核。
5 个成功实体仍有 `partial` 文本抽取；共 34 条未完成有效审核的候选被隔离。
完整记录见[真实复测报告](../outputs/runtime_checks/source_recovery_20261213/live_retest_report.zh.md)。
本轮未执行 Stage 4 或图片评分。

模型语义核查仍可能出错，引用和哈希只能验证来源绑定，不代表语义一定正确。
这些属于生成前事实处理，不是对生成图片执行 Stage 4 评分。

2026-12-13 的实测中，A cappella、Carbohydrate、Yemen-US、Glycine、
Fox Searchlight Pictures 的身份提取与复核通过。
原始请求和响应保存在 `outputs/runtime_checks/probe_fb15_identity_20261213.json`。

准备并后台启动：

```bash
outputs/_envs/fb15k-text/bin/python -B scripts/complete_fb15k237_missing_images.py \
  --job-dir outputs/fb15k237_missing_images_3c_noscore_20261213_v3
PIPELINE_GPU=1 outputs/_envs/fb15k-text/bin/python -B scripts/complete_fb15k237_missing_images.py \
  --worker outputs/fb15k237_missing_images_3c_noscore_20261213_v3 --launch
```

同一启动命令可恢复中断任务；加 `--retry-failed` 重试失败实体，
已生成且哈希完整的实体跳过。旧 worker 须先退出。
代码、配置和数据输入通过 SHA256 固定。旧 v3 任务快照仍使用当时的 CPU Reranker 配置；
GPU Reranker 和 Stage 2 输入预算调整只作用于新建任务，恢复旧快照不会自动应用。

`progress.json` 保存实时进度，`launch.json` 记录日志路径，
`completion_manifest.jsonl` 记录逐实体状态与图像路径，
`entities/<规范化实体目录>/generated_images/` 保存候选 PNG 和生成参数。
实体入口还保留阶段结果、原描述及模型调用；候选均未评分，不指定最佳图。

## 2026-12-13 失败恢复调整

本日代码改动只对新准备、带新源码快照的任务生效。已运行任务和已准备任务使用各自冻结快照，
不会被工作区代码修改。

- 身份和原文事实复核使用短结果：模型选择程序编号的原文句子，程序负责还原原文引句并绑定偏移。
  对旧式检查列表，仅在字段无歧义且布尔结果齐全时归一化；缺字段和相互矛盾的结果继续失败，
  已通过的身份与事实不因后续条目的格式错误而重做。
- 图片语义审核把事实编号和原文证据编号分开。重复事实编号按集合语义去重；未知事实编号仍拒绝。
- 有已审核通过的提示词时，其他提示词的审核失败不会封死补图槽位；缺失候选使用通过审核提示词的新 SDXL 种子，并保留提示词来源与审核记录。
- 生成 1–2 张的实体保存为 `partial`，不会与协议失败或零图片混在一起。使用 `--retry-failed` 重试时，
  先核对已保存 PNG 哈希，再恢复 Stage 1/2，只生成缺失图片；旧尝试仍保留。
- 图片接口 HTTP 错误保存状态码、响应正文、请求 ID、步骤和 token 上限，便于区分服务端拒绝原因。

Stage 4 仍关闭；种子变体只表示同一已审核提示词的不同扩散采样，不代表新增事实或独立语义审核。
