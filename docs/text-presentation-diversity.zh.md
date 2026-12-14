# 文本候选生成与判重

适用 Stage 2 `shared_fact_selection_v1` 的首次文本生成。候选共享同一组选中事实和验证目标。需要三条时使用 `candidate_budget=3`。

## 默认流程

1. 先完成全部候选的独立首轮采样，不发送之前候选的正文，也不要求先生成写作计划。
2. 正文输入仅保留实体名称与类型、完整选中事实及限定条件、简短写作要求。原始证据、路径、计划目录和判重诊断不进入正文提示；完整生成上下文保存在 `model_calls.jsonl` 的 `generation_context_audit`。
3. 首轮结束后比较实际正文。统一 Unicode、大小写、空白、标点及候选编号后完全相同，或整段原文仅加删明确的通用套话，才硬拒绝。命中后只发送一篇重复稿和简短重写要求，每候选最多额外重写两次。
4. 同义替换、句子或名单调序、拆句合句、共有姓名/日期/事实短句均可进入 Stage 4。完整旧稿加上新的具体事实也进入事实评分，防止补全 `playsFor` 等关系时被误删。新增内容是否有依据仍由 Stage 4 检查。
5. 词序相似度、词汇重合、连续四词覆盖率、较短文本包含率及英文结构启发式只记录为辅助信号；姓名和数字的比较权重仍为 0.15，不改变保存的正文。模型复核工具保留供诊断使用，默认流程不调用，复核结论不能把共有短句升级为硬拒绝。
6. 事实不足或有界重写后仍只有一两条，保存实际数量并记录 `diversity_shortfall`；不会复制文本填满预算。

## 事实修复

Stage 4 发现可修复问题后，正文生成仅接收原文、具体增删改任务和同一组选中事实。修复若忽略格式后仍原样返回，记录 `repair_status=unchanged`，不加入新候选、不再次评分、不写入成功修复缓存。改变后的文本仍接受语义事实核验，只有原问题确实解决且保留已有正确事实时，才有资格替换原稿；出现目标词不代表修复成功。

图片观察保留 `observation_scope`，衣着、发型、姿态等仅描述所提供图片中的情况。三元组按原始 subject/relation/object 理解，direction 仅表示目标实体的位置，不能借此反转关系。本文生成改动不擅自纠正上游知识图谱的语义或关系命名。

## 参数和兼容

`configs/qwen7b-mainline.yaml` 默认 `text_use_plan: false`，`text_temperature: 0.5`，`text_top_p: 0.9`。可显式启用 `text_use_plan: true` 对照旧的可选规划流程；写作计划仍只是建议，不要求正文以计划主语逐字开头。Stage 1/2 和图片生成参数独立保留。

每个请求记录 temperature、top_p、seed 和模型返回的 usage。不同 seed 不保证服务端有效采样；需要用实际正文和参数对照验证。独立模式每候选最多三次正文请求；兼容规划模式受全实体 `6 × 候选数` 次请求上限约束。

策略版本：`grounded_text_presentation_v5`、`grounded_text_duplicates_v2`、`entity_semantics_text_v10`。Stage 3 的 `text_presentation_search` 保存模式、接受数量、shortfall、请求数及规划/正文/复核分项。`text_duplicate_check.comparisons` 保留指标、辅助相似度标记、结构与复用片段，便于审查；这些指标不是事实正确性的证明。

## 隔离对照

使用 `scripts/compare_text_generation.py --job <旧任务目录> --output <新的实验目录> --judge` 重放保存的选中事实。可加 `--extra-prepared <checkpoint.json>` 扩充事实丰富样本，`--sampling-control` 对前两个实体追加 temperature=0.7 的采样对照。脚本保存正文、请求、usage、历史指标和逐事实 Judge 结果；每个实体先落盘正文再评分，不修改旧任务。

已有任务的 `code_snapshot` 和配置快照不会自动升级。新建任务才默认使用当前代码；恢复旧任务仍使用原快照。
