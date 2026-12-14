# Stage 1：先确认目标身份，再抽取事实

更新日期：2026-12-13（北京时间）。

这次针对原始文本已经说明实体身份，模型仍按名字或关联人物重新猜测的问题修改 Stage 1。身份判断要能对应原文，目标名称由程序绑定；无法确认时停止该实体的后续流程。

## 实际流程

```text
原始文本与图谱目录
    ↓
独立提取身份原文和类型短语
    ↓
程序校验原文位置、目标定义和显式图谱类型冲突
    ↓
类型词归一化，固定目标 key / label / core_identity
    ↓
在固定身份下抽取事实；只修正不合格字段或事实
    ↓
合并后再次检查 → 事实排序 → 事实选择 → 参考检索 → 生成规划
```

身份提取失败时最多局部重试一次，与事实提取共用 Stage 1 的总时限，默认 180 秒。超过次数仍不能确认，抛出 `IdentityGroundingError`，阻止后续步骤。

## 身份依据与归一化

`source_bound_entity_identity_v1` 与语义模式 `source_bound_semantic_identity_v1`
现在共用 `compact_identity_json_v3` 输出协议。模型只需返回三个核心字段：

- `status`：`resolved`、`insufficient_evidence` 或 `conflict`。
- `identity_quote`：连续对应原文的身份描述；接受大小写及空白格式差异。
- `type_phrase`：根据原文含义概括的目标类型，允许同义表达或有依据的上位类型。

仅在身份不足或冲突时需要 `reason`。`related_mentions` 可省略；旧响应中的无效条目或目标自身提及
会被过滤，不再阻断核心身份。有效相关实体引用仍可保留。

请求不再在 `INPUT_JSON` 中嵌套输出模板，身份阶段采用专用系统提示词；
程序兼容单一 `response`、`result`、`response_template` 包装，包括旧日志中回显输入的包装形式。
含多个可能结果的歧义响应仍需修复。原始响应及规范化结果分别保存在调用日志中。

原文摘录匹配允许大小写、连续空白和标点两侧空白差异，保存的摘录及其字符位置取自原始文本。
2026-12-13 按用户要求取消类型短语必须出现在原文或选定身份引句中的限制。
例如，描述大学的原文可以支持概括类型 `organization`，无需原文出现这个单词。
语义模式通过独立身份复核判断概括类型是否受原文支持；身份引句与复核摘录仍须对应真实原文。
类型短语在引句中存在时继续保留原文字词及其位置；不存在时保留模型给出的概括类型，
`type_char_start`、`type_char_end` 保存为 `null`，保存和恢复时不要求虚构字词位置。
格式或依据错误最多重试一次，反馈指出具体失败字段。

身份抽取最多输出 512 tokens，语义复核最多 768 tokens，共享原有 Stage 1 总时限。
沿用源文通道的无约束解码配置，避免重新引入本地语法解码卡住的问题；
本次通过精简协议和确定性解析减少无效重试。

程序计算身份摘录的字符位置，保存来源 ID；仅为存在实际字词位置的类型短语保存类型字符范围。
旧定义语法模式继续核对开头定义的归一化类型，允许 `university` → `organization`、`actor` → `person`
等已有类型映射，不再要求模型类型短语是原文子串。目标定义、关联实体和显式类型矛盾检查继续执行。

| 原文 | 类型归一化 | 目标绑定 |
| --- | --- | --- |
| `1931 film by Milton Rosmer` | `film` | P.C. Josser，不能替换成导演 |
| `2010 single by Jamie Foxx` | `song` | Living Better Now，不能替换成歌手 |
| `village in New Ireland Province, Papua New Guinea` | `village` | King, Papua New Guinea，不能按名字解释成国王 |
| `American film actor` | `person` | 识别复合类型词，不能只命中 `film` |
| `national association football team` | `organization` | 球队，不能替换成关联人物 |

这里的映射只是类型词归一化，不决定画面方案。它不要求电影必须使用剧照，也不要求组织必须使用集体活动。

用于独立检查的定义语法目前覆盖英文短描述和以完整目标名称开头的明确界定句。不能解析的句式、未覆盖的类型词、只有名称而没有身份描述、被否定或相互矛盾的定义，都应记录不足或冲突。这是保守的接纳边界，可能使一些本来能判断的实体暂时停止，不能声称已经实现通用实体识别。

图谱只使用目标作为主语的显式类型断言检查矛盾，例如 `instance of`、`type`。入边中的演员、导演、创作者，以及国家、隶属关系等，不会被当作目标的类型。原文与可识别的显式类型冲突时保留冲突，不自动选一方覆盖另一方。

## 后续步骤如何保持身份

目标 `entity_key` 和 `label` 来自输入记录，`core_identity` 固定为目标 label。身份原文另存，避免将关联实体名称写进 `core_identity`。

事实提取与局部修复请求都携带 `identity_lock`。身份已经确认时，程序直接从锁定结果写入
`entity_profile`，抽取模型不再重复生成类型和核心名称；旧响应附带的 profile 也使用锁定值覆盖。
这样不会因 `an organic compound` 与 `organic compound` 的表达差异反复请求修复。
给作品添加人物职业等明确矛盾仍按三元组单独拒绝并修复，其他合格事实保留。
作品被误写成 `acted in` 的主语也会被拒绝；真正的演员指向作品的入边保留原方向。

身份规则不构成所有三元组的完整语义蕴含检查。同日新增的[原文支持审核](stage1-source-fact-validation.zh.md)
在事实合并前分别检查主语、关系、宾语及限定，但语义判断仍依赖模型；Stage 3 再次使用关联人物替代目标仍需独立处理。

身份原文继续传给事实相关性排序、Stage 2、参考检索及 Stage 3 的 `identity_context.source_identity`。这些信息用于消歧，不自动构成外观依据。

## 输出、失败与恢复

新增的 `identity_grounding` 保存在知识建模结果及 `1_knowledge_modeling.json` 中；模型请求日志使用 `stage1_identity` 记录首次提取和局部重试。

身份确认失败的 `failures.json` 同时保留：

- 身份不足或冲突的原因及校验错误。
- 实际模型请求和响应。
- 原始证据目录、图谱事实和保守的知识建模结果。

管线准备、生成、直接参考检索和保存后恢复均检查身份合约。恢复时重新核对原文摘录、字符位置、目标绑定及当前 profile，不能只信任 `status=resolved`。

旧结果没有该合约，继续兼容读取。要验证新机制，必须重新执行 Stage 1；只恢复旧 Stage 3 图片不能证明本次修改生效。

## 启用范围与验证口径

当前 Qwen 主线的单一原始文本提取分支默认启用，包括本次 MKG-Y 缺图任务。其他多模态提取分支未在这次改动中统一迁移。自定义 `StrictJsonStagePlanner` 可同时设置 `source_bound_text_extraction=True` 和 `source_bound_identity=True` 使用新流程。

回归测试见 `tests/test_entity_identity_grounding.py`，覆盖原来三个误判案例、关联实体混淆、复合类型词、否定与冲突、片段伪造、局部修复、长文本分批、依赖阻断、输出保存和恢复校验。

自动化回归使用模拟模型响应验证程序行为，包含概括类型、引句外类型、空类型拒绝、负向语义复核、保存恢复和旧证据兼容。
本次 231 项相关测试通过，上一轮 10 个成功实体通过标准保存结果恢复校验。
French First Republic 的两条旧身份响应通过新协议解析，但未重跑独立语义复核。
验证记录见 `outputs/runtime_checks/semantic_type_policy_20261213/`。
此次取消字面类型限制没有重新调用真实 Qwen 或 SDXL，也没有运行图片评分。
此前 13 个历史失败实体的真实复测见[记录](../outputs/runtime_checks/source_recovery_20261213/live_retest_report.zh.md)，
该轮运行早于本次类型规则调整。

2026-12-09 的集中回归覆盖身份、Stage 1 抽取与修复、事实排序、参考检索、生成规划、保存和恢复等 16 个测试文件，共 356 项通过；`git diff --check` 通过。

同轮较早的全量检查为 2198 项通过、148 项失败、4 项错误，包含旧接口预期、缺失的 MKG-W 启动脚本等问题，全仓库测试尚未通过。相关检查通过不能替代全量通过。

原始测试记录：[集中回归](../outputs/runtime_checks/stage1_identity_20261209/targeted-pytest.xml)、[全量检查](../outputs/runtime_checks/stage1_identity_20261209/pytest.xml)。

后续真实验证：同日 23:44–23:45 使用已启动的千问 7B 复测原 17 个实体，13 个身份通过且目标保持，
4 个在身份阶段被阻断，包含原 King 案例。辅助摘录、类型词粒度和定义语法仍会造成阻断，
详见[真实复测报告](evaluation/2026-12-09-stage1-live-retest.zh.md)。
