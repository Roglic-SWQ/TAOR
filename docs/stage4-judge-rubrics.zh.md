# Stage 4 四维 Judge 与定向修复

## 2026-11-19：X 接替旧 F 的总分上限作用

当前图片请求仍为 `image_observation_judge_v5`，四项评分为 E/X/C/U，严格 V 已删除。
排序版本更新为 `stage4_observation_fusion_v12`，聚合版本为
`semantic_mean_with_entity_expression_caps_v3`。

恢复旧四维 Judge 的聚合结构，只将 F 替换为新的事实表达一致性 X：

```text
Judge = min((E + C + U) / 12, E / 4, X / 4)
图片候选分 = min(0.20 × CLIP + 0.30 × BLIP + 0.50 × Judge, E / 4, X / 4)
```

X 不进入均值，也不按 X=4 给额外奖励；它控制事实表达所允许的总分上限。
可读图像的 X 必须是 0～4：X=0 令 Judge 与最终候选分为 0，X=1 上限为 0.25，
X=2 上限为 0.50，X=3 上限为 0.75，X=4 不额外限制。其他维度仍可使实际分更低。
X=0 包含没有事实表达的情形，不能据此声称存在确认矛盾，也不会单独生成事实修复任务。
E=0 的主体错误淘汰规则保留。

事实表达的分档、图像和来源证据、逐事实检查、Reflection 及文本评分保持原规则。
新任务或显式以当前代码重评才使用本聚合；历史快照和结果不回写。
该方案强化事实表达不足的惩罚，尚未经过人工偏好或下游效果校准。

## 历史记录：2026-11-19 图片只保留事实表达评分 X

该阶段图片协议为 `image_observation_judge_v5`，排序版本为
`stage4_observation_fusion_v11`。图片只有 E/X/C/U 四个数值评分，不再请求、生成或保存
严格事实核验分 V，也不再校验 V 的适用性或使用 V/4 限制总分。文本 Judge 保留原 E/F/C/U。

图片 Judge 分为 `min((E + X + C + U) / 16, E / 4)`。CLIP/BLIP/Judge 的
20/30/50 融合保留，融合后只应用实体 E/4 上限；E=0 仍按主体错误淘汰。
X 仍由模型给出 0～4，部分表达可以得分，有支持且没有矛盾也不强制为 4。
只在实际像素不可读取时允许四项为 null，并记录评估不可用。

逐事实 `observation.fact_checks`、`fact_verification` 和 `fact_expression_checks` 继续保留，
用于审阅、X 的证据绑定及 Reflection。它们没有第二个总事实分：
直接支持项须有表达，确认矛盾须在对应表达项中标为 conflicting；
确认事实矛盾、额外冲突或未解决的冲突修复项禁止 X=4，其他 0～3 分由模型按表达程度和错误严重度判断。
缺少表达、低 X 或身份未确认本身不生成事实矛盾或修复任务。

新产物只在 `rubric_scores` 中保存 E/X/C/U，以及 `fact_expression_resolution` 的 X 原值、理由、
像素引用和 confirmed_conflict；不再输出 `strict_fact_verification` 或 `fact_score_resolution`。
评分语义为 `image_fact_expression_rubrics_v2`，聚合版本为
`image_fact_expression_mean_with_entity_cap_v2`，提示词在 `image_judge_observations_v5.txt`。

新建任务或显式使用当前代码重评才生效；已有冻结任务、旧代码快照和历史结果不回写。
去掉 V 上限后，已确认矛盾通过 X 和原有事实修复流程影响结果，不再单独压低总分上限。
这仍是未经人工偏好或下游效果校准的评分方案。

## 历史记录：2026-11-19 图片事实表达一致性与严格核验分开

上一版生产图片协议为 `image_observation_judge_v4`，排序版本为
`stage4_observation_fusion_v10`。图片的四维排序分为 E（实体语义）、X（事实表达一致性）、
C（视觉语义覆盖）、U（可用性）；文本评分与融合保持原规则。

旧图片 F 主要作为已确认矛盾的上限，没有直接核验断言时为 null，有支持且无矛盾时必须为 4。
新 X 评价实际画面怎样表达有来源的属性和关系，允许部分表达获得分数；它不认证历史事实或真实人脸。
模型对可读图像必须直接返回 X=0～4，代码不从 null、支持数量或 confidence 补算分数：

| X | 事实表达一致性 |
| --- | --- |
| 0 | 没有可辨认的来源事实表达，或核心事实表达根本不相容；理由须区分两者 |
| 1 | 只有泛化相容线索或很弱／模糊的片段 |
| 2 | 已表达具体事实的一部分，但重要属性、归属或关系仍不完整／失真 |
| 3 | 大部分有意义的可见事实表达清楚、具体，只有局部不准确／歧义 |
| 4 | 具体事实内容及所需属性、参与者、关系表达清楚一致，无确认冲突 |

E 仍评价目标是否被正确保留，C 评价有用信息的广度，X 评价具体事实表达的忠实程度。
仅有身份名称／泛化类别时 X 至多为 1；2～4 要有身份以外的来源属性或关系表达。
历史日期、署名、行政归属等如果只用于理解实体，可标记 background_only，不强迫写成标牌或道具。
全为 background_only/not_expressed 时，模型给 X=0 并引用真实画面说明缺少事实表达；这不生成事实矛盾。
背景关系数量不进入分母，不以支持比例或模型置信度生成 X。不能为获得非空分数把通用肖像认证为具体人物。

模型新增 `fact_expression_checks`，与原 check_id 一一对应，状态为 expressed、partially_expressed、
not_expressed、conflicting、background_only。表达／部分表达引用实际观察及该事实的来源；
conflicting 必须与同一严格核验项的 contradicted 一致。严格支持不可藏成未表达，严格矛盾不能隐藏。
复合事实需说明各组成部分，部分队服颜色正确不能支持整套图案与配色。

传输对象仍单列 `scores.verified_fact_consistency`（严格核验 V），保留 v3 的适用性、数值、
检查范围与引用校验；V=null 与 X 的数字可以同时存在。输出中为避免混淆：

- `judge_rubrics.rubric_scores.fact_expression_consistency` 保存 X，替换四维表中的旧 F 字段。
- `judge_rubrics.strict_fact_verification` 保存严格分数、适用性、检查 ID 和 confirmed_conflict。
- `fact_score_resolution` 继续记录严格 V 的模型原值；`fact_expression_resolution` 单独记录 X 原值。
- `fact_expression_checks` 与原 `fact_verification`/`observation.fact_checks` 分开保存；部分表达不会自动改成严格 supported。

图片 Judge 总分改为 `(E + X + C + U) / 16`，仍受 E/4 和非 null 的严格 V/4 上限约束。
图片 CLIP/BLIP/Judge 的 20/30/50 融合不变，候选融合后的上限继续生效。
低 X 或 V=null 不单独触发事实修复／删除任务，原有有证据的事实观察仍用于 Reflection。
这组等权四维聚合是未校准初始规则，不代表已证明更符合人工偏好。

生产 factory 显式启用 `use_image_fact_expression=True`；独立适配器和公开旧协议工具默认仍走 v3，
便于历史回放。新协议的实现与提示词分别在 `image_fact_expression.py` 和
`prompts/image_judge_observations_v4.txt`。旧快照和历史评分不回写。
只有图片无法读取时 X=null，整个图片评估记录为 judge_unavailable，不当作有效低分。
引用与声明的程序校验不能证明观察正确，仍需用原图复核 OCR、复合属性和主体归属。

本节 v4/v10 及下文 v3/v9 的图片说明均为历史记录；当前图片语义与聚合以顶部 v5/v11 为准。

主流程由 `mmkgc/ranking/factory.py` 启用四维评分，继续使用现有 Judge 配置和 API。文本使用下述断言范围核查；图片使用观察引用协议，并转换为原四维产物供排序与 Reflect 使用。

2026-11-10 当前 `configs/openai-gpt4o-mini-judge.yaml` 已按运行配置切换为 `gpt-6-luna`；文件名和部分内部类名仍沿用旧名称。该接口在复杂严格 JSON Schema 请求中返回空正文，使用 `inference.structured_response_format: json_object` 可取得完整评分响应。两种模式均在提示词中提供相同评分协议，并执行本地完整校验和有限纠错；默认传输模式仍为 `json_schema`，不会按模型名隐式选择。本文下面的 GPT-4o mini 描述对应原评分协议的职责分工，当前配置的 Judge 接替同样职责。

| 维度 | 文本 | 图片 |
| --- | --- | --- |
| 实体语义 | entity_semantics | entity_semantics |
| 可核验事实一致性 | verified_fact_consistency | verified_fact_consistency |
| 语义覆盖 | semantic_coverage | visual_semantic_coverage |
| 表达可用性 | textual_usability | visual_usability |

提示词保存在 `mmkgc/ranking/prompts/`。图片判断必须收到真实图片；生成 prompt、预期描述和文件名不能充当像素证据。没有参考图时，语义相符不代表已核验具体实体的真实外观。

## 2026-11-17：文本断言的参与者与作用范围

2026-11-18 的文本 Reflection 更新将高置信、可直接核查的范围错配转换为 `correct_scope` 编辑，
保留原文片段、完整事实参与者和原始图片范围。范围错配仍不是事实矛盾，也不会把全部未核实新增内容
自动变成删除任务。修复稿的 `REPAIR_TARGETS` 通过 `scope:<原检查ID>` 单独核查旧错误归属是否已改正；
仅添加一条正确关系、却保留旧归属，不能算解决。逐事实核查、四维评分和融合公式保持原规则。
文本当前使用 `targeted_text_reflection_v5`，最多两轮局部修复，无法唯一定位编辑范围时才完整重写；
图片生成、图片 Judge 和图片 Reflection 路由保持不变。

文本修复复评新增 `text_repair_comparison_v1`：同来源、原有支持片段仍存在却被降级时，
每实体最多触发一次两稿对照。请求保留完整实际正文、来源事实和必要限定条件，隐藏旧判定与旧分数；
模型分别返回两稿完整事实检查、四维分数，以及争议项是否含义相同、上下文改变或无法确认。
两稿均按原完整协议验证后同步更新，Sentence-BERT 沿用该稿原值，重新计算原有 30/70 融合与 E/F 上限。
旧判错误允许纠正两稿，禁止把原分数视为不可更改的标准答案。上下文变化须引用实际变化片段，
无法确认、验证失败或超时均记 `review_incomplete`，不自动继承旧支持，也不记为确定的事实丢失。
对照原始请求、响应和修改前两稿判断保存于 `text_repair_comparison` 日志，原普通评分记录不覆盖。

文本 Judge 的 `text_assertion_scope_judge_v2` 在同一次评分请求中逐条引用正文并核查关系。
`CHECK_TARGETS` 保留 `assertion_scope`、`observation_scope` 和 `image_observation`，包括实际画面对象、
原始图片 ID 和 `target_match`。历史候选缺少这些字段时，仅从自身选中事实中补回，不能从其他候选或外部知识推断身份。

每个 `fact_checks` 增加 `assertion`，包含正文连续原文 `quote`、实际主语/宾语的原文和指代角色、
关系、`scope`、`original_image_refs`，以及模型判断的 `participants_match`、`scope_match`。
正文确实没有相应断言时可返回 `null`，不能将预期事实直接当成正文。
参与者文本须出现在对应引文中，允许大小写、引号和标点归一化，保留词语及词序；指代角色区分目标实体、配图、画面人物、其他对象与未知对象。
程序检查引文存在、引用合法和模型判断前后一致，不用词面匹配替代语义判断。
主被动句均按实际含义核查，不要求表面主宾位置固定。文本一致性评分以已提供的图片观察为证据，不因未附原图像素而把匹配的描述降为无法核验。

`supported` 必须对应参与者和作用范围均匹配；图片观察须指向自己的原图，未确认身份的人物不能被写成目标本人。
“Carey Wilson 创作 Empty Hands”不能核验“Carey Wilson 创作了配图”：原关系记为缺失，
配图创作归属另记为未核实新增内容。范围不同本身不证明矛盾；只有同一事实的明确否定、方向倒置等
有证据支持的冲突才进入事实错误评分。误把配图形式写成作品类型影响实体语义与覆盖，
不能仅因正文出现 image、poster 或 collage 就判错；目标本身有证据支持为图片的情形仍然允许。

文本格式、引文或绑定不一致最多追加一次协议纠错，首轮与纠正共两次；失败记录为 Judge 评估失败，
不伪装为候选事实错误。网络错误重试及图片 Judge 预算保持原设置。
分数和 null 仍由模型返回，聚合公式、融合权重和已确认矛盾的处理不变。
2026-11-17 的格式容错更新使用 `text_assertion_scope_judge_v3`：引文先精确匹配，
再尝试大小写、连续空白、全角 ASCII 和引号样式的唯一连续匹配，恢复正文原文后才进入
参与者和作用范围校验。不会删除标点、忽略词序、替换数字/否定词或允许语义改写。
无法匹配或归一化后出现多个位置仍需协议纠错。候选正文、Judge 分数和事实判断不由归一化改写。
`judge_rubrics` 保存 `text_assertion_protocol`、`assertion_bindings`、`assertion_validation`、
`assertion_quote_normalizations`（原引文、恢复引文、原文起止位置及匹配方法）；
绑定同时保存在 `observation.fact_checks[*].assertion`，供审阅与定向修复核对。
文本评分缓存策略更新为 `text_judge_scope_cache_v3`，旧评分不会绕过新提示和校验。
历史产物不回写，冻结任务仍需新建任务或显式用当前代码重评才生效。

2026-11-18 的文本效率更新使用 `compact_text_judge_v2`：引文只返回一次，理由/建议最多 180 字符，
核查模式从输入绑定，参与者、关系、限定、作用范围和原图 ID 的校验保留。可解析的语义错误仅请求
相关核查行和短四维评分，保留其余结构并重新执行完整本地验证；不完整 JSON 不作语义补造。
修复稿通过 `context_checked_text_delta_v1` 复用同来源且上下文保留的高置信支持项，须经 Judge 阅读
完整新正文后逐项明确确认。前文/原句改变则重新核查，后文改变语义也必须返回新判断；未确认项不继承。
正文和全部来源哈希不匹配、历史协议无签名、旧评分失败时回退完整核查。四维短分数、全局新增/冲突
仍重新判断，保留原融合公式。两稿对照复核仍是条件触发的独立请求，不计入单稿校验纠正次数。
缓存策略为 `text_judge_scope_cache_v5`。当前配置继续使用已验证可用的 `json_object`；复杂严格 Schema
曾返回空正文，不能仅为启用严格模式而接受空响应。支持严格 Schema 的服务仍可显式配置 `json_schema`。

## 2026-11-16：文本只融合 Sentence-BERT 和 Judge

当前评分版本为 `stage4_observation_fusion_v9`。文本候选总分改为
`0.30 × Sentence-BERT + 0.70 × Judge`，再应用既有 E/F 上限和实体拒绝规则。
这组初始权重让 Judge 承担主要质量判断，Sentence-BERT 辅助衡量语义相似度，
不是将旧权重归一化，也尚未经过人工偏好或下游效果校准。

新文本排序不再调用 `extract_text_graph`，不计算或输出 `structured_kg_alignment`，
每个通过初始筛选的文本减少一次正常的图抽取请求；四维 Judge 的协议纠错、逐事实
`observation.fact_checks`、证据来源和 Reflection 保持原流程。Sentence-BERT 继续
使用共享事实构建的参照文本，Judge 继续读取目标事实与允许证据。未启用或失败的可选
评分器不以另一项分数冒充，缺失项按零贡献处理；默认必需评分器仍按原有失败规则处理。

图片融合保持 `0.20 × CLIP + 0.30 × BLIP + 0.50 × Judge`，图片 v3 事实适用性
协议不变。历史运行和冻结代码快照不回写，旧图抽取及图相似度工具仍保留以读取和验证
历史格式。需要新分数时使用当前代码重新评分。

## 2026-11-16：LLM 决定 F 适用性与 null（当前协议）

图片响应协议为 `image_observation_judge_v3`，该改动当时的排序版本为 `stage4_observation_fusion_v8`。模型在同一次评分请求中直接判断事实一致性是否可评估，并返回 `null` 或整数 0～4。代码校验格式、引用和模型自己的声明是否一致，保留通过校验的分数和理由，不再把模型给出的数字自动改成 `null`。该图片协议改动保持了当时的文本协议、融合公式和 Reflection 触发条件；当前文本融合见上方 v9 说明。

`scores.verified_fact_consistency` 包含以下字段：

```json
{
  "applicability": "unassessable",
  "score": null,
  "assessed_check_ids": [],
  "reason": "当前画面不足以核验这些事实，未建立可评分的事实断言或确认冲突。",
  "evidence_refs": []
}
```

- `unassessable` 必须对应 `score=null`、空检查 ID 和空图像引用，并说明当前图片的具体证据限制。不能再用 0 作不可评估的占位。
- `assessable` 必须对应 0～4 分及有效图像引用。`assessed_check_ids` 恰好列出模型判为直接 supported/contradicted 的所有既有检查 ID，包括身份检查；missing/uncertain/unverifiable 不参与事实错误评分。
- 如果仅有确认的额外冲突或 unresolved 修复问题，模型也应返回 `assessable`；这时检查 ID 可以为空，但分数须引用该冲突/修复核查所用的图像观察，并解释原因。
- 代码交叉核对适用性、检查 ID、逐事实状态和引用范围。有直接 supported/contradicted 检查却返回 `null`，或全为不可核验却给数字等矛盾，均进入现有的有限纠错流程，让模型重新看同一张图片后修正。程序不替模型补分、改分或改写 `null`。
- 模型直接支持事实且没有确认冲突时仍须给 4；确认冲突时按严重程度给 0～3。代码继续检查这两类前后矛盾，不负责选择具体分值。

`judge_rubrics.fact_score_resolution` 记录 `owner=model_applicability_and_numeric_score`、模型的 `applicability`、`assessed_check_ids`、原始分数/理由/引用及最终分数，`validation_status=passed` 表示协议校验通过。图像观察、逐事实验证方式和生成 prompt 上下文照常保存。历史结果不回写，重评候选才使用新协议。校验通过不代表像素理解一定正确；本次改动也不保证 null 比例下降。

下文的 v2 协议记录旧版设计；其“由代码设置 null”和“0 分占位”已由本节替代。prompt 辅助理解及像素证据边界继续有效。

## 2026-11-16：prompt 辅助事实一致性（v2 历史记录）

图片 Judge 新增 `GENERATION_CONTEXT` 输入，携带当前候选实际使用的 `positive_prompt` 和 `negative_prompt`，标记 `role=generation_intent_only`、`is_factual_evidence=false`。排序上下文只保留图片候选的这两个字段，不将 prompt 加入 `EVIDENCE_BUNDLE`、事实来源或 CLIP/BLIP 的事实参考文本。文本候选的生成指令继续排除。

同一次多模态 Judge 请求按以下顺序指导模型：

1. 先记录图片实际可见的人物、物体、属性、空间关系、文字与可见性限制。
2. 参考实际 prompt 理解生成意图，将相关描述与既有检查事实对应；在对应检查的 reason 中简要解释有关对应关系。
3. 回到图片逐项核验。LLM 决定验证方式、观察范围、事实状态与引用，prompt 与像素冲突时以实际像素为准。prompt 提及但画面无法建立的内容仍为 uncertain/unverifiable；充分观察确认缺失时才可为 missing。
4. LLM 给出 0～4 的 F 候选，代码校验引用与状态后决定采用该数值或最终设为 null。F 的适用性、融合权重、实体身份边界和反思触发规则不变。

正向 prompt 不证明内容已经画出；负向 prompt 不证明画面没有这些内容。人物/地点名称、历史时间等不得仅凭 prompt 就被核验为真。能看到建筑与前方喷泉，可以核验可见空间关系；不能因此确认建筑就是指定地标。不得把 prompt 或输入事实伪装成 OCR、视觉观察或事实来源。现有观察 ID/事实来源 ID 校验继续执行，并拒绝将 `prompt:`、`positive_prompt:` 等来源前缀包装为像素观察。

本轮真实样例测试发现模型可能把 identity 判为 direct supported，却因其余历史/归属关系不可核验而返回不采用的 F=0 占位和空引用。提示词已补明：identity 检查同样在 F 的既有适用范围内；若可见证据确实直接支持身份且无确认冲突，应由模型给出 F=4 并引用身份观察。若身份实际不充分，应改为 uncertain/unverifiable。代码不自动改变分数或扩大可核验事实范围。

缺少实际 `positive_prompt` 时，继续按原有图像证据路径评分，不根据描述草稿、文件名等猜测生图 prompt。新结果在 `judge_rubrics.generation_context` 保存是否可用、实际内容和 `prompt_assisted_facts_v1` 标识；逐事实对应理由保留在 `fact_verification`。Stage 4 分数版本更新为 `stage4_observation_fusion_v7`，响应字段仍兼容 `image_observation_judge_v2`，不新增 prompt 执行一致性维度，不增加单张图的 Judge 请求轮数。旧实验文件不回写。

“先观察再参考”在本次实现中是同一请求中的工作顺序提示，不是先隐藏 prompt 的两次独立调用。代码能校验引用边界，无法证明观察真实或保证模型完全遵循顺序。回归测试验证传递、纠错与 F 适用性规则，尚不说明真实模型的 null 比例或判断质量已经改善。

## 2026-11-07：图像观察引用与 F 的适用性

当时图片请求协议为 image_observation_judge_v2，文本仍保留原四维协议。图片先输出实际观察，再输出逐事实验证方法和结果，最后输出 E/C/U 与 F 候选分。所有数字（包括 F=4）均由 GPT-4o mini 给出；代码只决定最终 F 是否为 null，并检查模型数值与事实检查是否一致。

| 输出 | 责任 |
| --- | --- |
| visual_observations | 模型记录实际可见内容，使用唯一 v1、v2 等 ID |
| verification.method / required_evidence | 模型选择验证方式和所需证据，代码不按关系名称分类 |
| verification.view_sufficient / visibility_reason | 模型判断观察范围是否充分并说明理由 |
| 每条事实的状态 | 模型判断；代码核验方法、状态、充分可见性与引用的相容性 |
| E/C/U 与 F 的 0～4 候选分 | 模型决定；代码不把低分改成高分 |
| F 是否适用 | 代码依据有效事实检查、确认额外冲突及 unresolved 修复核查，采用模型数字或设置 null |

评分和事实检查的 evidence_refs 引用图像观察；context_refs 引用当前事实的已提供来源。代码只将已有观察编码为 pixel:，不从生成 prompt 或输入事实制造图像证据。数值 E/C/U 必须引用观察，0 分也不例外。

模型选择的方法为 visual_content、visible_text、appearance_only 或 unverifiable。前两种可用于直接验证；外观相似只能得到 uncertain/unverifiable。旧 Stage 1 的 non_visual_facts 继续提供上下文，新图片协议不将旧 verification_mode 提示当成固定分类。事实 ID、关系和来源范围保持固定。没有允许使用的参考图时，不得假定看到了真实实体参考外观。

supported/contradicted/missing 必须有观察引用、直接方法及充分可见性；零 confidence 不能成为确定结论。contradicted 还须引用属于该检查的来源。missing 必须说明足以确认缺失的观察范围；局部图没拍到其他地标不构成明确缺失。

实际请求的 JSON Schema 按每条事实列出允许的方法、状态、可见性和来源 ID 组合，提前限制明显不相容的输出。fact_id/check_id 不能代替 context_refs 中的证据来源 ID。模型返回后的校验仍检查观察 ID 是否存在、重复及来源是否属于当前事实。

最终 F：

1. 没有 direct supported/contradicted 断言、确认额外冲突或 unresolved 修复问题时，代码设 F=null。missing、uncertain、unverifiable 不产生事实错误分。
2. 有可核验断言或确认冲突时，使用模型的 0～4 数字。F 的引用须来自参与事实核查的观察，不能引用无关清晰度描述。
3. 有支持且无确认冲突时模型应给 4；存在确认冲突时模型应按严重程度给 0～3。违反规则时要求模型修正，代码不自动赋予 4 分。
4. 协议要求模型 F.score 为数字候选；无可核验断言时模型以 0 作不采用的占位、允许空引用，并说明不可核验。最终产物为 null，fact_score_resolution 同时记录原候选数字、理由和适用性，占位不被当作错误评分。

assessment_status=unavailable 且 E/C/U=null 表示模型无法评估实际图片，记录为 judge_unavailable，不变成身份不匹配或伪造数值。

首轮声明 unavailable 时，附上同一张图片要求重新观察一次，并明确身份无法确认与图片无法读取的区别；仍无法评估则保留失败原因。此操作不生成新图片，也不保证模型能正确区分这两种情况。

纠错列出错误字段，继续附上同一张图，允许修正观察、验证方法、状态及依赖分数；保留检查 ID 和来源范围，不要求保留无效的空证据。忽略 JSON 空格和字段顺序后仍重复的无效返回会提前结束，其他候选继续处理。

Stage 4 的 judge_rubrics 增加 protocol_version、visual_observations、fact_verification、fact_score_resolution，writer 保留这些信息。该阶段分数版本为 stage4_observation_fusion_v6；2026-11-16 的 prompt 辅助版本更新为 v7，融合权重和 E/F 上限不变。历史快照和运行产物不回写，旧公共解析函数保留历史四维协议兼容性。

代码校验只能验证结构、引用与声明之间的一致性，无法证明每条视觉观察真实。满分、硬拒绝及关键可见文字仍需样例复核。受控响应测试不等于真实 API 的评分成功率或内容质量已经提升。

## 输出与事实边界

文本及历史四维响应输出四个字段：`scores`、`observation`、`unverified_additions`、`repair_suggestions`。当前图片响应另含协议版本、评估状态、评估原因和图像观察。均不要求自由总分、全局 confidence 或 hard_reject。

- `observation` 保留原有逐事实状态及逐观察 confidence，以兼容现有 Reflection。confidence 是路由信号，并非已校准的正确概率。
- `unverified_additions` 单独保存无法确认真假的新增信息。它们不自动降事实分、不获得额外覆盖奖励，也不自动进入删除任务。
- 原名 `unsupported_claims` 为兼容旧接口保留；新 Judge 只将有证据冲突的额外断言放入其中。必须同时引用实际候选内容和 `context:<已提供证据 ID>`，KG 沉默不构成冲突。同一错误已在 fact_checks 中请求替换时，不再重复请求删除。
- `repair_suggestions` 仅供审计，执行仍读取原有 observation。
- 缺失影响覆盖，不能当作矛盾。图片局部未展示的事实不能仅凭未出现就判缺失。无可核验断言时，事实分为 null；有可核验断言且无已确认矛盾时为 4。

程序检查字段、分值、逐事实状态与事实分的相容性，以及来源 ID 是否来自当前候选的检查范围。这些检查只能验证输出约束，不能证明模型的观察正确或引用真正蕴含结论。

## 排序

记实体语义为 E、事实一致性为 F、覆盖为 C、表达可用性为 U：

1. Judge 语义分为 `(E + C + U) / 12`，上限为 `E / 4`；F 非 null 时，再以上限 `F / 4` 约束。
2. 当前文本融合为 `0.30 × Sentence-BERT + 0.70 × Judge`，图片融合为 `0.20 × CLIP + 0.30 × BLIP + 0.50 × Judge`；融合后的候选分同样受 E/F 上限约束，避免相似度抵消已确认错误。
3. E=0 时由程序输出 `identity_mismatch` 拒绝；其他事实错误通过分项分数和既有逐事实反馈参与排序与修复。
4. F=null 不补成 0 或 4，产物标记事实核验范围不可用。高分只适用于已检查范围。

这是尚未经人工偏好或下游指标校准的初始聚合规则，当前版本为 `stage4_observation_fusion_v9`。完整分项、上限、观察引用、F 的适用性及未核验新增信息保存在 Stage 4 候选产物的 `judge_rubrics` 中。

主流程拒绝缺少四维分数的旧式响应。独立构造 Judge 的默认行为和公共解析函数仍支持旧协议，供历史回放与旧调用方兼容；主流程 factory 显式启用新协议。旧 pair Judge 不在本次改动范围内。

文本传输层另使用 `compact_text_judge_v1`：事实表去重、核查 Schema 使用单一通用结构，
逐事实编号/数量/模式与状态组合仍由本地原校验强制执行。引文表以编号复用实际正文片段，
省去同一段话在评分依据、observed、evidence 和 assertion.quote 中反复生成。
输入仍完整携带关系方向、限定条件、证据片段、每张图片的原始编号、观察对象和身份确认状态。
输出展开成原有评分与观察结构，聚合公式与主客体/图片归属校验不变；图片 Judge 使用原协议。

确定的引用格式差异和 `text:` 前缀空白/大小写可在本地规范化，不改变正文、分数或语义判断。
只有评分证据引用编号的问题允许发送 `FIELD_CORRECTION` 小范围修复；模型可拒绝局部修复，
转为重新判断。关系、作用范围、事实状态或分数冲突使用完整重评，不能通过修改单个字段掩盖。
所有修复结果都重新经过完整校验，总调用预算仍为三次，不调整网络请求日志或并发设置。

## API 超时与平台兼容

主线程和工作线程统一复用 httpx 异步请求与总时限取消，不再使用 Windows 不支持的 SIGALRM。总时限覆盖连接和响应正文读取；即使服务端持续缓慢发送数据，也会在请求预算耗尽时取消并关闭响应。对外仍为原有同步调用接口，HTTP 状态分类与有界重试规则保持不变。

## Reflection：targeted_reflection_v2

继续只修复每个目标模态选中的一个候选，最多生成一轮。共享事实、事实来源和候选的父子关系保持固定，不回到 Stage 2 重新选择事实。普通观测协议保留，策略版本记录在 Stage 4 的 reflection_policy 和修复反馈中。

### 触发与修改位置

- 文本：有具体证据的矛盾，或必要事实的遗漏，可以触发定向修改。
- 图片：明确矛盾可以触发；仅仅没有展示某个细节，不自动补画，即使自报 confidence=0.99。缺失观察仍保留供覆盖评分及审计使用。
- 无法核验的新增信息继续单独记录，不自动删除。
- 没有具体 operations 的泛化反馈不启动事实修复。

对待修复图片，使用现有 Judge 追加一次纯文本 prompt 检查，不把生成 prompt 当作像素证据。它逐项核对原 prompt 是否已正确表达本次修复涉及的事实；肯定/矛盾观察须引用原 prompt 的实际文字。

| prompt 检查结果 | 执行动作 |
| --- | --- |
| 相关事实已经正确表达 | 原 prompt 原样保留，只重新生成一张图片 |
| 有明确错误或缺少所需指令 | 定向改 prompt，保留已正确指令、事实范围和合理构图 |
| 判断不确定、检查不完整或服务失败 | 跳过本次修复，保留原候选并记录原因 |

prompt 检查最多纠正一次响应格式；服务重试仍受原配置上限约束。它复用已有 Judge，不新增 Agent 或模型。初始多视角生成仍按原预算执行，修复只增加被选中候选的一次图像生成，不重跑多视角规划。

SDXL 原先按 ID 末尾数字派生种子，image_001 与 image_safe_001 会重复。修复 ID 现在额外使用完整 ID 的稳定哈希派生种子；初始候选种子不变，修复种子不同且可复现。不同种子不代表质量必然提升。

### 按固定问题验收

事实替换/补充沿用原 check_id。删除类任务另将原错误断言和 issue_id 放入修复候选的 repair_targets，复评时在同一次 Judge 调用中返回 observation.repair_checks，明确 resolved、unresolved 或 uncertain，并给出实际内容证据。原错误从新报告的 unsupported_claims 列表中消失，不单独算完成。

- 修复候选必须仍检查相同事实、来源与要求；缺少原父候选或擅自更换目标不能参与替换。
- 至少一个原问题得到明确解决；无法确认修复完成时保留原候选。
- 已核验正确的事实不能丢失，也不能引入新的明确冲突。
- 不接受从原来可用的文本/图片退化到 rubric 0～1 级不可用或严重受损的产物。
- 允许有可核验改善的部分修复；尚未解决的问题保留在 repair_outcomes 中。明确仍存在的删除问题继续计入缺陷，而非因新报告漏列就归零。

所有原候选保留，修复候选的 repair_targets、repair_outcomes 和 repair_eligible 进入阶段产物。Judge 仍可能误判，上述流程控制不等于事实判断已获得独立认证；confidence≥0.8 仍只是辅助路由阈值。

## 验证边界

功能检查覆盖触发、路由、prompt 保持、种子派生、共享事实范围、固定问题复核、候选保留和阶段产物。使用受控模型响应或替代 diffusion pipeline 的软件测试，不构成原生 Qwen/SDXL 端到端质量结果。

2026-11-06 重新运行真实 API：8 项核心用例均获得首轮有效响应，覆盖三种 prompt 路由、删除问题已解决/仍存在、颜色冲突及修正图验收、裁剪误报的控制。另通过实际 Stage 3 适配器完成 prompt 改写，并用同一 Judge 复查四项可视事实。没有使用旧模型判断回放。

裁剪图仍被模型误判为窗户 missing，但程序未产生补窗任务，不能声称模型的裁剪理解已修好。图片为人工绘制的受控对照图，未运行原生 SDXL 生成；这些结果不证明真实实体图像质量或下游 MMKGC 指标改善。此前的 API 超时记录仍保留。
