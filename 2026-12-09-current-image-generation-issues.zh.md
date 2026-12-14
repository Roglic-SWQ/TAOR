# 当前图片生成与参考图检索问题记录

> 2026-12-12 更新：参考图检索、参考像素条件及评分参考图附件已从项目中移除。当前 Stage 2 后直接进入 Stage 3；本文保留为历史问题或实验记录。

整理日期：2026-12-09（北京时间）。

本文依据 2026-12-08 的 MKG-Y 17 实体真实测试及对应代码，记录当前问题、具体证据、已生效的约束和后续修复优先级。本文只整理分析，不代表以下问题已修复，也没有新增模型测试或生成图片评分。

后续代码更新：2026-12-09 为 Qwen 单一原始文本提取分支接入了身份原文定位、类型归一化、目标绑定及失败阻断，见 [Stage 1 修改说明](../stage1-identity-grounding.zh.md)。本文件以下内容仍记录修改前的实测结果；新增回归检查不等于真实模型及图片效果已验证。

**当前核心问题：目标身份、已选事实、实际画面主体之间缺少可靠的一致性保障。上游识别或抽取错误可以沿流程传递；即使上游身份正确，生成规划也可能替换主体，而现有三处语义审核仍会放行。参考图检索还存在独立问题。**

## 1. 实测范围与结果口径

测试目录：`outputs/mkgy_semantic_review17_20261208_150624/`。

| 项目 | 本轮实际情况 |
| --- | --- |
| 数据集 | MKG-Y 原始缺图实体，均为 `real_missing` |
| 样本 | 新增 12 个实体，复测原 5 个，共 17 个 |
| 抽样方式 | 按类型和问题有意选取的诊断样本，不是随机抽样 |
| 输入 | 训练集图谱和原始文本，重新执行 Stage 0–3 |
| 候选预算 | 每实体目标 1 张，最多选择 8 条事实 |
| 生成配置 | SDXL，768×768，20 步 |
| 生成结果 | 16 张图片；1 个候选因审核未完成停止 |
| 参考图 | 17 例均没有采用参考图，实际生成未使用参考像素条件 |
| 图片评分 | Stage 4 请求数为 0，未运行 CLIP、BLIP、Judge |
| 反思与选优 | 未执行基于评分的 Reflect，未选最佳图 |
| 保留的检查 | Stage 1 事实相关性 Reranker、生成前文字语义审核 |
| 输入完整性 | 数据集相关输入文件 SHA-256 核验未改变 |

“生成成功”只表示图片文件已保存，不能解释为主体、事实或外观正确。文字审核通过也不能当成图片评分或身份保真度证明。

本轮运行的协议版本：

- 图像提示词：`entity_semantics_image_v12`。
- 视觉重点规划：`grounded_image_focus_v5`。
- 参考资格和身份策略：历史记录使用 `typed_reference_policy_v5`，当前实现为 `typed_reference_policy_v6`。
- 生成前语义审核：`image_generation_review_v1`。

证据入口：

- [运行配置](../../outputs/mkgy_semantic_review17_20261208_150624/test_config.json)。
- [逐实体汇总](../../outputs/mkgy_semantic_review17_20261208_150624/summary.json)。
- [图片、最终 prompt、事实及审核记录](../../outputs/mkgy_semantic_review17_20261208_150624/review.html)。
- [协议与文件核验](../../outputs/mkgy_semantic_review17_20261208_150624/verification.json)。
- [逐条观察与证据路径](../../outputs/mkgy_semantic_review17_20261208_150624/observations.json)。
- [全部 prompt 请求与真实响应](../../outputs/mkgy_semantic_review17_20261208_150624/prompt_transport.jsonl)。

## 2. 错误在哪些位置发生

当前主要链路：

```text
原始文本与训练集图谱
    ↓
Stage 1：识别实体身份、类型，抽取事实
    ↓
事实相关性排序与 Stage 2 事实选择
    ├── 参考图查询 → 来源身份与画面筛选 → 合格参考像素条件
    ↓
Stage 3：视觉重点 → 审核 → 画面描述 → 审核 → 最终 prompt → 审核
    ↓
SDXL 生成
```

本轮至少确认以下几类错误：

| 发生位置 | 已确认的问题 | 代表实体 |
| --- | --- | --- |
| 身份与类型识别 | 电影判成人物、单曲判成音乐人、村庄判成国王 | P.C. Josser、Living Better Now、King |
| 事实抽取 | 原文含义被改写，目标被错当成参演者 | P.C. Josser |
| 视觉重点选择 | 用关联人物替代球队或作品 | 瑞士 U16 足球队、Living Better Now |
| 画面描述与 prompt | 写着目标名称，却缺少实际可见内容或丢失限定 | Kooky、Serbo-Croatian、Sarah McFadden |
| 语义审核 | 错误放行、理由不成立、摘录不合格 | 多例、Sydney、FC Dynamo Saky |
| 外观证据使用 | 没有外观依据，仍要求具体写实细节 | 人物、地点、奖项等 |
| 参考检索 | 类型写法未覆盖、来源身份误判、地点引用校验失败 | 两支新球队、Linda Morgan、Spinneren |

因此，不能把当前问题统一归因于参考图或 SDXL。多例的错误在交给 SDXL 前已经写进身份信息、事实或生成 prompt。

## 3. 问题一：实体身份和类型可能从一开始就识别错

原始描述已经说明实体是什么，模型仍可能按名称字面或关联人物重新猜测。

| 实体 | 原始文本明确说明 | Stage 1 实际输出 | 后续影响 |
| --- | --- | --- | --- |
| P.C. Josser | `1931 film by Milton Rosmer` | `primary_type=person` | 电影按人物检索并生成人像 |
| Living Better Now | `2010 single by Jamie Foxx` | `primary_type=music artist`，`core_identity=Jamie Foxx` | 单曲的核心身份被歌手替代 |
| King, Papua New Guinea | `village in New Ireland Province, Papua New Guinea` | `primary_type=king` | 村庄被画成传统服饰国王肖像 |

这里的身份与类型并非只用于展示，它们会进入查询规划、参考资格判断和后续图像规划。错误身份一旦被接受，后续“忠实于身份”的要求也可能延续错误。

`Living Better Now` 说明问题不限于类型标签不准确：目标应是单曲，`core_identity` 却直接变成另一个实体 Jamie Foxx。需要检查的是“这段身份信息是否仍在描述目标”，不能只检查字段是否完整或引用是否存在。

证据：[P.C. Josser 阶段记录](../../outputs/mkgy_semantic_review17_20261208_150624/prepared/P.C._Josser.json)、[Living Better Now 阶段记录](../../outputs/mkgy_semantic_review17_20261208_150624/prepared/Living_Better_Now.json)、[King 阶段记录](../../outputs/mkgy_semantic_review17_20261208_150624/prepared/King,_Papua_New_Guinea.json)。

## 4. 问题二：事实抽取可能改变原文含义

P.C. Josser 的原文是：

```text
1931 film by Milton Rosmer
```

实际抽取并进入已选事实的内容包含：

```text
P.C. Josser — acted in → 1931 film by Milton Rosmer
```

这把电影本身解释成了参演者。已有图谱同时给出了 Garry Marsh 参演该片、Milton Rosmer 执导该片的关系，但错误文本抽取没有因此被识别为矛盾。

该事实引用了真实存在的 `existing:text`，但原文并不支持抽取后的关系。需要明确区分：

1. 引用的来源是否存在。
2. 来源是否真的支持这个主语、关系、宾语及其限定。

目前程序可以对引用存在性和结构做约束，语义支持关系仍不可靠。事实相关性排序也不能代替真实性和抽取忠实性检查：一个错误改写的事实仍可能与目标高度相关。

后续代码更新（2026-12-09）：Qwen 单一原始文本分支已新增事实合并前的逐条原文支持审核、
局部修复、失败事实隔离和保存后重校验，详见[实现说明](docs/stage1-source-fact-validation.zh.md)。
该修改已接入流程，但使用模拟响应的回归通过不能证明真实模型已可靠解决此问题；上述案例仍是修改前的实测证据。

同日真实复测补充：P.C. Josser 未重现 `acted in`，但出现 `made → 1931 film`，因审核格式失败而隔离；
Living Better Now 的 `by Jamie Foxx` 被强化为 `released by Jamie Foxx` 并获审核放行。
因此事实抽取失真和审核错误放行仍存在，见[17 实体真实复测](docs/evaluation/2026-12-09-stage1-live-retest.zh.md)。

证据：[P.C. Josser 的已选事实及来源](outputs/mkgy_semantic_review17_20261208_150624/prepared/P.C._Josser.json)。

## 5. 问题三：类型正确，生成规划仍会替换主体或扩写关系

瑞士国家 U16 足球队的类型识别正确。已选事实仅有：

```text
Dragan Đukić — isAffiliatedTo → Switzerland national under-16 football team
```

视觉重点却变成：

```text
Dragan Đukić in a Switzerland national under-16 football team uniform
```

最终 prompt 继续要求关联人物的肖像，生成结果也是单人像。三处审核均通过。

这里有两个独立错误：

- 目标是球队，实际画面主体变成了关联人物。
- `isAffiliatedTo` 只说明存在关联，没有提供人物具体角色、球队制服或制服外观的依据。

因此，修好 Stage 1 之后仍需处理 Stage 3 的主体保持问题。目标实体、关联实体和实际画面主体必须分开判断，不能因为引用了真实的关联事实，就允许关联人物代替目标。

证据：[球队事实与类型](../../outputs/mkgy_semantic_review17_20261208_150624/prepared/Switzerland_national_under-16_football_team.json)、[最终 prompt 与三处审核](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/Switzerland_national_under-16_football_team/generated_images/image_001.json)。

## 6. 问题四：画面计划看似完整，却没有明确、有依据的可见内容

镜头、光照、风格可以指导构图，但不能代替“究竟画什么”的说明。把目标名称写进 prompt，也不能证明实际主体已经正确。

| 实体 | 本轮实际规划或 prompt | 暴露的问题 |
| --- | --- | --- |
| Kooky | Jan Svěrák 的 `cinematic direction`、`creative vision` | 侧重导演创作，没有明确电影自身的可见内容，图片出现一个男子 |
| Sydney FC Prague | 俱乐部的 `realistic portrait` | 没说明有据的画面内容，生成了无证据支持的盾形徽章 |
| Serbo-Croatian | 语言的 `realistic portrait` | 语言如何可视化没有解决，图片成为男性肖像 |
| The End of the Day | 表现 `the day's end` | 从电影标题联想到日暮，没有证据证明这是电影内容，也未明确标为概念表达 |
| Sarah McFadden | 从 `association football player` 变成泛化的 `football uniform`，最终仅写 `realistic uniform` | 身份中的运动类别没有清楚保留；本轮不能仅凭文字审核确认制服含义正确 |

这些问题有两种表现：

- 关系或抽象词没有转成可见内容，例如“导演的创意视野”“语言的肖像”。
- 模型直接把名称字面联想当作画面内容，例如电影名被理解成日暮。

灵活表达仍然需要证据边界。概念或示意表达应明确其性质，不能隐含声称恢复了真实剧情、原作外观、队徽或地理布局。

**新旧轮次必须区分：**本轮 Kooky 不再直接写导演椅，Sydney 不再直接指定关联人物；但本轮仍存在内容空泛和外观无依据的问题。不能把旧图、旧 prompt 当成本轮结果。

证据：[Kooky](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/Kooky/generated_images/image_001.json)、[Sydney](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/Sydney_FC_Prague/generated_images/image_001.json)、[Serbo-Croatian](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/Serbo-Croatian/generated_images/image_001.json)、[The End of the Day](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/The_End_of_the_Day/generated_images/image_001.json)、[Sarah](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/Sarah_McFadden/generated_images/image_001.json)。

## 7. 问题五：三处语义审核已接入，但实测可靠性不足

### 7.1 已运行的机制

当前共享事实主流程在视觉重点、画面描述、最终 prompt 后分别发出审核请求；不合格可以限次重写，审核未完成时停止该候选。进入 SDXL 前核对三个实际草稿均有匹配的通过记录。

这些程序约束已经接入，并在本轮真实运行：

- 检查审核字段和状态是否完整、一致。
- 检查事实 ID 是否来自给定事实。
- 检查问题摘录是否逐字出现在实际草稿中。
- 检查通过记录的草稿哈希，避免改写后复用旧结论。
- 限制请求和重试次数。
- 记录失败原因，语义失败位置不使用其他 prompt 的种子变体补齐。

但上述约束不能独立证明主体正确、事实蕴含成立或视觉内容合理。这些判断仍依赖审核模型。

### 7.2 本轮结果

图像规划共 102 次真实请求：

| 请求或结果 | 数量 |
| --- | ---: |
| 视觉重点生成 | 19 |
| 画面描述 | 16 |
| prompt 压缩 | 16 |
| 语义审核请求 | 51 |
| 有效 `pass` | 48 |
| 有效 `revise` | 1 |
| 不合格审核响应 | 2 |
| 有效 `insufficient_evidence` | 0 |

48 次 `pass` 不是正确率指标。电影变人物、村庄变国王、球队变关联人物、语言变人像等错误均获得通过。

生成和审核使用同一个 Qwen 模型，并共享给定的身份与事实。实测表明，分成三次请求没有形成足够可靠的独立语义校验；它们可能重复认可同一个上游错误。

### 7.3 误拒和审核理由错误

Sydney 的第一次审核认为：草稿关注 Sydney FC Prague，但应该关注足球俱乐部本身，而不是这个具体俱乐部。这个区分不成立。随后视觉重点仍指向同一俱乐部，只改成 `portrait` 构图后，审核又通过。

这说明审核问题同时包含错误放行和不成立的拒绝理由，不能简单提高拒绝数量来解决。

FC Dynamo Saky 的审核两次返回 `revise`，但问题摘录写成：

```text
visual_focus: FC Dynamo Saky's logo
```

该文本不是实际草稿中的逐字片段，程序在一次格式修复后仍未接受，最终记录 `review_incomplete` 并停止出图。这确认失败阻断在工作，不能算作模型完成了可靠的语义拒绝。

其理由还把 logo 与球队主体作了笼统排斥。实际需要判断的是该标志是否有来源、是否适合表达本实体；不能因此新增“球队禁止标志”之类固定画法限制。

证据：[全部审核原响应](../../outputs/mkgy_semantic_review17_20261208_150624/prompt_transport.jsonl)、[FC Dynamo Saky 调用日志](../../outputs/mkgy_semantic_review17_20261208_150624/run/entities/FC_Dynamo_Saky/model_calls.jsonl)、[审核结构与草稿绑定实现](../../mmkgc/adapters/image_generation_review.py)。

## 8. 问题六：证据不足时，仍容易生成无法确认的真实外观

已确认的情况包括：

- Linda Morgan 只有“船难幸存者”等语义事实，没有采用正确参考图或得到面部外观依据，却生成写实肖像。
- De Morgan Medal 的 prompt 要求突出精细设计和铭文，但本轮已选事实没有建立这些真实外观。
- 地点只有行政归属等信息时，仍生成具体全景；真实街区、道路和建筑布局不能据此确认。
- 球队制服、队徽及作品封面等外观，可能由 prompt 的泛化描述或 SDXL 补出。

这里应区分：

| 能够支持的内容 | 不能自动推出的内容 |
| --- | --- |
| 某人是足球运动员 | 这个人的真实面部、某赛季球衣外观 |
| 某地属于某行政区 | 该地真实道路、建筑和地形布局 |
| 某人执导一部电影 | 电影角色、服装和具体剧情画面 |
| 某对象是奖项 | 奖章真实图案、材质和铭文 |
| 某人关联某支球队 | 具体角色、人物制服或球队队徽 |

代码已经有 `insufficient_evidence` 出口，所以当前问题不是“完全没有退出机制”，而是模型没有可靠地识别并使用它。本轮没有返回有效的证据不足判定。

缺少精确外观不必一律停止，可以考虑有据且明确的示意表达；但不能把示意或猜测标成真实外观，也不能把“图片生成成功”当作细节已得到验证。

## 9. 问题七：参考图检索仍有独立缺陷

本轮 17 例没有任何参考图实际进入生成。按实际执行情况分解如下：

| 实际情况 | 数量 | 解释 |
| --- | ---: | --- |
| 查询无候选 | 4 | 本轮具体查询没有得到候选，不能推出不存在可用参考 |
| 检索到候选但无合格参考 | 5 | 有候选，最终未采用 |
| 因策略资格跳过检索 | 7 | 5 例未知类型，2 例抽象类型 |
| 检索审核存在未解决失败 | 1 | Spinneren，未采用参考 |

保存汇总中的 `no_suitable_reference` 共 12 例，包含 5 例实际筛选无合格参考和 7 例资格跳过；分析时必须结合 `skip_reason`，不能把跳过检索记为已经搜索并筛选失败。

### 9.1 类型写法未规范化，合理实体可能直接跳过搜索

当前资格判断使用类型白名单。模型输出 `sports_team`、`national association football team` 时，没有匹配现有组织类型集合，因此两支球队直接跳过检索。

此外，Living Better Now、King 等实体的上游类型误判也会导致参考资格变成未知。类型判断错误和白名单覆盖不足需要分别记录，不能混为同一问题。

### 9.2 来源身份模型仍会误判，程序校验只拦住了部分可检查的矛盾

- Linda Morgan 的检索返回无关人物，模型曾判 `same_entity`，程序因引用来源缺少完整目标姓名降为 `uncertain`，没有采用。
- Spinneren 的目标地点为 Kristiansand，来源明确写 Oslo，模型仍声称一致，还出现原文不支持的地点摘录。程序的地点与逐字引用检查没有接受这些候选；部分响应一次修复后仍不合格，任务记录为 `failed`。

这些例子证明来源字段检查有实际约束作用，不能据此认定整体身份判定已经可靠。检索过程既存在模型误判，也可能因证据不足或保守匹配而拒选；本轮没有量化错误拒选比例。

### 9.3 尚未验证的部分

17 例最终都没有参考图，因而本轮无法回答：

- 正确参考图参与后能否提升身份和外观保真度。
- 有哪些正确候选被保守规则误拒。
- 换用其他有据的查询或来源能否找到合适参考。
- 当前资格策略对语言、奖项等实体是否合适。

此前已删除按类型固定“电影→剧照、组织→集体活动”等默认表达方案。当前保留的类型资格、用途范围和身份检查是另外一层限制，不能把“固定画法已删除”理解为“检索已不受类型限制”。

证据：[参考检索策略代码](../../mmkgc/retrieval/policy.py)、[查询规划代码](../../mmkgc/retrieval/planner.py)、[Linda Morgan 检索记录](../../outputs/mkgy_semantic_review17_20261208_150624/prepared/Linda_Morgan.json)、[Spinneren 检索记录](../../outputs/mkgy_semantic_review17_20261208_150624/prepared/Spinneren.json)。

### 9.4 第一阶段修改（2026-12-12）

已完成以下修正，并保留旧版 v5 记录的读取兼容：

1. 类型先通过 Stage 1 统一归一化，再匹配参考策略。`sports_team`、`national association football team`、`single`、`movie` 等不再因为标签写法直接跳过搜索；原始类型保存于 `raw_target_type`。
2. “允许搜索”和“允许自动使用像素”拆成两个门槛。未知类型、语言、奖项、事件和抽象概念可做一次名称检索，最多保存两个候选供审阅，不调用身份或视觉模型，不会自动进入生成。
3. 人物和作品增加来源消歧目录。只有姓名和类型时保持 `uncertain`；若要判定 `same_entity`，必须引用目标上下文已经提供的职业、组织、地点、日期或其他属性，并由程序校验来源字段、证据 ID 和逐字摘录。
4. 地点引用增加层级。明确城市时，国家或地区不能代替城市；来源写对目标城市但多写了一个未解释的城市会保守降级；只有带有来源逐字证据的明确错误城市才判定为不同实体。
5. 审阅记录增加 `retrieval_summary`，区分真正无候选、筛选失败、技术失败和 `review_only`，避免再把“策略跳过”与“搜索失败”合并统计。

固定候选回归覆盖球队类型别名、Linda Morgan 同名人物、Spinneren 地点冲突、未知类型审阅搜索、可见性边界、旧 v5 缓存读取和新旧策略缓存隔离。此处未启动 GPU1 Qwen，也未进行真实联网准确率或生成质量验证；结构化网页实体解析、跨语言地点等价和人工审阅闭环仍是后续工作。

## 10. 当前可以确认与不能确认的结论

已经确认：

- 多例主体错误在交给 SDXL 前已经存在于身份、事实、视觉重点或最终 prompt。
- 16 张生成图均未使用参考图，不能把这些已定位的错误归因于参考像素干扰。
- 三处审核、限次重试、失败阻断和草稿绑定已运行；语义判断可靠性尚未达到要求。
- 身份与地点来源校验能拦住本轮部分错误引用和误认。
- 检索资格仍有类型覆盖问题，模型来源身份判断也会犯错。

本轮不能确认：

- 16 张图中有多少张整体正确、哪张最好。
- 全数据集的主体错误率、审核准确率或参考图收益。
- 没有面部、制服、封面、队徽或真实布局依据时生成外观的保真程度。
- SDXL 本身是否还有独立问题。上游错误已得到证实，并不排除图像模型对含糊指令的偏差。

这是一组诊断样本，并未进行生成图评分。不能把文件和协议核验通过解释为模型语义通过。

## 11. 建议修复顺序与验收方向

以下是待实施建议，不是已完成事项。继续按实体信息和证据决定表达，不恢复每类实体固定一种画法，也不为单个失败样本增加专用替代规则。

| 优先级 | 待修复内容 | 验收重点 |
| --- | --- | --- |
| P0 | 核验实体身份、类型、核心身份与原始文本是否对应 | 电影不再变人物，村庄不再变国王，作品身份不再被创作者替代；冲突未解决时记录不确定 |
| P0 | 核验抽取事实的语义支持、主宾方向和角色 | P.C. Josser 的错误参演关系被识别；不能仅凭来源 ID 存在接受事实 |
| P0 | 明确区分目标、实际画面主体、关联人物和可见内容 | 球队不被成员肖像替代；关联不能自行扩写成具体角色或制服 |
| P0 | 建立独立的审核回归集，验证漏检和误拒 | 使用本轮错误草稿及合理对照；检验实际判定，不只检验字段传递；必要时比较更强或不同模型 |
| P1 | 可靠判断证据是否足够，区分真实外观与明确示意 | 无依据的徽章、铭文、面部、剧情和布局不再被当作已证实细节；合理概念表达不被一律拒绝 |
| P1 | 规范化检索类型，检查参考资格和来源引用 | sports_team 等合理球队写法不再因同义标签直接跳过；保留姓名与地点依据检查 |
| P1 | 重跑相同样本并补充正常对照，随后验证正确参考参与 | 所有结果保存事实、prompt、审核、参考来源和实际模式；继续先不评分，不以出图数量代替正确性 |

应先单独核验身份、事实和 prompt，再决定是否调用 SDXL；不要仅靠增加审核次数来代替对审核能力的实测。

## 12. 代码与历史结果边界

当前相关实现入口：

- [生成提示词与视觉重点要求](../../mmkgc/generation_prompts.py)。
- [Qwen 生成、审核请求与重试](../../mmkgc/adapters/qwen.py)。
- [审核协议、引用检查与草稿绑定](../../mmkgc/adapters/image_generation_review.py)。
- [候选生成、失败记录与进入 SDXL 的检查](../../mmkgc/stages/generation.py)。
- [参考资格与来源身份校验](../../mmkgc/retrieval/policy.py)。
- [有来源的查询词规划](../../mmkgc/retrieval/planner.py)。

本轮实测代码快照保存在测试目录的 `code_snapshot/`，协议版本保存在 `test_config.json`。后续实现发生变化时，应新增验证记录或明确更新状态，不能覆盖本轮图片和审核日志来制造已修复的结论。
