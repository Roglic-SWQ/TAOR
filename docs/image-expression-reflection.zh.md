# 图片表达增强 Reflection

图片主流程在完成 Stage 4 后，先处理现有明确事实纠错。没有明确纠错任务时，
对当前选中图检查是否存在有来源支持、可绘制但未充分表达的视觉内容。

## 触发与预算

- 仅考虑 `fact_expression_checks` 的 `not_expressed` 或 `partially_expressed`。
- 目标必须对应原候选的非身份事实，并具有原始来源引用。
- `background_only`、单纯身份未知、评审失败及已经存在的修复候选均不触发。
- 对原图实际像素和原始事实进行一次规划，最多选择一个视觉目标。
- 目标包含同一事实的来源原文摘录，视觉细节必须出现在该摘录中。
- 裸的效力、国籍、导演等关系不授权模型自行补出球衣颜色、徽标、国旗或历史场景。
- 可以改善已存在的标题/署名，或以明确来源支持的名称/年份增加说明性标注；
  标注只表示对来源知识的可视化，不能作为真实身份或历史关系的独立证据。
  没有坐标或边界来源时，不允许推断地图中的精确位置。
- 规划不确定、主体理解冲突或缺少具体视觉资料时跳过，保存原因。
- 每个实体最多新增一张图、一轮生成；明确纠错和表达增强共用这一轮预算。
  对已有修复图的结果重放时，表达增强预算已用完。

## 生成与验收

表达增强策略为 `grounded_expression_once_v2`，图片 prompt 版本为 `entity_semantics_image_v8`。
向生成器传递原 prompt、原事实、一个视觉改动目标和保留要求。

生成前通过 `expression_prompt_contract_v1` 检查最终 prompt：视觉细节必须保留，
文字目标必须以引号包含准确内容，并明确要求可读文字。改进任务只为批准的文字
目标覆盖通用的“不要求可读标签”指令。Qwen 在现有有界请求预算中重新编写
缺失目标的 prompt；仍失败则保留原图，不消耗图片生成请求。
结构修复和长度压缩请求也保留该契约。Stage 3 对其他适配器同样进行最后一次检查。
Reflection 使用真实 SDXL 两个 tokenizer 再检查编码长度（各自通常为 77 token），
不能只检查 80 个英文词或 650 个字符。超限时先重写 prompt，并将指定目标前置；
SDXL 修改入口也拒绝会被静默截断的 prompt。文字出现在 JSON 中不等于已经进入图像编码器。

非文字画面修改由 SDXL 的 `edit()` 执行：无可靠区域时，使用现有 checkpoint 和
`StableDiffusionXLImg2ImgPipeline` 以原图、低强度去噪生成候选，
`SDXLConfig.reflection_strength` 默认 0.35。
规划可返回 `edit_region=[left, top, right, bottom]`（归一化坐标）。有区域时，生成后
使用 `StableDiffusionXLInpaintPipeline.from_pipe()` 复用现有 SDXL 四通道权重，
将真正的 `mask_image` 传入扩散过程；生成后再次合成该区域，区域外逐像素保留。
有区域时记录为 `masked_inpaint_composite`，无区域为 `img2img`。
没有下载独立训练的 inpainting checkpoint，不能将此实现描述为专用模型。
元数据记录原图 SHA256、修改区域、去噪强度和区域外保留标志。初始三张图仍走文生图。

新图完成完整 Stage 4 后，使用 `paired_image_reflection_v1` 同时提交原图、新图，
按同一标准检查目标、原有内容和四维质量；每对图一次评审，最多一次结构修复。

新图只有满足下列条件才可以替换其原版本：

1. 目标、原事实、来源引用及参与者/观察范围保持一致。
2. 对比确认原图确实存在目标缺陷，新图完整呈现具体视觉目标，置信度至少 0.8。
3. 原来直接支持或已经表达的可见内容得到保留。若原来的判断本就不受原图像素支持，
   对比评审可以明确记录 `prior_judgment_unsupported`，同时保留原始逐事实观察记录。
4. 没有新增明确事实冲突，四维画面质量在成对比较中不退化。独立数值评分一分波动
   本身不再自动拒绝，但明确退化或对比不确定仍拒绝。
5. 所有目标、保留项、质量项完整，分别引用两张图的像素证据；评审失败不能回退为通过。

总分上涨本身不足以通过验收；目标仍模糊或只被改判为背景信息也不通过。
验收失败、生成失败或评审失败均保留原版本。验收通过的新版本进入候选排序，
因此通过验收不保证成为全局最佳图。

表达增强不把历史关系或真实身份自动改判为已验证。
例如一项视觉属性可以得到改善，同时完整关系的严格判断仍是 `unverifiable`。
事实修复也分开记录“可见错误已修正”和“完整历史关系已验证”：例如错误的乐队名
可被正确文字替换，而真实艺术家关系仍为 `unverifiable`。这种替换只能由成对像素
复核确认，不能仅因原来的 `contradicted` 变成 `uncertain` 就通过。严格的
`repair_outcomes` 不会被改写为已解决，另存 `visual_repair_outcomes` 和验收范围。

没有成对评审接口的自定义旧适配器仍使用原来的保守验收。生产默认引擎要求成对评审，
历史已保存的结果和运行快照不自动迁移。

## 输出

- `stage3_regeneration.feedback.expression_enhancement`：规划或跳过状态和原因。
- 新候选 `reflection_kind="expression"`、`expression_target`：任务类型和冻结的视觉目标。
- `expression_review`：实际新图的目标复评及模型调用记录。
- `expression_outcomes`、`expression_eligible`、`expression_skip_reason`：表达验收结果。
- 表达验收与现有 `repair_outcomes` / `repair_eligible` 事实纠错结果分别记录。
- `image_reflection_review`：原图、新图的成对复核及独立的目标/保留/质量记录。
- `repair_acceptance_scope="visible_error_correction_only"`、`visual_repair_outcomes`：
  事实修复候选的可见错误验收，与完整关系核实结果分开。
- Stage 3、Stage 4 和图片元数据保留目标信息；HTML 审阅中标记为“表达改进图”。

来源摘录及引用的结构校验可以防止使用另一个事实或生成 prompt 作为来源，
可绘制性、视觉改动是否忠实以及实际像素判断仍依赖模型。0.8 是工程默认阈值，
尚需通过真实样本评估改善率和成本。本次实现的自动化验证使用模拟适配器，
不包含真实模型效果结论。

## 2026-11-23 五个实体真实重测

使用 `scripts/score_mkgy_generated_images.py --retest-reflections-from <旧评分任务>`
固定旧任务中发生 Reflection 的实体、初始评分及表达目标，复用原始候选图。
本次 5 个实体分别新增一张图；CLIP、BLIP、Judge 均返回评分。
其中 3 张使用区域合成，实际检查确认区域外像素完全保留。

最初的成对评审返回了未加 `pixel:` 前缀的证据，格式校验失败；已补上 schema 正则、
明确示例和修复错误提示。使用 `scripts/review_saved_reflection_pairs.py` 复用新图补评，
5 对均完成评审，0 对通过目标改进验收，未重复生成图片。

本次还发现 2 条 prompt 超过 SDXL 的实际编码长度，其中书籍年份 `1932` 被截断；
编码长度检查是在此次成图之后补入的，因此不能把后加修复的效果算入本次图片结果。
完整结果位于 `outputs/mkgy_reflection_retest5_20261123/paired_review_v2/`。

## 2026-11-23 文字修改专用路径

新增 `source_bound_image_text_v1`，适用于表达增强与明确事实纠错中的文字任务。
文字修改走 `render_text`；事实纠错在旧 prompt 的 `resample` 分流之前规划，
避免沿用只把艺术家当背景信息、没有实际纠错要求的 prompt。

1. 视觉 Judge 检查原图，为批准目标选择最多四个不重叠的归一化区域，给出准确文字、
   `add/replace`、原事实 ID、来源引用与原文摘录。程序复核引用属于同一原始事实，
   文字是来源原文的连续内容，或“来源角色 + BY + 来源完整名称”；不接受新增名称。
   表达任务必须保留冻结的具体目标，事实纠错必须替换错误文字而非另加正确署名。
   无可靠位置、来源或足够空间时保留原图。
2. Pillow 在批准区域覆盖不透明的说明性底板，清除该区域的旧乱码，再以 TrueType
   字体排版准确文字。字号至少 14 像素，空间不足则失败，不静默缩到不可读。
   只修改批准区域，记录文字、字体大小、像素框及计划摘要。此路径不请求 SDXL，
   因而文字不再受 SDXL 的 77-token 截断影响；其他扩散路径仍检查 tokenizer 长度。
3. 在 Stage 4 之前逐区域裁剪新图，独立请求视觉模型按像素转写文字。
   请求中不提供预期答案、实体名称、KG 事实或原 prompt；附件标为 TEXT CROP。
   后端记录为 `vision_model_transcription`，这是视觉模型的文字转写，**没有安装或
   冒称独立 PaddleOCR/Tesseract 引擎**。转写结果按大小写、空白与标点归一化后比较
   完整单词；置信度至少 0.8。识别失败、漏字、错误名称、服务错误均不得通过。
4. 文字检查未通过时保存新图和失败记录，不送入 Stage 4，保留原选择。
   检查通过后仍需完整 Stage 4 与成对验收，防止区域选择不当、遮挡主体或画面质量退化。
   识别结果不能绕过原有验收；新的文字说明也不能把历史关系自动改判为已核实。

`image_text_edit` 和 `image_text_verification` 保存在 Stage 3、通过转写的新图 Stage 4、
图片元数据及审阅输出中。文字检查失败的新图保留在 Stage 3 和图片元数据，不伪造评分；
`stage3_regeneration.text_verification` 记录失败原因。审阅页把排版指令与 SDXL prompt
分别标明，并注明“来源说明性标注”。地图无坐标依据时只允许中性的边缘说明，
不据此编造地区精确位置。原始三张候选图与历史任务结果不自动改写。

这是一条有意使用说明性排版的工程路径，并非自动还原真实海报、书封或专辑封面。
不透明底板可能与画面风格不协调，实际可用性仍由成对评审决定。当前自动化检查
包含真实 Pillow 像素处理与模拟视觉评审，不代表五个实体已获得真实模型验收通过。

### 文字路径真实重测结果

同日使用 `outputs/mkgy_reflection_text_retest5_20261123` 完成这五个实体的真实模型重测。
复用 15 张原图和初始分数，新增 4 张文字修复图；4 张的盲转写均准确，
CLIP、BLIP、Judge 均完成评分，4 对均完成成对复核。
Soft Cushions、The Table of the Poor、Yet Again 通过验收并入选；
Headz Up 标题可读，但底板遮挡部分原有 Nappy Roots 字样，保留原图。
Eshkanan District 的冻结旧目标要求精确地区位置，缺少坐标依据，规划阶段跳过。
因此是 4 张新图中 3 张通过，五个实体中一项拒绝、一项跳过。

实际评分发现 `image_text_verification` 再次进入候选作用域时对嵌套 `FrozenDict`
执行 `deepcopy` 会报错。已改为递归解冻并新增回归测试，相关 390 项测试通过。
原运行快照和失败记录保留；修复后直接复用 4 张新图和已有转写，
只补跑新图的评分与成对复核，未重复生成。最终结果位于该任务的
`scoring_recovery_v2/<entity_key>/ranking.json`，三列对比报告为
`review/reflection_comparison.html`，像素和分数完整性检查为 `review/runtime_validation.json`。
