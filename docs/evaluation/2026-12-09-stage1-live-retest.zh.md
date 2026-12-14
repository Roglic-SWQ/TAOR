# Stage 1 身份与原文支持：千问 7B 真实复测

测试时间：2026-12-09 23:44:36–23:45:38（北京时间）。

结论：两个问题尚未解决。身份错误的传播受到限制，但部分本可判断的实体因输出合约或
定义语法不匹配而停止。事实抽取仍会改变含义，且存在审核放行更强关系的情况。

## 范围

实际调用已启动的 `Qwen/Qwen2-VL-7B-Instruct`，使用此前 17 实体的原始 record 和
Stage 0 图谱目录，重新执行当前 Stage 1 身份确认、文本抽取、来源支持审核及修复流程。
没有复用旧语义输出，也没有运行 Reranker、Stage 2、参考检索、Stage 3 或图片评分。

另将 P.C. Josser 的历史错误、反向关系、年份含义扩写及正确类型组成四条诊断候选，单独调用真实审核。
合计 52 次聊天接口请求，均返回 HTTP 200；生产代码与测试前快照一致。

## 原三个错误案例

| 实体 | 当前结果 | 判断 |
| --- | --- | --- |
| P.C. Josser | 类型为 film，目标名称正确；但抽成 `P.C. Josser — made → 1931 film` | 身份修正生效，抽取仍有语义错误；审核两次格式不合格，该条最终隔离为 unverified |
| Living Better Now | 类型为 song，名称保持单曲；抽成 `released by → Jamie Foxx`，审核 supported | 身份不再被歌手替代；原文 `by` 被强化为未明确给出的发行角色并放行 |
| King, Papua New Guinea | 首次正确选择 village，但关联实体摘录不是原文；重试遗漏字段 | 没有再放行“国王”身份，但本例未完成身份确认和事实抽取 |

对 `released by` 的判断是原文忠实性分析：原文只有 `2010 single by Jamie Foxx`，没有明确
这个具体角色。本文不据此断言现实中该关系必定为假，也未用外部知识补充原文。

## 全部 17 实体

- 13 个产生知识结果，被接纳的身份类型及目标名称均符合本轮预期，原图谱事实均保留。
- 其中 P.C. Josser、Kooky、The Code of Life 的文本事实全部因审核未完成而隔离。
- 4 个在身份阶段停止：King、Katie Williams、Kharqan Rural District、Linda Morgan。
- 自然抽取的 15 条候选中，11 条标为 supported，4 条为 unverified；supported 数量不代表事实正确率。

另有球队类型描述被抽成 `(球队, national association football team, 球队)` 自指关系，审核却
按类型断言理解并放行。Sydney 的 `Australian soccer club` 被改成 `located in Australia`，
审核理由明确使用了推断，也应进一步界定所属属性与所在地的区别。

## 历史错误诊断

模型原始响应对 `acted in`、反向 `directed`、`filmed in 1931` 都写了 `not_supported`，
但 `checks` 返回字符串和 null，重试仍未形成合法布尔结果。四条候选最终全部为 unverified，
包括正确的 film 类型。不能把它计作三条合格语义拒绝；当前证实的是格式失败后的阻断在工作。

## 后续优先项

1. 将核心身份与可选关联摘录分开修复，保留已经验证的核心字段；处理类型短语粒度和定义句式边界。
2. 简化审核输出，把格式修复与语义重新判断分开，减少正确事实因格式失败而丢失。
3. 针对关系强化、自指关系和限定丢失核对完整三元组，防止审核将错误三元组自行解释成较合理的句子。

本轮为有意选择的问题样本及单次自然重跑，不足以推断全数据集错误率或随机稳定性，
也没有验证 Stage 2 已选事实、生成图片或图片质量。

## 证据

- [完整逐实体报告](../../outputs/runtime_checks/stage1_live_retest_20261209/run_20261209_234435/findings.zh.md)
- [逐实体结果](../../outputs/runtime_checks/stage1_live_retest_20261209/run_20261209_234435/summary.json)
- [真实请求和响应](../../outputs/runtime_checks/stage1_live_retest_20261209/run_20261209_234435/transport.jsonl)
- [诊断结果](../../outputs/runtime_checks/stage1_live_retest_20261209/run_20261209_234435/historical_error_controls.json)
- [输入、合约及代码核验](../../outputs/runtime_checks/stage1_live_retest_20261209/run_20261209_234435/verification.json)
