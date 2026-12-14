# 图片检索 v4 优化与 MKG-Y 复测（2026-12-05）

> 2026-12-12 更新：参考图检索、参考像素条件及评分参考图附件已从项目中移除。当前 Stage 2 后直接进入 Stage 3；本文保留为历史问题或实验记录。

复用此前保存的 Stage 0–2 事实与选择，在相同三个实体上重新运行查询规划、Wikimedia 搜索与参考筛选，再复用这轮合法缓存验证短观察和 SDXL 生成。
数据集图片均为 masked_for_eval，未读取被遮蔽原图。Stage 4 关闭，不调用生成图评分或反思。

## 实现

- 程序从已选、非否定／不确定的目标属性建立候选词表；Qwen 只选 term_id，程序拼接查询和引用。
- 标题、来源页和描述由程序分配证据 ID；模型不再重写原文，跨候选证据不允许混用。
- 按候选独立校验，每张错误图最多修复一次，有效同批和前批结果保留。
- 身份、画面范围、媒介与视觉适用性分开；绘画留审阅，自动外观参考采用照片。
- 最终选择前单图复核，不提供标题／来源描述；对已知类型核对主要主体类别及描述一致性。
- 选中后再提取具体外观、忽略项与不确定项；拒绝模板短语，观察独立缓存。
- 缓存 image_retrieval_v4，参考策略 whole_subject_photo_verified_v2；恢复重新校验决策和图片哈希。

## 实测结果

| 实体 | 查询规划状态 | 下载候选 | 选中参考 | 生成模式 | 图片数 |
|---|---|---:|---|---|---:|
| Mount Fuji | planned | 5 | File:Mount Fuji from Mount Aino.jpg | image_conditioned | 1 |
| Buckingham Palace | planned | 5 | File:Buckingham Palace, London - April 2009.jpg | image_conditioned | 1 |
| Royal Palace of Turin | name_only_no_terms | 5 | File:Royal Palace (Turin) Facade.jpg | image_conditioned | 1 |

状态含义：planned 为模型选中消歧词；name_only_no_terms 表示没有非重复、可用的候选词，程序直接搜实体名称；
name_only_planned 为模型主动仅搜名称；name_only_fallback 才代表规划失败。

每个实体预算 1 张生成图；SDXL 768×768、20 步，参考强度 0.5，实际模式以生成元数据为准。
HTTPS 搜索使用本机 7897 代理，Qwen HTTP 保持直连，TLS 验证未关闭。

结果目录：outputs/mkgy_retrieval_v4_20261205/。review.html 可离线查看候选、选中图和生成图；
audit.json 核对图片哈希、引用协议、主体复核、真实 IP-Adapter 参数和评分关闭状态。

## 验证与限制

相关自动化测试 95 项通过，涵盖来源绑定、逐图修复、跨批保留、主体类别矛盾、观察缓存和恢复。
扩展检查为 117 项通过、1 项失败：tests/test_entity_pipeline.py 中的
test_split_real_pipeline_matches_serial_and_preserves_owned_preparation_logs，文本候选预算为 1，
旧测试规划配额为 5；改用 Git HEAD 的流水线实现也复现同一错误，与本次检索优化无关。

早期诊断分别保存在 direct_network_attempt、before_pixel_verification 和 boolean_only_verification、long_observation_attempt 子目录，
不属于最终版本结果。它们暴露了直连失败，以及 Qwen 的描述与判断布尔值矛盾，促成代理配置与主体类别检查。

这三个实体仅验证流程与已发现失败场景，不构成准确率或生成质量提升结论。来源 ID 证明可追溯，
主体类别一致也不能保证具体身份；模型仍可能误识别。未映射的实体类型不自动增加类别约束。观察使用 appearance_v4，限制长度并拒绝重复列表；旧长观察不复用。
单图复核增加推理开销；无法找到合法参考或观察失败时，生成元数据会明确记录基线回退。
