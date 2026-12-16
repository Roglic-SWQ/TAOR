# FB15k-237 独立参考素材获取

此工具单独处理原始缺图实体，执行精确 ID 对齐、直接关联文件获取和审阅报告生成。
收集步骤不调用模型；可选审核步骤使用已有 Qwen-VL 服务，不加载 Reranker、SDXL 或 IP-Adapter，
不写回数据集，不改变 Stage 0–4。审核区分外观参考候选、身份素材、场景示例、拒绝和不确定。
实际采用数量仍为零；外观参考候选也必须在实际生成前检查时期和提示词。

## 获取流程

1. 读取 `entities.txt`、原始标签和长描述，以及 `image_alignment` 中的图片索引和缺图清单。
   缺图清单与当前图片索引必须一致。默认处理全部缺图实体，本地当前为 244 个；
   不读取训练、验证或测试三元组，不读取未评分的生成描述。
2. 通过 Wikidata CirrusSearch 的 `haswbstatement:P646=<MID>` 查找条目，
   再读取条目声明，逐字确认非废弃的 `P646` 值等于原 Freebase MID。
   搜索结果本身不算 ID 证据；多匹配、无匹配、声明不符分别记录，不用名称猜选。
   重定向后的相同 QID 合并，消歧义条目不获取图片。
3. 保存条目 revision、`P646` 声明、全部语言的标签和别名、描述、跨语言页面链接，
   以及 `P31` 类型、国家、位置、日期等原始属性，供审阅身份和限定条件。
   本地标签可匹配任一语言的标签或别名，不要求 Commons 文件标题包含英文全名。
   标签不一致时提示人工核对，不覆盖原始标签，也不把外部属性追加到训练图谱。
4. 只获取条目直接声明的 `P18` 图片、`P154` 标志和 `P3383` 海报。
   同文件的不同属性声明合并；保留声明 ID、rank、限定条件和来源引用。
   默认每实体最多获取 3 个文件，清单同时保留全部直接关联文件，避免把截取的候选数当总数。
   `P373` Commons 分类只保存为线索；本版不展开分类、不做关键词搜索、不查询 `P180`。
5. 通过 Commons `imageinfo` 获取文件页、原图和缩略图 URL、原图 SHA1、作者、许可和描述。
   默认向 API 请求宽度 1024 的预览；API 可能返回更大的标准尺寸，实际尺寸单独记录。
   文件名使用下载内容的 SHA256。支持 `upload.wikimedia.org` 和当前的
   `thumb.wikimedia.org` HTTPS 图片地址及二者之间的重定向；最多 10 MiB，
   检查图片格式、最小边长 64、最多 2500 万像素。
   SVG 等源文件如果有可解码的 PNG 缩略图，可以保存缩略图，原始媒介信息仍保留。
6. 同内容图片只保存一份；单实体内重复候选标记 `duplicate_of`，保留不同来源链。
   收集完成时图像尚未执行视觉审核；加 `--review` 或运行独立审核入口后执行下述三层审核。

`exact_p646` 只表示 ID 声明对齐，不表示类型、主体或画面用途已经通过语义审核。
类型与关键属性在报告中展示，审核状态以 `reference_review` 和每个素材的 `review` 为准。
标志和海报单独标记为身份素材；`P18` 同样需要判断主体、媒介、清晰度和用途。

## 三层审核

1. **来源语义审核**：对照本地原始描述与 Wikidata 类型、描述、别名、关键属性判断是否同一实体。
   P646 声明本身不能代替语义证据。模型选择程序提供的证据 ID，程序还原原文和字符范围；
   不接受模型自拟的引句。未提供足够证据时为不确定，模型判断实体冲突时拒绝。
   v6 还要求通过结论同时引用两侧描述性证据及 `type_evidence_ids`，仅有名称不能通过。
   `entity_scope` 区分具体实例、类别、概念与未知；职业使用 `occupation`，物质类别使用 `object_class`。
   程序核对已识别的 P31 类型及类型标签，模型将职业当人物、音乐形式当作品等冲突降为不确定，
   保留模型原状态与程序原因。未映射类型不会凭名称补出本体层级。
2. **独立画面观察**：只向模型发送图片和观察任务，不发送目标名称、QID、文件名、说明或来源结论。
   记录主体、媒介、主体数量、可见细节和不能判断的信息。不能凭脸猜姓名、凭静态图推断声音或年代。
   画面另记录主体类别、彩色/黑白及面部可见程度；每条观察拆成结构化细节，包含类别、
   归属主体、可见程度、属性和时间范围。单张图的细节只描述拍摄时状态，不推断永久外观。
   透明图片先合成白底预览，避免黑色标志在黑色背景上不可见；原文件不变。
   同像素内容复用观察，后续用途审核仍按各自来源分别执行。
3. **用途审核**：结合目标、文件描述和声明限定条件、独立观察，判断主体关系、时间一致性和允许用途。
   输出 `appearance_reference`、`identity_material`、`scene_example`、`reject` 或 `uncertain`，
   按每条观察 ID 输出唯一的 `detail_permissions`：`allow`、`forbid` 或 `context_required`，
   分别表示可借鉴、禁止借鉴、需结合具体生成场景确认。不会从参考图新增图谱事实。
   用途审核的 `evidence_ids` 只引用文件标题、声明或描述的 S 编号；
   `subject_evidence_ids` 单独引用文件说明或对象名，程序将这些已选 ID 合并到文件来源引用中，
   保留原始响应和合并记录，不要求模型重复抄写同一引用；未知 ID 仍不能通过校验。
   `asset_time_evidence_ids` 与 `target_time_evidence_ids` 分别说明素材时期和目标时间约束。
   `detail_permissions.observation_id` 引用 V 编号，实体介绍不能替代图片主体来源证据。
   主体关系区分目标本体、目标局部、关联场所、代表性示例和无关主体；校园不直接视为组织本体。

程序对模型建议继续施加限制：

- 来源语义未通过、主体未知或年代冲突时，不批准外观参考；相关主体不能替代目标。
  本体判断还要求文件说明命中本地名称或任一语言的来源标签/别名；不命中时保留为不确定，
  不凭文件名或 P18 声明放行。名称命中只是必要的证据锚点，不能保证画面身份正确。
- 标志、海报不能充当真实外观；身份素材也要求画面确为标志或海报，普通照片不能借该用途绕过限制。
  地图、图解、职业、类别、概念以及关联场所的素材最多作为需场景确认的示例。
- 当前外观参考候选限于具体人物、地点或物体的清晰照片；画面主体类别必须匹配，人物要求单一主体。
  无主体或主体类别未知时不批准。程序检查主体数量与类别、面部细节与面部可见程度是否冲突；
  对预处理后的像素检查是否近似灰度，拦截黑白图的具体色相断言。
- 时间兼容必须分别引用素材与目标的时间证据。缺少任一侧时将有效状态降为 `unknown`，
  不批准外观参考；文件上传/修改时间不替代拍摄时间。现阶段时间引用只覆盖可识别年份，
  日期与描述的实际含义仍由模型审核，具体生成任务还需核对时期。
- 图片路径和 SHA256 必须通过校验。缺图、协议错误、未知证据 ID、超时等均撤销旧权限并记录失败。
- 完全相同的重复引用或文字项由程序去重，不改变内容；未知 ID、超长字段或缺字段仍拒绝。
- 仅有完整、通过程序限制的审核才能设置 `appearance_reference_approved=true`，
  其含义是外观参考候选，仍需后续具体生成任务核对。`auto_use_allowed` 始终为 false。

### 逐项细节权限

观察分为主体外观、服装与道具、背景、其他主体、光照与构图、文字与标志。
每条记录同时保存模型申请的权限和程序生效权限、限制原因，以及素材和目标时间证据 ID。
重复分配同一观察、遗漏观察、未知观察 ID，或同文细节得到冲突权限，都视为协议错误；
收到错误响应最多修复一次，未通过语义协议校验的响应不会进入可复用缓存。

程序只允许主体清晰可见的外观细节进入外观参考的 `allowed_details`。
服装、姿态、背景、摄影风格、光照和附带文字默认要求场景确认；其他人物、归属未知、
不清晰的细节禁止借鉴，面部细节还要求面部清晰可见。模型明确禁止的细节不会被程序升级。
身份素材仅允许借鉴主体文字和标志细节；场景示例及时间未知的素材需要后续任务确认。
`allowed_details`、`forbidden_details`、`context_required_details` 均从生效权限计算，
报告展示逐项权限、类别、归属、可见程度、适用时期和程序原因。

2026-12-15 起审核协议为 `reference_asset_review_v6`。v5 的自由文本观察和旧权限不转换为新授权；
下次审核所选实体时会归档旧结论并重新请求模型。离线缺少 v6 缓存时撤销所选实体的旧权限，
记录缓存缺失；不会把旧版通过状态当作新版通过。历史任务目录不在升级时自动批量重写。
新规则偏保守，缺少说明、类型或时间证据的素材会增加待确认数量。

审核通过不保证判断正确，模型可能误读画面或来源，应人工抽查正确率和误拒样本。
当前没有将审核通过素材送入 IP-Adapter 或任何图片生成流程。

## 使用

从项目根目录执行。使用现有 Python 环境即可，无需启动模型服务或分配 GPU。
此处指素材收集；可选审核需要可用的 Qwen-VL 服务，默认地址为 `http://127.0.0.1:12345/v1`。

先取 5 个实体，验证接口和审阅流程：

```bash
/mnt/data/LRJ/envs/kb/bin/python -B scripts/retrieve_fb15k237_reference_assets.py \
  --output-dir outputs/fb15k237_reference_assets_smoke --limit 5
```

获取全部原始缺图实体：

```bash
/mnt/data/LRJ/envs/kb/bin/python -B scripts/retrieve_fb15k237_reference_assets.py \
  --output-dir outputs/fb15k237_reference_assets
```

也可用重复的 `--entity-key /m/...` 选择少量原始缺图实体。
`--metadata-only` 只保存条目与文件元信息，不下载图片；该模式不会被算作已下载覆盖。
要改变候选上限、缩略图宽度或下载模式，使用新的输出目录，可以通过 `--cache-dir`
复用旧任务的 API 缓存。

审核已下载素材，不再次搜图或下载：

```bash
/mnt/data/LRJ/envs/kb/bin/python -B scripts/review_fb15k237_reference_assets.py \
  --output-dir outputs/fb15k237_reference_assets_smoke
```

如需收集后立即审核，在取图命令增加 `--review`。
两个入口均可用 `--qwen-endpoint` 指定现有服务；独立审核入口可用 `--timeout`、`--qwen-model`
配置模型调用。模型请求串行执行，收到协议错误最多修复一次，超时不立即重复提交。
本机 Qwen 使用已有服务支持的 `guided_json` 和 `lm-format-enforcer` 限定输出格式，
来源引用仍在程序内检查；格式约束不证明语义判断一定正确。
审核模型输出采用简短英文，避免当前服务约束解码中文字段时出现截断；报告的状态和栏目为中文。
来源审核分别输出 `local_evidence_ids`、`wikidata_evidence_ids` 与 `type_evidence_ids`，通过后由程序合并保存，
禁止只引用一侧材料就判定语义身份一致。
独立审核默认跳过输入和模型版本未变且审核完整的实体，失败实体再次运行会重试。
模型响应缓存绑定完整任务、证据、模型地址和预处理后像素；程序规则变化会重新计算准入结果，
仅在模型输入完全一致且响应仍满足当前结构与语义协议时复用旧响应；准入规则文件变化也会使实体审核失效。
`--offline` 只使用审核缓存，`--force` 重新调用模型并将旧结论存入 `review_history/`。
`--offline` 与 `--force` 不可同时使用。

断点恢复、重试失败实体和离线恢复：

```bash
/mnt/data/LRJ/envs/kb/bin/python -B scripts/retrieve_fb15k237_reference_assets.py \
  --output-dir outputs/fb15k237_reference_assets_smoke --resume --retry-failed
/mnt/data/LRJ/envs/kb/bin/python -B scripts/retrieve_fb15k237_reference_assets.py \
  --output-dir outputs/fb15k237_reference_assets_smoke --resume --offline
```

恢复时沿用原范围和配置，输入文件 SHA256 变化会被拒绝。
已有图片先核对哈希，缺失或损坏时重新获取；`--retry-failed` 重试接口失败、下载失败和部分失败。
未匹配实体不会自动重新搜索；需要重新获取全部选择范围时使用 `--resume --refresh`。
`--offline` 缺缓存时记录错误，不伪装成“无对应实体”，并且不访问网络。

API 请求默认串行、间隔 0.5 秒；HTTP 429 和临时服务错误会有限重试，遵循 `Retry-After`。
默认使用官方建议的 `maxlag=5`；可用 `--maxlag` 配置所接受的同步延迟秒数。
共享服务持续限流、不可用或同步延迟超标时，保存进度并结束当前收集，不逐实体重复冲击接口；
稍后使用 `--resume --retry-failed` 继续。
通过标准 `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY` 环境变量使用代理。
`--timeout`、`--retries`、`--request-interval` 控制请求预算。
退出码：0 表示收集结束且无接口/素材获取失败，1 表示存在这些失败，2 表示配置或输入错误。
未找到对应项属于覆盖结果，并不等于程序失败。

## 输出

| 文件 | 内容 |
| --- | --- |
| `review.html` | 本地可打开的审阅报告，支持名称/MID/QID 搜索和状态筛选 |
| `summary.json` | ID 对齐、有直接关联文件、有本地图片、内容去重等独立统计 |
| `coverage.csv` | 逐实体结果、候选数、下载数、耗时和错误 |
| `manifest.jsonl` | 全部已处理实体的机器可读清单 |
| `entities/m_<ID>.json` | 逐实体检查点、原始描述、来源链、别名、属性和失败记录 |
| `assets/<SHA256>.<扩展名>` | 校验后的图片预览；同内容只保存一次 |
| `http_cache/api/` | 原始 API 响应及请求 URL、抓取时间 |
| `http_cache/downloads/` | 下载 URL＋源文件版本到图片 SHA256 的索引 |
| `review_cache/` | 审核响应、提示词、证据 ID、调用模型及网络/协议修复记录；按输入和像素哈希绑定 |
| `review_history/` | 重新审核前保留的旧实体结论 |
| `run_config.json` | 输入哈希、选择范围及获取参数 |

`summary.json` 分别统计收集覆盖、审核完成、用途分布和外观参考候选数；
审核耗时单独计入 `review_seconds`，不会混入原下载耗时。
覆盖率只能说明素材取得情况，不能代替人工标注后的正确率、误接受率或后续生成收益。
当前没有将该模块接入图片生成，也没有恢复旧版参考图参数。

## 官方接口依据

- [Freebase ID（P646）](https://www.wikidata.org/wiki/Property:P646)
- [Wikidata 属性查询语法](https://www.wikidata.org/wiki/Help:WikibaseCirrusSearch)
- [Wikibase API](https://www.mediawiki.org/wiki/Wikibase/API)
- [图片（P18）](https://www.wikidata.org/wiki/Property:P18)
- [标志（P154）](https://www.wikidata.org/wiki/Property:P154)
- [海报（P3383）](https://www.wikidata.org/wiki/Property:P3383)
- [Commons 文件信息 API](https://www.mediawiki.org/wiki/API:Imageinfo)
- [API 请求规范](https://www.mediawiki.org/wiki/API:Etiquette)
- [Wikimedia 缩略图域名迁移](https://phabricator.wikimedia.org/T427465)
