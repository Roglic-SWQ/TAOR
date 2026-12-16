"""Build three readable artifacts from the frozen audit materials; no inference calls."""
import base64
import html
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / "report_materials.json").read_text())
STEM = "图片素材审核机制与8张样本分析报告"
B = []


def heading(text, level=1):
    B.append(("heading", (text, level)))


def para(text):
    B.append(("para", text))


def quote(text):
    B.append(("quote", text))


def bullets(items):
    B.append(("bullets", items))


def table(headers, rows, widths=None):
    B.append(("table", (headers, rows, widths)))


ZH = {
    "allow": "可借鉴", "forbid": "禁止", "context_required": "需结合任务确认",
    "uncertain": "待确认", "reject": "不准入", "pass": "来源语义通过",
    "appearance_reference": "外观参考", "scene_example": "场景示例",
    "identity_material": "身份/标识素材",
    "person": "人物", "place": "地点", "organization": "组织",
    "work": "作品", "concrete_object": "具体实物", "occupation": "职业",
    "object_class": "物体/物质类别", "abstract_concept": "抽象概念",
    "individual": "具体实例", "class": "类别", "concept": "概念", "unknown": "未知",
    "photograph": "照片", "logo": "标志", "diagram": "图解",
    "building": "建筑", "text": "文字", "scene": "场景",
    "one": "单个", "multiple": "多个", "clear": "清楚",
    "color": "彩色", "monochrome": "单色/黑白", "not_visible": "不可见",
    "not_applicable": "不适用", "compatible": "模型判兼容", "mismatch": "时期冲突",
    "exact_target": "目标本身", "explicit_caption": "文件说明明确绑定",
    "example": "类别实例/示例", "target_part": "目标的一部分",
    "associated_place": "关联地点", "related_subject": "其他关联主体",
    "subject_appearance": "主体外观", "clothing_accessory": "服饰/配件",
    "background": "背景", "other_subject": "其他主体",
    "lighting_composition": "光线/构图", "text_symbol": "文字/符号",
    "main_subject": "主要主体", "face": "面部", "shape": "形状",
    "capture_only": "仅图像记录时点", "pose": "姿态",
}

REASONS = {
    "identity_material_requires_symbolic_media": "模型申请了身份/标识用途，但图片不是标志或海报",
    "source_semantics_not_passed": "来源的实体类型/范围未通过程序约束",
    "temporal_conclusion_not_grounded": "模型的时期结论缺少符合当前规则的两侧时间引用，程序改为未知",
    "exact_subject_not_grounded": "明确目标的结论缺少命中目标名称的文件说明证据",
    "material_not_admitted": "素材整体待确认，细节不能直接放行",
    "detail_not_clearly_on_target": "细节不清楚或归属其他/未知主体，禁止向目标迁移",
    "detail_period_requires_context": "时期未知/不兼容或观察时期未知，须结合任务确认",
}


def z(value):
    return ZH.get(value, value)


def reason(value):
    if value.startswith("source_type_conflict:"):
        return value + "：P31 类型约束与模型实体类型/范围冲突"
    return value + "：" + REASONS.get(value, "见策略代码")


def joined(values):
    return "、".join(values) if values else "无"


def evidence_text(entry, limit=None):
    text = entry["text"]
    if entry["kind"] == "wikidata_attribute":
        try:
            value = json.loads(text)
            text = json.dumps({
                "property": value.get("property"), "value": value.get("value"),
                "qualifiers": value.get("qualifiers")
            }, ensure_ascii=False)
        except ValueError:
            pass
    if limit and len(text) > limit:
        return text[:limit] + "……〔节选；全文见随附材料 JSON〕"
    return text


NOTES = {
    1: [
        "可见的是人物及其服装、手持物和表情。模型把格子衬衫、烟斗、戒指、摄影环境等全部填为 face，字段合法但属性含义错误；面部可见检查无法拦住这种错标。",
        "另一个需核对的视觉事实是 holding a pipe：原图手持物更像雪茄，未见典型烟斗斗钵，模型存在误读嫌疑。原始观察保留在表中，但不能因角色常用道具的解释就接受该名称。",
        "smiling 与 unknown facial expression 同时出现，in a studio setting 与 unknown studio setting 同时出现。当前程序没有对自由文本做语义矛盾校验。",
        "来源明确是演员扮演 Archie Bunker 的剧照。角色服装、道具、表情属于这次拍摄，不能自动成为演员跨时期的固定特征；模型给出的“常见表情/角色一致”理由不是额外视觉证据。",
        "模型申请 identity_material，程序因此拦在媒介用途检查。当前结果不是“人物认错”，也不是由黑白检测直接造成的拒绝。可探索受时期和角色约束的外观候选，但尚未重新批准。",
        "图像肉眼呈黑白效果，程序却判 color：最大通道差 19，但 99.9 分位差为 0，通道差超过 2 的像素仅约 0.00225%。当前最大值阈值容易被极少量压缩噪点影响。",
        "时期 compatible 只引用 1975 年文件时间和 1924 年出生日期；这不能证明目标任务所需年代、年龄或角色版本均匹配。",
    ],
    2: [
        "Presenter-GB 在来源里是职业类别。模型给出 occupation/individual，程序利用 media profession 和 position 两条 P31 约束将来源结论降为待确认。",
        "图片是主持人与军官访谈，不能把某个人的外貌定义为职业的外貌。更合适的研究方向是明确角色归属的职业活动示例，当前程序并未批准该用途。",
        "8 条观察几乎只抄屏幕/器材文字，Good Morning Live 反复出现；缺少谁采访谁、人物位置、服装和动作等有效观察。背景可见 NECN，模型的 NEC 有漏字嫌疑；PANASONIC 也需对照原图核对，不能当作已确认 OCR。",
        "limitations 中出现“伴奏、声音、未见乐器”等与本图关系弱的套话，说明结构合法并不保证内容相关。",
        "模型给出时间兼容，但没有目标侧时间引用，程序改为 unknown。素材的 2007 年拍摄时间不能单独解决职业活动的目标语境。",
    ],
    3: [
        "目标是无伴奏歌唱这一音乐形式/概念，模型却给 work/individual。music genre 与 musical form 的 P31 约束拦住了该实例化错误。",
        "合唱照片能支持“多人歌唱场景”的待核对描述，静态照片不能证明没有伴奏。模型 limitations 的 no accompaniment 不是可靠的图像结论。",
        "白花被标为 text_symbol，蓝色乐谱被放入 clothing_accessory；字段类别与实际对象不一致，会削弱后续规则的精度。",
        "指挥被模型归为 other_subject，且仍申请 allow；程序将这一条改为 forbid。这是本批次唯一由程序新增的禁止项，并不等于人工确认指挥在所有场景中都应被排除。",
        "若后续要作为概念示例，需要额外依据确认演出性质，并把服装、教堂、花和乐谱留在场景层，不能写成 A cappella 的固有外观。",
    ],
    4: [
        "来源的 object_class/class 合理；图片是碳水化合物分类图解。它既不是某个具体物体的实拍，也不属于当前 identity_material 所需的标志/海报。",
        "模型仍申请 identity_material，程序将其降为待确认。可讨论单列“知识图解/教学示意”用途，但当前没有这样批准。",
        "图中单词及层级、连线应分别核对。模型提取的一串文字不能直接变成化学知识或图谱边；若擅自添加 e.g. 等关系前缀，还可能改变原图层级含义。",
        "时间证据 DateTimeOriginal 的正文明确是 6 July 2008 (upload date)。当前资格判断只看字段名和年份，仍把它列为素材时间候选，不能据此称为内容创作/拍摄时间。",
        "模型说 monochrome，程序像素结果是 color。当前校验不是双向判定，程序并未因此生成冲突原因。应按图解自身的颜色用途处理，而非推断真实物体颜色。",
    ],
    5: [
        "来源是伦敦 Brixton 地区，图片呈现该地区的一处街景。更精确的主体关系应讨论 target_part/场景，而不是默认把街景当地区完整固定外观。",
        "6 条颜色只有 red、white、black 等孤立词，没有绑定公交车、招牌、建筑或其他对象。即使颜色真实，也不足以用于可靠的细节迁移。",
        "模型理由写到时间兼容，但结构化 temporal_status 是 unknown，且没有目标时间引用。解释文字与枚举不一致；最终报告应以程序生效字段为准。",
        "地铁文字、车辆、行人、天气和店铺具有时间与局部语境，不能因文件属于 Brixton 就自动认为当前任务必须出现这些内容。",
        "本例从基线外观参考变为待确认，直接触发项仍是模型误申请身份/标识用途；不能只把结果解释成地点照片本身不合格。",
    ],
    6: [
        "来源实体是大学组织，照片实际呈现主楼和校园。组织、建筑、校区之间的关系应显式区分；建筑并不是组织抽象身份的全部外观。",
        "盲观察输出 8 次完全相同的 Moscow State University，并统一标为主体外观/text，没有提供塔楼、尖顶、色彩、环境等可用细节。重复占满预算是明显的有效信息损失。",
        "代码中的盲观察请求没有提供目标名称。模型仍命名该大学可能来自自身识别能力或记忆，不能仅凭输出名称断言发生提示词泄露；但名称识别仍不能替代可见外观描述。",
        "limitations 存在重复、夹杂中文和尾部不完整表述，并笼统否认周边城市景观信息。应逐句人工核对，不能把 limitations 自动当成可靠限制知识。",
        "compatible 引用 2015 年照片时间和 1755 年建校日期，证明不了具体楼宇版本或目标年代。程序因非标识照片却申请身份用途而待确认，时间缺陷没有成为本次首要原因。",
    ],
    7: [
        "来源把 Fox Searchlight Pictures 识别为 organization/class 且仍通过，显示当前 P31 约束覆盖有限，尚未覆盖这些公司类型的实例/类别范围。",
        "文件说明明确写 Fox Broadcasting Compny，目标却是 Fox Searchlight Pictures；FOX STUDIOS 字样不够证明它就是目标公司。现有证据也不足以在报告中断言两者完全无关。",
        "模型给 exact_target/explicit_caption，但选中的说明没有目标名称锚点，程序以 exact_subject_not_grounded 拦住。由于采用顺序返回，后面的照片/标识用途问题不一定继续列出。",
        "观察是 FOX STUDIOS、MOTOR GATE 1 和反复出现的 STOP，文字却都标 attribute=shape。缺少建筑形态、道路和环境信息，文字类别的后续限制也可能被错标影响。",
        "优先补查的是片场与目标公司的准确关系和目标年代，而不是放宽名称规则。若确认是关联地点，应记录为关联场景，不能替代公司本身。",
    ],
    8: [
        "这是本批次唯一保留 identity_material 的图片，但所有细节仍未放行；身份素材候选不代表可以自动使用，也不代表所有年代可用。",
        "文件说明为 Logo used since 2023.，P154 声明还带 P580=2023 起始限定。目标采用旧名 Fox Searchlight Pictures，必须明确任务时期/品牌版本，不能用公司 1994 年成立日期代替版本匹配。",
        "SEARCHLIGHT 和 PICTURES 被标为 subject_appearance/shape，而非 text_symbol。即使未来时间匹配，此类别错标仍会影响身份素材的细节放行。",
        "模型把 black 归为 background 并主动申请 forbid，程序保留这个 forbid。它是第二条禁止项，但不是程序新发现的禁止；不能把两条 forbid 都计作程序新增拦截。",
        "报告显示的是模型实际输入预览：透明图已合成到白底。black 的归属应核对为字形颜色还是背景；不能把透明背景解释成原图固有白色背景。",
        "最合适的下一步是确定这次任务的目标品牌和时间范围，再人工核对文字、字形与颜色；本报告不据此重新授权该图。",
    ],
}

GLOSSES = {
    "a man": "一名男性", "wearing a plaid shirt": "穿格子衬衫",
    "smiling": "微笑", "holding a pipe": "手持烟斗",
    "with a ring on his finger": "手指戴戒指", "in a studio setting": "位于摄影棚/演播室环境",
    "GOOD MORNING LIVE": "节目字样 GOOD MORNING LIVE", "Good Morning Live": "节目字样 Good Morning Live",
    "NEC": "模型读为 NEC，待核对", "PANASONIC": "PANASONIC 字样",
    "choir members": "合唱团成员", "maroon shirts": "栗红色衬衫", "black pants": "黑色裤子",
    "blue music sheets": "蓝色乐谱", "white flowers": "白花", "architectural columns": "建筑立柱",
    "church interior": "教堂内部", "choir director": "合唱指挥",
    "Carbohydrates": "碳水化合物", "e.g.: Sucrose, Maltose": "模型转写：例如蔗糖、麦芽糖",
    "Disaccharides": "二糖", "e.g.: Starch, Glycogen, Cellulose": "模型转写：例如淀粉、糖原、纤维素",
    "e.g.: Trioses": "模型转写：例如丙糖", "e.g.: Pentoses": "模型转写：例如戊糖",
    "e.g.: Monosaccharides": "模型转写：例如单糖", "e.g.: Hexoses": "模型转写：例如己糖",
    "underground": "地铁字样", "bus": "公交相关字样/读数",
    "red": "红色，未绑定对象", "white": "白色，未绑定对象",
    "black": "黑色", "green": "绿色，未绑定对象", "yellow": "黄色，未绑定对象", "blue": "蓝色，未绑定对象",
    "Moscow State University": "莫斯科国立大学（名称识别，不是外观细节）",
    "FOX STUDIOS": "FOX STUDIOS 字样", "MOTOR GATE 1": "MOTOR GATE 1 字样",
    "STOP": "STOP 字样", "SEARCHLIGHT": "SEARCHLIGHT 字样", "PICTURES": "PICTURES 字样",
}

heading(M["title"])
para("审核版本：" + M["version"] + "｜报告日期：2026 年 12 月 15 日｜时间均采用 Asia/Shanghai（UTC+8）")
para("本报告依据本地源码、已保存的模型响应与程序生效结果、8 张图像输入预览编写。范围是独立图片搜索/采集模块的实体一致性和参考使用审核；不属于违法内容、版权或人脸隐私的综合审核。报告整理阶段没有追加模型调用，也没有更改审核规则。")
para("核心发现：7 个实体、8 张图片全部完成流程，但最终为 7 张待确认、1 张身份/标识素材候选；0 张外观参考、0 条直接可用细节。保守闸门发挥了作用，同时模型用途选择、观察内容质量、时间语义和类型覆盖仍存在明显缺口。")
table(["指标", "本次实测"], [
    ["模型申请的素材用途", "8/8 均为 identity_material"],
    ["程序生效用途", "uncertain 7；identity_material 1；appearance_reference 0；scene_example 0"],
    ["逐条观察", "57 条：模型申请 allow 56 条、forbid 1 条"],
    ["程序生效细节", "context_required 55 条；forbid 2 条；allow 0 条"],
    ["自动使用与生成接入", "8/8 auto_use_allowed=false；本模块未接入生成链路"],
    ["流程/证据完整性", "7 个实体 reviewed；最终 review_error 0；8 张下载文件哈希验证通过"],
    ["样本定位", "有意挑选的多类型诊断样本，不是随机样本；不能据此计算总体准确率"],
], [4, 13])
para("阅读顺序建议：先看第 4 节总表，再按图片看第 5 节；每例都把“模型建议”“程序结论”“分析备注”分开。英文模型原话和重复观察均保留，便于检查模型是否实际看清和规则为何拦截。")

heading("1. 报告口径与当前能力")
table(["术语/字段", "准确含义"], [
    ["reviewed", "模型请求、协议检查和程序策略已完成，不等于图片内容正确或已批准使用。"],
    ["来源 pass", "本地实体说明与 Wikidata 描述/类型在当前规则下可接受，不证明图中每个像素就是目标。"],
    ["appearance_reference", "可作为具体实体外观参考的素材候选，仍受细节权限、时期和后续使用语境限制。"],
    ["scene_example", "表现类别、概念、活动或局部场景的例子，不定义抽象实体的固定外观。"],
    ["identity_material", "与目标明确关联的标志/海报身份素材候选，不等于具体实体外观或自动使用权限。"],
    ["uncertain / context_required", "分别是素材整体待确认、某项细节需结合目标任务确认；不宜解释为确认错误。"],
    ["forbid / allow", "细节的当前禁止/可借鉴权限。allow 也是有证据和时期范围的细节权限，不等于 auto_use_allowed。"],
], [4, 13])
para("当前结构能描述照片、标志、海报、图解、地图等媒介，以及人物、地点、组织、职业、类别、概念等实体。能否进入某用途，要同时满足来源、主体关系、清晰度、媒介和时间条件。当前程序没有通用的图片事实真值裁判，也没有完整的实体本体推理。")

heading("2. 实际审核链路与模型能看到什么")
table(["步骤", "实际输入与处理", "主要限制"], [
    ["采集和身份对齐", "精确核对 Wikidata P646 与本地 MID；直接读取 P18 图片、P154 标志、P3383 海报；保留原始声明和 Commons 元数据。", "精确 ID 对齐证明实体记录关联；P18/P154 挂接不直接证明当前照片用途和目标时期。"],
    ["图像准备", "检查文件路径/哈希；EXIF 方向矫正；透明图合成白底；缩略到不超过 1024 像素；转换为 PNG 供模型观察。", "本报告插图为准备后的输入预览。白底可能是预处理结果，不是原素材背景事实。"],
    ["来源语义 source_semantics", "只读文本：本地说明、Wikidata 描述/别名/类型/属性等，输出 family、scope、来源结论与证据引用。", "不看图。要求引用本地描述及 Wikidata 描述/类型，不允许只靠名称相似。"],
    ["盲观察 blind_visual_observation", "看图和通用观察指令；不提供目标名称、QID、文件标题或来源判定。输出媒介、主体、可见性、颜色、面部和最多 8 条结构化观察。", "仍是同一 Qwen2-VL 模型；“不提供目标名”不等于模型不会自行识别地标或标志。"],
    ["用途 reference_usage", "只读来源判定、文件证据和上一步视觉描述，申请素材用途并逐条给 V 证据分配权限。", "该步骤不再次看图；错误或遗漏的盲观察会被传递。"],
    ["程序约束与报告", "验证结构/引用、类型约束、主体证据、时间证据、媒介、颜色/面部冲突；分别计算素材决策与逐条细节权限，写入检查点。", "按顺序短路返回，program_reasons 通常不是所有问题的完整清单；不会自动改选任意替代用途。"],
], [3, 7, 7])
para("三项任务均由 Qwen/Qwen2-VL-7B-Instruct 完成，temperature=0；source/blind/use 的 max_tokens 分别为 1100/2400/1800。使用 JSON Schema 与 guided_json 约束输出，并进行程序侧校验。这是任务分离，不是三个独立模型交叉投票。")
para("每条观察包含 text、category、subject、visibility、attribute、temporal_scope；用途阶段必须恰好覆盖全部 V ID。结构检查可以证明字段/引用合规，不能证明“面部、服装、文字”等类别的语义标注正确。")
para("S 编号属于某个实体/资产的来源证据，V 编号属于某张图片的视觉观察；编号不是全局唯一。报告的引文应连同案例编号使用。完整证据及已保存结果见 report_materials.json 与原始实体检查点。")

heading("3. 程序闸门、优先级与现有边界")
heading("3.1 素材准入顺序", 2)
bullets([
    "先检查时间结论是否引用了素材侧与目标侧的合格证据；不足时将 compatible/mismatch 改为 unknown。这里主要验证证据资格，不是完整时间区间演算。",
    "来源非 pass 先阻断；再处理主体冲突/未知/关联主体，随后要求文件说明证据。exact_target 还需 explicit_caption，并命中目标名称/别名锚点。",
    "再检查视觉矛盾、主体数量/类别、清晰度和已确认时期冲突。",
    "申请 appearance_reference 时，标志/海报改为身份素材，类别/概念/局部/关联地点/图解等改为场景示例；具体外观还要求实例级人物/地点/实物、清楚照片、匹配可见主体，人物需单一主体且时期兼容。",
    "申请 identity_material 时，实际媒介必须是标志/海报且指向确切目标。普通照片或图解申请此用途会待确认。当前不会自动把错误申请改选为另一个合适用途。",
    "外观候选若最终没有一条 allow，仍降为待确认；所有路径都不授予 auto_use_allowed。",
])
heading("3.2 细节权限顺序", 2)
para("程序按下列顺序限制每条观察；原先为 forbid 的条目不会被升级。整体拒绝→全部 forbid；细节不清楚/未知归属/其他主体→forbid；面部不可见却描述面部→forbid；整体 uncertain→context_required；时间不足→context_required；场景示例、背景、身份素材的非文字符号、非核心外观等继续受限。allowed_details 只从最终 allow 派生。")
para("因为采用顺序判断，程序可能只记下 material_not_admitted，而未继续给出该细节的背景/时间问题。反过来，保留原模型 forbid 时也可能追加时间原因；不能据原因列表把该 forbid 归功于新的程序识别。")
heading("3.3 类型、时间、像素与协议的边界", 2)
table(["方面", "当前已做", "尚未解决"], [
    ["P31 类型", "对 human、职业、音乐形式、化学类别、电影等少数 QID/精确英文类型设硬约束；检查全部已采集 P31。", "不是 P279 本体闭包。公司类型等未覆盖时仍依赖模型；Fox organization/class 本次通过。"],
    ["时间证据", "识别 1000—2999 年；素材侧接收 DateTimeOriginal、含年份的 ImageDescription、带时间限定的媒体声明；目标侧接收含年份的本地描述及出生/死亡/成立/解散/发表属性。", "字段名/年份资格不等于事件语义正确；上传时间可混入；没有完整版本有效区间比较。采集端目前没有收 P570、P576，审核器虽能识别也常无可用数据。"],
    ["像素与观察矛盾", "以最大 RGB 通道差≤2 判单色；单色图配彩色/色相断言及不可见脸部配面部观察时拦截。", "最大值对少量噪点敏感；色相词表有限，且只检查 attribute=color，属性错填可漏检；不是双向颜色真值验证。"],
    ["结构/引用", "字段枚举、S/V 引用范围、逐条覆盖、重复矛盾权限等校验；保留原始响应及协议归一化记录。", "相同权限的重复观察没有有效去重；存在的证据 ID 不代表引文确实支持结论；自由理由可能矛盾或截断。"],
    ["缓存", "新键绑定完整任务输入、提示、Schema、模型/地址、系统指令、预处理像素；实体签名含审核和策略实现哈希；旧 v5 结果不能直接当 v6 授权。", "旧缓存兼容查找核对任务提示/版本、模型/地址和像素，并按当前 Schema/策略重验，但未独立比较 SYSTEM；仍需区分失败历史、代码快照和缓存命中耗时。"],
], [2.7, 6.6, 7.7])
para("本次执行中收紧了来源引用枚举，避免模型只选标签；还把模型已显式选入 subject_evidence_ids、却漏写到冗余 evidence_ids 的合法引用同步进去，并记录归一化。该修正不新增、猜测或丢弃来源证据。请求收到不合协议响应时最多进行一次纠正；超时等运行错误保留记录，不能计作审核结论。")

heading("4. 8 张图片总览与结果解释")
rows = []
for c in M["cases"]:
    r = c["asset"]["review"]
    n = Counter(x["permission"] for x in r["detail_permissions"])
    rows.append([
        str(c["number"]) + " " + c["label"],
        z(r["visual"]["media_kind"]),
        z(c["baseline_asset"].get("review", {}).get("decision", "unknown")),
        z(r["decision"]),
        str(n["context_required"]) + " 需确认 / " + str(n["forbid"]) + " 禁止",
        joined(r["program_reasons"]),
    ])
table(["样本", "媒介", "v5 保存结论", "v6 生效结论", "细节", "首要程序原因"], rows, [3.2, 1.1, 2, 2, 2.3, 6.4])
para("7 张待确认的直接原因分布：4 张申请身份素材但媒介不符（1、4、5、6），2 张来源类型冲突（2、3），1 张片场缺少确切主体证据（7）；第 8 张保留身份候选。这是首要阻断原因分组，不能代替对全部问题的检查。")
para("v5 列仅用于定位变化，不能视为真值或旧版准确率。此次同时改变了提示、结构、模型重跑和程序规则，样本也非随机；因此不能从前后差异推断某一条改动的独立效果。本次最明确的证据是：最终权限受到约束，但原始观察和模型用途选择仍需改进。")

heading("5. 每张图片的审核细节")
para("下列“模型原话”保留英文、重复和不完整尾句；中文说明属于报告分析。来源描述较长时会明确标注节选；主体说明及时间证据按已保存内容引用，属性时间条目仅省略 statement_id 等溯源包装，完整值仍在材料 JSON。")
for c in M["cases"]:
    n = c["number"]
    a = c["asset"]
    r = a["review"]
    s, v, u = r["source"], r["visual"], r["usage_review"]
    suffix = "｜片场照片" if n == 7 else "｜标志" if n == 8 else ""
    heading("5." + str(n) + " " + c["label"] + suffix, 2)
    B.append(("image", (c["image_path"], "图 " + str(n) + "：模型实际输入预览；源文件：" + a["commons"]["title"])))
    table(["检查项", "记录"], [
        ["实体与文件", c["entity_key"] + " → " + c["alignment"]["qid"] + "\n" + a["commons"]["title"]],
        ["来源类型/范围", s["entity_family"] + " / " + s["entity_scope"] + "；程序：" + z(s["status"])],
        ["来源引用", "本地 " + joined(s["local_evidence_ids"]) + "；Wikidata " + joined(s["wikidata_evidence_ids"]) + "；类型 " + joined(s["type_evidence_ids"])],
        ["盲观察总览", "媒介 " + v["media_kind"] + "；主体 " + v["main_subject"] + "；类别 " + v["subject_category"] + "；数量 " + v["subject_count"] + "；可见性 " + v["visibility"] + "；面部 " + v["face_visibility"]],
        ["颜色", "模型 " + v["color_mode"] + "；程序像素判定 " + v["pixel_color_mode"]],
        ["主体绑定建议", u["subject_relation"] + " / " + u["subject_binding"] + "；主体证据 " + joined(u["subject_evidence_ids"])],
        ["时间建议 → 生效", u["temporal_status"] + " → " + r["temporal_status"] + "；素材引用 " + joined(u["asset_time_evidence_ids"]) + "；目标引用 " + joined(u["target_time_evidence_ids"])],
        ["用途建议 → 生效", u["decision"] + " → " + r["decision"]],
        ["有效权限", "allowed_details=[]；auto_use_allowed=false；appearance_reference_approved=false"],
    ], [3.7, 13.3])
    para("来源阶段模型理由（原话）：")
    quote(s["reason"])
    ev = {e["id"]: e for e in c["source_evidence"]}
    types = [e for e in c["source_evidence"] if e["kind"] == "wikidata_type"]
    para("来源中的全部 P31 类型证据：" + "；".join(e["id"] + " " + e["text"] for e in types))
    sample_ids = s["local_evidence_ids"][:1] + s["wikidata_evidence_ids"][:1]
    table(["来源描述示例", "已引用内容（较长则节选）"], [
        [i + " / " + ev[i]["kind"], evidence_text(ev[i], 700)] for i in sample_ids
    ], [3.7, 13.3])
    para("用途阶段模型理由（原话）：")
    quote(u["reason"])
    selected = set(u["subject_evidence_ids"] + u["asset_time_evidence_ids"] + u["target_time_evidence_ids"])
    extra = [e for e in c["source_evidence"] if e["kind"] == "asset_statement" and e.get("has_time_qualifier")]
    evidence_rows = []
    for e in c["source_evidence"]:
        if e["id"] not in selected and e not in extra:
            continue
        role = []
        if e["id"] in u["subject_evidence_ids"]:
            role.append("模型主体引用")
        if e["id"] in u["asset_time_evidence_ids"]:
            role.append("模型素材时间引用")
        if e["id"] in u["target_time_evidence_ids"]:
            role.append("模型目标时间引用")
        if e in extra:
            role.append("已采集的带时限媒体声明")
        label = e["id"] + " / " + e["kind"] + " / " + e.get("field", e.get("property", ""))
        if "target_name_match" in e:
            label += "\n名称锚点=" + str(e["target_name_match"]).lower()
        evidence_rows.append([label + "\n" + joined(role), evidence_text(e)])
    table(["主体/时间证据", "保存内容"], evidence_rows, [5, 12])
    para("程序最终原因：" + ("；".join(reason(x) for x in r["program_reasons"]) if r["program_reasons"] else "无额外素材级原因；不代表细节已放行。"))
    para("全部逐条观察与权限（每条保留，不对模型重复内容做事后合并）：")
    details = []
    for d in r["detail_permissions"]:
        observation = d["text"] + "\n释义：" + GLOSSES.get(d["text"], d["text"])
        observation += "\n分类 " + d["category"] + "；属性 " + d["attribute"]
        observation += "；归属 " + d["subject"] + "；可见性 " + d["visibility"]
        observation += "；时期范围 " + d["temporal_scope"]
        decision = d["requested_permission"] + " → " + d["permission"]
        decision += "\n" + "；".join(reason(x) for x in d["program_reasons"])
        decision += "\n模型申请理由：" + d["reason"]
        details.append([d["id"], observation, decision])
    table(["观察", "模型观察原文与结构标注", "模型申请 → 程序生效 / 原因"], details, [1.2, 7.3, 8.5])
    para("模型列出的限制（原话，未经本报告认定为正确）：")
    bullets(r["limitations"])
    para("分析备注与建议核对点（不是新的使用授权）：")
    bullets(NOTES[n])
    para("原始检查点：" + c["checkpoint_path"])
    B.append(("raw", c))

heading("6. 这次实测证明了什么、还不能证明什么")
bullets([
    "已经验证：下载文件校验、审核签名、逐条权限覆盖及程序约束能走通；旧有外观/身份结论不会不加检查地沿用。本批次没有自动使用或外观许可。",
    "模型层面的缺口可直接观察到：8 张一律申请身份用途；重复文字占据观察预算；多处属性/类别错标；自由理由、限制字段与结构枚举有矛盾或不完整内容。尚不能据此确定是单一提示、模型能力、解码约束还是输入内容造成，需对照实验。",
    "程序层面的缺口可从代码与样本交叉确认：类型硬约束覆盖有限；年份存在检查不能保证时间语义；RGB 最大值对噪点敏感；短路返回隐藏后续问题；错误用途申请可能造成可用候选被过早搁置。",
    "0 条 allow 表示本次权限保守，不代表误放率已达到零，也不代表全部图片没有利用价值。没有人工真值集，不能给出准确率、召回率、漏审率或误杀率。",
    "“指挥”由 allow 改 forbid 是一个程序新增拦截；标志的 black 是保留模型 forbid。应分开统计模型主动拒绝与规则新增限制。",
    "本次没有评估下游生成效果、实体补全准确率或用户实际使用收益；不能把完成审核直接当作任务质量提升。",
])

heading("7. 后续优化建议与可验证的验收点")
table(["优先级", "建议", "验收方式"], [
    ["P0", "让程序先按媒介、实体范围和主体关系给出候选用途，再让模型选取；保留不确定状态。普通照片不能申请身份用途，概念/职业不进入实体固有外观。", "用本批次回归：消除 8/8 一律 identity_material 的异常；每张改用都需仍满足主体与时期证据，不靠自动放宽门槛。"],
    ["P0", "观察改为原子事实，归一去重；颜色绑定具体对象，文字与外观分开，衣物/道具/表情用正确属性；拒绝空泛标签占满观察预算。", "统计重复率、每图有效事实数、对象绑定率、类别/属性人工一致率；莫斯科与片场不能再由重复名称/STOP 充满 8 条。"],
    ["P0", "时间证据显式区分拍摄、上传、创作、发表、成立、有效起止；补采 P570/P576，优先使用媒体声明时限；目标任务必须能传入年代/版本。", "上传日期不能通过拍摄时间校验；1994 成立不能证明 2023 标志适用旧时期；测试已知冲突区间是否必定不放行。"],
    ["P1", "扩展类型与范围约束，显式维护组织—公司—校园—建筑—关联地点关系；仅在证据支持时补充有限本体关系。", "Presenter、A cappella 保持正确范围；Fox 公司为实例级组织；校园照片不能未经绑定变成组织身份。"],
    ["P1", "单色判定加入比例/分位数或饱和度信息，对压缩噪点设容差；色相检测与文字类别检查覆盖错标情形。", "Carroll 的近灰度照片正确识别；同时保留真实小面积彩色标识的检测，用不同输入尺寸验证稳定性。"],
    ["P1", "为不确定且有价值的图触发定向二次看图，问题仅围绕角色归属、OCR 或明显矛盾；同时分离“准入首因”和“全部质量问题”。", "二次检查有明确问题、证据与调用成本；原图内容能追溯，不能仅通过更长解释变成放行。"],
    ["P2", "建立人工标注的小型分层真值集，记录用途、主体关系、时期与细节权限，再分层扩大样本。", "分别报告误放、误拦、待确认比例、观察正确率、类型覆盖、耗时/缓存/重试成本；有基线与单变量对照。"],
], [1.4, 8.3, 7.3])
para("建议先校准用途选择、原子观察和时间语义，再讨论提高通过率。否则只放宽准入会把结构化但含义错误的细节送入后续任务。以上仅为分析建议，本报告没有实施这些新改动。")

heading("附录 A. 运行与复核记录")
para("样本目录：" + M["sample_dir"])
para("本批次选取 7 个实体、8 张图（同一 Fox 实体包括片场与标志）。原采集检查点未被覆盖，实测数据写入独立输出目录。保留 v5 baseline、初始与最终代码快照、模型任务缓存、失败记录、最终实体 JSON 及汇总校验。")
table(["记录", "解释"], [
    ["首次持久化运行", "2026-12-15 21:00:15—21:11:27，exit=1；莫斯科盲观察遇到约 85 秒客户端期限后的 HTTP 504。"],
    ["延长客户端等待后的继续运行", "2026-12-15 21:17:41—21:25:52，exit=0；客户端 timeout 调至 180 秒，并利用已存在的有效缓存。失败不计作图片语义拒绝。"],
    ["时间口径", "summary.review_seconds=487.4829 秒是最后一轮记录，包含缓存复用及程序处理，不是所有尝试的总推理成本；不能和全过程墙钟时间等同。"],
    ["缓存口径", "最终有 23 份任务缓存（7 来源+8 盲观察+8 用途）；因失败、纠正、重跑，实际请求次数不能仅按 23 推算。"],
    ["最终校验", "7 实体完成、8 资产通过签名/哈希/权限核对；全部 allowed_details 为空；原采集检查点哈希未变。"],
    ["此前代码验证", "与审核修改相关的 87 项测试通过。这不等于 87 张图像经人工确认；本报告编制没有再次跑模型审核。"],
], [4.5, 12.5])
table(["文件/目录", "复核用途"], [
    ["report_materials.json（与报告同目录）", "报告冻结材料；包含每例来源证据、v5/v6 结果、原始元数据及图像像素摘要。"],
    ["assets/case-01.png 至 case-08.png", "模型实际输入预览，供人工对照；HTML 版已内嵌这些图像。"],
    [M["sample_dir"] + "/entities/", "最终逐实体、逐资产审核和模型调用记录。"],
    [M["sample_dir"] + "/baseline/entities/", "v5 保存记录，用于变化定位。"],
    [M["sample_dir"] + "/review_cache/、review_history/", "成功任务缓存、原始响应和历史失败。"],
    [M["sample_dir"] + "/run_attempts/、worker.log", "首次持久化状态与执行日志。"],
    [M["sample_dir"] + "/code_snapshot_final/", "实际完成审核对应的最终代码快照。"],
    [M["sample_dir"] + "/validation.json、comparison.json", "程序复核和逐图前后差异；汇总是派生信息，争议时核对实体原始记录。"],
], [9, 8])
heading("附录 B. 源码定位与实现指纹")
table(["源码", "关键内容"], [
    ["mmkgc/reference_assets/service.py", "P646 对齐、媒体属性采集、ATTRIBUTE_PROPERTIES 和下载记录。"],
    ["mmkgc/reference_assets/review.py", "source_evidence/source_schema、三任务请求、图像准备、引用验证、缓存和最终组装。"],
    ["mmkgc/reference_assets/policy.py", "constrain_source、temporal_evidence_groups、pixel_color_mode、material_decision、detail_permissions。"],
    ["mmkgc/reference_assets/report.py", "独立素材清单与预览报告，不授予自动生成权限。"],
], [8.5, 8.5])
para("冻结实现 SHA-256（code_snapshot_final 与报告编制时源码核对）：")
for name, digest in M["code_hashes"].items():
    para(name + "\n" + digest)
para("人工分析与模型结论的边界：本报告中带“分析备注”“建议”的内容用于帮助你判断审核设计，不写回图像权限。图片是否进入某次具体任务，仍需结合主体、年代、用途和最终细节权限逐项确定。")


def markdown_text():
    lines = []
    for kind, value in B:
        if kind == "heading":
            lines.append("#" * value[1] + " " + value[0])
        elif kind == "para":
            lines.append(value)
        elif kind == "quote":
            lines.append("> " + value.replace("\n", "\n> "))
        elif kind == "bullets":
            lines.append("\n".join("- " + x for x in value))
        elif kind == "image":
            lines.append("![" + value[1] + "](" + value[0] + ")\n\n" + value[1])
        elif kind == "table":
            headers, rows, _ = value
            def cell(x):
                return str(x).replace("|", "\\|").replace("\n", "<br>")
            lines.append("| " + " | ".join(map(cell, headers)) + " |\n| " + " | ".join("---" for _ in headers) + " |\n" + "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in rows))
        elif kind == "raw":
            lines.append("完整冻结来源和结果：report_materials.json，案例 " + str(value["number"]) + "。浏览器版可展开本例原始结构。")
    return "\n\n".join(lines) + "\n"


def html_text():
    out, toc = [], []
    esc = lambda x: html.escape(str(x)).replace("\n", "<br>")
    for kind, value in B:
        if kind == "heading":
            text, level = value
            anchor = "s" + str(len(toc) + 1)
            toc.append((anchor, text, level))
            out.append('<h' + str(level) + ' id="' + anchor + '">' + esc(text) + '</h' + str(level) + '>')
        elif kind == "para":
            out.append("<p>" + esc(value) + "</p>")
        elif kind == "quote":
            out.append("<blockquote>" + esc(value) + "</blockquote>")
        elif kind == "bullets":
            out.append("<ul>" + "".join("<li>" + esc(x) + "</li>" for x in value) + "</ul>")
        elif kind == "image":
            data = base64.b64encode((ROOT / value[0]).read_bytes()).decode()
            out.append('<figure><img src="data:image/png;base64,' + data + '" alt="' + esc(value[1]) + '"><figcaption>' + esc(value[1]) + '</figcaption></figure>')
        elif kind == "table":
            headers, rows, _ = value
            out.append('<div class="table-wrap"><table><thead><tr>' + "".join("<th>" + esc(x) + "</th>" for x in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + esc(x) + "</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table></div>")
        elif kind == "raw":
            detail = {"source_evidence": value["source_evidence"], "final_review": value["asset"]["review"], "checkpoint": value["checkpoint_path"]}
            out.append("<details><summary>展开本例完整来源证据与程序生效结构</summary><pre>" + html.escape(json.dumps(detail, ensure_ascii=False, indent=2)) + "</pre></details>")
    nav = "".join('<a class="l' + str(level) + '" href="#' + anchor + '">' + esc(text) + "</a>" for anchor, text, level in toc)
    css = """
    :root{color-scheme:light}*{box-sizing:border-box}body{margin:0;color:#1e293b;background:#f2f5f8;font:16px/1.8 "Noto Sans CJK SC","Microsoft YaHei",sans-serif}nav{position:fixed;inset:0 auto 0 0;width:250px;padding:24px 18px;overflow:auto;background:#122338;color:#fff}nav a{display:block;color:#dbe7f4;text-decoration:none;margin:7px 0;font-size:13px;line-height:1.55}nav .l2{padding-left:12px;color:#aabdd1}main{max-width:1200px;margin:0 35px 0 285px;padding:40px 45px 80px;background:#fff}h1{font-size:28px;line-height:1.5;border-bottom:3px solid #1d5c87;padding:20px 0 10px;scroll-margin-top:15px}h2{font-size:22px;margin-top:40px;color:#154d75;scroll-margin-top:15px}p{margin:15px 0}li{margin:8px 0}.table-wrap{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.65}th{background:#e6eef5;text-align:left}td,th{border:1px solid #cfdae4;padding:10px;vertical-align:top;overflow-wrap:anywhere}tbody tr:nth-child(even){background:#f8fafc}figure{margin:20px 0;text-align:center}figure img{max-width:100%;max-height:520px;object-fit:contain;border:1px solid #d6dfe7;background:white}figcaption{font-size:12px;color:#55677a;overflow-wrap:anywhere}blockquote{background:#f5f7fa;border-left:4px solid #97adc0;margin:14px 0;padding:14px;font-size:13px;overflow-wrap:anywhere}details{background:#edf3f8;padding:12px;margin:20px 0}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 monospace} @media(max-width:950px){nav{position:static;width:100%;max-height:260px}main{margin:0;padding:20px;max-width:none}}@media print{nav{display:none}body{background:#fff}main{margin:0;max-width:none;padding:0}table{font-size:10px}figure img{max-height:350px}details{display:none}h1,h2{break-after:avoid}tr,figure{break-inside:avoid}}
    """
    return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(M["title"]) + '</title><style>' + css + '</style></head><body><nav><strong>阅读目录</strong>' + nav + '</nav><main>' + "".join(out) + "</main></body></html>"


def set_font(run, size=None, bold=None, color=None):
    run.font.name = "Liberation Sans"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def word_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.8)
    sec.left_margin, sec.right_margin = Cm(2), Cm(2)
    for style_name in ["Normal", "Body Text", "List Bullet", "Quote"]:
        style = doc.styles[style_name]
        style.font.name = "Liberation Sans"
        style.font.size = Pt(10)
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
        style.paragraph_format.line_spacing = 1.25
        style.paragraph_format.space_after = Pt(6)
    for name, size in [("Heading 1", 16), ("Heading 2", 13)]:
        style = doc.styles[name]
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("154D75")
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    header = sec.header.paragraphs[0]
    set_font(header.add_run("MMKGC｜图片素材审核分析｜2026-12-15"), 8, color="64748B")
    footer = sec.footer.paragraphs[0]
    footer.alignment = 2
    set_font(footer.add_run("第 "), 8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    set_font(footer.add_run(" 页"), 8)
    for kind, value in B:
        if kind == "heading":
            text, level = value
            p = doc.add_heading(text, level)
            if level == 1 and text != M["title"]:
                p.paragraph_format.page_break_before = True
            if level == 2 and text.startswith("5.") and not text.startswith("5.1 "):
                p.paragraph_format.page_break_before = True
            p.paragraph_format.keep_with_next = True
        elif kind in {"para", "quote"}:
            if kind == "para" and value.startswith("原始检查点："):
                continue
            p = doc.add_paragraph(style="Quote" if kind == "quote" else "Normal")
            set_font(p.add_run(value), 9 if kind == "quote" else 10)
            if kind == "para" and value.endswith("："):
                p.paragraph_format.keep_with_next = True
        elif kind == "bullets":
            for item in value:
                p = doc.add_paragraph(style="List Bullet")
                set_font(p.add_run(item), 10)
        elif kind == "image":
            path = ROOT / value[0]
            with Image.open(path) as im:
                width, height = im.size
            picture_width = min(6.3, 3.5 * width / height)
            p = doc.add_paragraph()
            p.alignment = 1
            p.add_run().add_picture(str(path), width=Inches(picture_width))
            p.paragraph_format.keep_with_next = True
            p = doc.add_paragraph()
            set_font(p.add_run(value[1]), 8, color="64748B")
        elif kind == "table":
            headers, rows, widths = value
            t = doc.add_table(rows=1, cols=len(headers))
            t.style = "Table Grid"
            t.autofit = False
            widths = widths or [17 / len(headers)] * len(headers)
            widths = [17 * w / sum(widths) for w in widths]
            for col, width in zip(t.columns, widths):
                col.width = Cm(width)
            for cell, text, width in zip(t.rows[0].cells, headers, widths):
                cell.width = Cm(width)
                set_font(cell.paragraphs[0].add_run(str(text)), 8.5, bold=True)
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E6EEF5")
                cell._tc.get_or_add_tcPr().append(shading)
            repeat = OxmlElement("w:tblHeader")
            t.rows[0]._tr.get_or_add_trPr().append(repeat)
            for row in rows:
                cells = t.add_row().cells
                for cell, text, width in zip(cells, row, widths):
                    cell.width = Cm(width)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(3)
                    p.paragraph_format.line_spacing = 1.12
                    set_font(p.add_run(str(text)), 8.5)
                t.rows[-1]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif kind == "raw":
            pass
    doc.core_properties.title = M["title"]
    doc.core_properties.subject = "当前审核机制、8 张实测图片与 57 条细节权限分析"
    doc.core_properties.author = "MMKGC 项目分析"
    doc.save(ROOT / (STEM + ".docx"))


if __name__ == "__main__":
    cases = M["cases"]
    observations = [d for c in cases for d in c["asset"]["review"]["detail_permissions"]]
    assert len(cases) == 8 and len(observations) == 57
    assert Counter(x["requested_permission"] for x in observations) == {"allow": 56, "forbid": 1}
    assert Counter(x["permission"] for x in observations) == {"context_required": 55, "forbid": 2}
    (ROOT / (STEM + ".md")).write_text(markdown_text())
    (ROOT / (STEM + ".html")).write_text(html_text())
    word_document()
    print(json.dumps({"cases": 8, "observations": 57, "blocks": len(B), "artifacts": [STEM + ext for ext in [".docx", ".html", ".md"]]}, ensure_ascii=False))
