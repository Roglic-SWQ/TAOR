#!/usr/bin/env python3
"""Export all three initial texts and saved scores for completed MKG-Y entities."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from mmkgc.data.mkgw import MKGWDataStore  # noqa: E402

INITIAL_IDS = ("text_001", "text_002", "text_003")
RUBRICS = (
    ("entity_semantics", "实体语义"),
    ("verified_fact_consistency", "已验证事实一致性"),
    ("semantic_coverage", "语义覆盖"),
    ("textual_usability", "文本可用性"),
)
METRICS = (
    ("final", "综合总分", "0–1"),
    ("kg_f1", "KG 对齐 F1", "0–1"),
    ("sentence_bert", "Sentence-BERT", "0–1"),
    ("judge", "Judge 总分", "0–1"),
    *((key, label, "0–4") for key, label in RUBRICS),
)
NAVY = "18344D"
TEAL = "237D8B"
PALE = "EAF1F5"
GRAY = "667481"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_images(paths):
    paths = list(dict.fromkeys(str(Path(path).resolve()) for path in paths))
    valid, empty, invalid, missing = [], [], [], []
    for value in paths:
        path = Path(value)
        if not path.is_file():
            missing.append(value)
        elif path.stat().st_size == 0:
            empty.append(value)
        else:
            try:
                with Image.open(path) as image:
                    image.verify()
                valid.append(value)
            except (OSError, ValueError, SyntaxError):
                invalid.append(value)
    if valid:
        code, label = "available", f"有 {len(valid)} 张可用原图"
    elif invalid:
        code, label = "invalid", f"无可用原图：{len(invalid)} 个非空文件无法解码"
    elif empty:
        code, label = "zero_only", f"无可用原图：{len(empty)} 个图片文件均为 0 字节"
    else:
        code, label = "no_files", "无可用原图：数据集中未找到图片文件"
    return dict(status=code, label=label, valid=valid, zero_byte=empty,
                invalid=invalid, missing=missing, discovered=paths)


def collect(run_dir, dataset_dir, only_three_distinct=False):
    states = load_json(run_dir / "entity_status.json")
    store = MKGWDataStore(dataset_dir)
    entities = []
    for key, state in states.items():
        if state.get("status") != "completed":
            continue
        directory = Path(state["entity_dir"])
        entity = load_json(directory / "final.json")["entity"]
        assert entity["entity_key"] == key
        candidates = load_json(directory / "text_candidates.json")
        initial = {item["candidate_id"]: item for item in candidates
                   if item["candidate_id"] in INITIAL_IDS}
        assert set(initial) == set(INITIAL_IDS), (key, list(initial))
        ranking_path = directory / "4_kg_aware_candidate_consistency_ranking.json"
        ranking = load_json(ranking_path)["data"]["text_ranking"]
        ranked = {item["candidate_id"]: item for item in
                  ranking["ranked_candidates"] + ranking.get("rejected_candidates", [])}
        structure = {}
        for line in (directory / "ranking_model_calls.jsonl").read_text(encoding="utf-8").splitlines():
            call = json.loads(line)
            if call.get("scorer") == "structured_kg_alignment" and call.get("status") == "scored":
                structure[call["candidate_id"]] = call["details"]
        texts = []
        for number, candidate_id in enumerate(INITIAL_IDS, 1):
            candidate, scored = initial[candidate_id], ranked[candidate_id]
            content = candidate["generated_content"]["value"]
            assert content and content == scored["generated_content"]["value"], (key, candidate_id)
            components = scored["scores"]["components"]
            dimensions = scored["judge_rubrics"]["rubric_scores"]
            kg = structure[candidate_id]
            scores = dict(final=scored["final_score"],
                          kg_precision=kg["precision"], kg_recall=kg["recall"],
                          kg_f1=components["structured_kg_alignment"],
                          sentence_bert=components["sentence_bert"],
                          judge=components["gpt4omini_judge"],
                          **{name: dimensions[name]["score"] for name, _ in RUBRICS})
            assert all(value is not None for value in scores.values()), (key, candidate_id)
            assert abs(scores["kg_f1"] - kg["f1"]) < 1e-6
            caps = scored["judge_rubrics"]["rubric_aggregation"]["caps"]
            expected = min(scores["sentence_bert"] * .2 + scores["kg_f1"] * .45
                           + scores["judge"] * .35, *caps.values())
            assert abs(expected - scores["final"]) < 1e-9
            texts.append(dict(number=number, candidate_id=candidate_id, text=content,
                              text_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                              selected=candidate_id == ranking["best_candidate_id"],
                              scores=scores,
                              judge_reasons={name: dimensions[name]["reason"] for name, _ in RUBRICS}))
        entities.append(dict(entity_id=entity["entity_id"], entity_key=key,
                             label=entity["label"], best_candidate_id=ranking["best_candidate_id"],
                             source_dir=str(directory), ranking_source=str(ranking_path),
                             images=audit_images(store.image_paths(entity["entity_id"])),
                             distinct_texts=len({item["text"] for item in texts}), texts=texts))
    source_completed_entities = len(entities)
    if only_three_distinct:
        entities = [entity for entity in entities if entity["distinct_texts"] == 3]
    entities.sort(key=lambda entity: entity["entity_id"])
    for number, entity in enumerate(entities, 1):
        entity["number"] = number
    all_texts = [text for entity in entities for text in entity["texts"]]
    summary = dict(
        entity_count=len(entities), text_count=len(all_texts),
        source_completed_entities=source_completed_entities,
        excluded_completed_entities=source_completed_entities - len(entities),
        selection_policy="three_distinct_original_texts" if only_three_distinct else "all_completed_entities",
        failed_entities=sum(item.get("status") == "failed" for item in states.values()),
        image_status_counts=dict(Counter(entity["images"]["status"] for entity in entities)),
        valid_image_count=sum(len(entity["images"]["valid"]) for entity in entities),
        distinct_text_counts=dict(Counter(entity["distinct_texts"] for entity in entities)),
        selected_repair_count=sum(entity["best_candidate_id"] not in INITIAL_IDS for entity in entities),
        metric_summary={key: dict(mean=statistics.mean(text["scores"][key] for text in all_texts),
                                  minimum=min(text["scores"][key] for text in all_texts),
                                  maximum=max(text["scores"][key] for text in all_texts))
                        for key, _, _ in METRICS},
    )
    assert len(entities) > 0 and len(all_texts) == 3 * len(entities)
    return entities, summary


def set_font(style, size, bold=False, color=NAVY, latin="Liberation Sans"):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Noto Sans CJK SC")


def shade(cell, color):
    item = OxmlElement("w:shd")
    item.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(item)


def prevent_split(row):
    item = OxmlElement("w:cantSplit")
    row._tr.get_or_add_trPr().append(item)


def table(document, headers, rows, widths=None):
    result = document.add_table(rows=1, cols=len(headers))
    result.autofit = False
    repeat = OxmlElement("w:tblHeader")
    result.rows[0]._tr.get_or_add_trPr().append(repeat)
    for index, title in enumerate(headers):
        result.rows[0].cells[index].text = title
    for values in rows:
        row = result.add_row()
        for index, value in enumerate(values):
            row.cells[index].text = str(value)
    for row_index, row in enumerate(result.rows):
        prevent_split(row)
        for index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if widths:
                cell.width = Cm(widths[index])
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(3)
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.paragraph_format.line_spacing = 1.05
                if index > 0:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.size = Pt(8.5)
                    if row_index == 0:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
            if row_index == 0:
                shade(cell, NAVY)
            elif row_index % 2:
                shade(cell, "F1F5F7")
    if widths:
        for column, width in zip(result.columns, widths):
            column.width = Cm(width)
    return result


def add_bookmark(paragraph, identifier, number):
    start, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    start.set(qn("w:id"), str(number))
    start.set(qn("w:name"), identifier)
    end.set(qn("w:id"), str(number))
    paragraph._p.insert(0, start)
    paragraph._p.append(end)


def add_link(paragraph, anchor, label):
    link = OxmlElement("w:hyperlink")
    link.set(qn("w:anchor"), anchor)
    run, properties = OxmlElement("w:r"), OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), TEAL)
    properties.append(color)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "17")
    properties.append(size)
    run.append(properties)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    link.append(run)
    paragraph._p.append(link)


def field(paragraph, instruction):
    element = OxmlElement("w:fldSimple")
    element.set(qn("w:instr"), instruction)
    paragraph._p.append(element)


def score(value):
    return f"{value:.6f}"


def write_word(path, entities, summary, run_dir, dataset_dir, snapshot_date):
    filtered = summary.get("selection_policy") == "three_distinct_original_texts"
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.8), Cm(1.7)
    section.left_margin, section.right_margin = Cm(1.8), Cm(1.8)
    section.header_distance, section.footer_distance = Cm(.8), Cm(.8)
    set_font(document.styles["Normal"], 10.5, color="202D39")
    document.styles["Normal"].paragraph_format.space_after = Pt(6)
    document.styles["Normal"].paragraph_format.line_spacing = 1.12
    set_font(document.styles["Title"], 25, bold=True)
    set_font(document.styles["Subtitle"], 12, color=GRAY)
    set_font(document.styles["Heading 1"], 15, bold=True)
    set_font(document.styles["Heading 2"], 10.5, bold=True, color=TEAL)
    set_font(document.styles["Caption"], 8.5, color=GRAY)
    document.styles["Caption"].font.italic = False
    for name in ["Heading 1", "Heading 2"]:
        document.styles[name].paragraph_format.keep_with_next = True
        document.styles[name].paragraph_format.space_after = Pt(5)
    header = section.header.paragraphs[0]
    header.text = "MKG-Y   /   文本模态补全结果"
    header.style = document.styles["Caption"]
    footer = section.footer.paragraphs[0]
    footer.style = document.styles["Caption"]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("第 ")
    field(footer, "PAGE")
    footer.add_run(" 页 / 共 ")
    field(footer, "NUMPAGES")
    footer.add_run(" 页")
    document.core_properties.title = ("MKG-Y 三条文本不完全相同的实体及评分" if filtered
                                      else "MKG-Y 成功实体：三条生成文本及评分")
    document.core_properties.subject = "实体、原图可用性、全部三条初始文本和 Stage 4 评分"
    document.core_properties.author = "MMKGC"
    document.add_paragraph("MKG-Y 文本模态补全", "Title")
    document.add_paragraph(("三条文本不完全相同的实体 · 原文及 Stage 4 评分" if filtered
                            else "成功实体 · 全部三条生成文本 · Stage 4 评分"), "Subtitle")
    document.add_paragraph(f"整理日期：{snapshot_date}    范围：测试集中缺失百科摘要的实体", "Caption")
    table(document, ["筛选后实体" if filtered else "成功实体", "收录文本", "可用原图"],
          [[f"{summary['entity_count']} 个", f"{summary['text_count']} 条", f"{summary['valid_image_count']} 张"]],
          [5.8, 5.8, 5.8])
    document.add_heading("收录说明", level=2)
    if filtered:
        document.add_paragraph(
            f"从 {summary['source_completed_entities']} 个成功实体中，筛出三条初始文本两两不完全相同的 "
            f"{summary['entity_count']} 个实体，排除其余 {summary['excluded_completed_entities']} 个。"
            "按实体 ID 排序，保留 text_001、text_002、text_003 的完整英文原文和对应评分。")
        document.add_paragraph(
            "筛选按原始文本字符串是否完全相同判断，沿用此前统计中“三条均不同”的口径；"
            "未进一步排除近似表达，未重新生成文本。", "Caption")
    else:
        document.add_paragraph(
            f"按实体 ID 排序，逐个保留 text_001、text_002、text_003 的完整原文及对应评分。"
            f"任务中另有 {summary['failed_entities']} 个失败实体，未纳入本册。"
            "文本保留原有英文表达，不翻译、不去重。")
    image_counts = summary["image_status_counts"]
    document.add_paragraph(
        f"图片核对：{image_counts.get('no_files', 0)} 个实体未找到图片文件，"
        f"{image_counts.get('zero_only', 0)} 个实体只有 0 字节图片文件。"
        "对应实体页标明缺失情况；本册没有可嵌入的有效原图。")
    if filtered:
        document.add_paragraph(
            f"评分汇总仅统计本册 {summary['text_count']} 条文本。"
            f"其中 {summary['selected_repair_count']} 个实体最终选中了修复候选，已在对应页注明；"
            "本册仍列出原来的三条初始文本。")
    else:
        distinct = summary["distinct_text_counts"]
        document.add_paragraph(
            f"三条文本完全相同的实体有 {distinct.get(1, 0)} 个；仅有两种不同文本的有 {distinct.get(2, 0)} 个。"
            "重复文本仍分别列出，因为对应候选的 Judge 分数可能不同。"
            f"有 {summary['selected_repair_count']} 个实体最终选中了修复候选，已在对应实体页注明。")
    document.add_heading(f"全部 {summary['text_count']} 条初始文本的评分汇总", level=2)
    table(document, ["指标", "量程", "平均值", "最小值", "最大值"],
          [[label, scale, *(score(summary["metric_summary"][key][stat])
                            for stat in ["mean", "minimum", "maximum"])]
           for key, label, scale in METRICS], [5.1, 1.5, 3.6, 3.6, 3.6])
    document.add_heading("分数口径", level=2)
    document.add_paragraph(
        "综合总分 = 0.20 × Sentence-BERT + 0.45 × KG 对齐 F1 + 0.35 × Judge，"
        "再按实体语义及已验证事实一致性分数封顶。KG 对齐另列精确率 P、召回率 R。"
        "Judge 四维各为 0–4 分；Judge 总分基于实体语义、语义覆盖、文本可用性的归一化均值，"
        "再按实体语义及已验证事实一致性封顶，并非四维直接平均。")
    document.add_paragraph(
        "所有分数均摘自已保存的 Stage 4 结果，未重新评分；小数保留六位。"
        "分数用于比较候选，不能直接解释为事实正确率。", "Caption")

    index_title = document.add_heading("实体索引", level=1)
    index_title.paragraph_format.page_break_before = True
    document.add_paragraph("点击实体名称可跳转到对应详情；Word 导航窗格也可按实体定位。", "Caption")
    index = table(document, ["序号", "实体名称", "实体 ID"],
                  [[entity["number"], "", entity["entity_id"]] for entity in entities],
                  [1.5, 13.7, 2.2])
    for row, entity in zip(index.rows[1:], entities):
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(1.7)
                paragraph.paragraph_format.space_after = Pt(1.7)
        add_link(row.cells[1].paragraphs[0], f"entity_{entity['number']:03}", entity["label"])

    for entity in entities:
        heading = document.add_heading(f"{entity['number']:03}. {entity['label']}", level=1)
        heading.paragraph_format.page_break_before = True
        add_bookmark(heading, f"entity_{entity['number']:03}", entity["number"])
        document.add_paragraph(f"实体 ID：{entity['entity_id']}    实体键：{entity['entity_key']}", "Caption")
        image_note = document.add_paragraph()
        image_note.add_run("实体图片  ").bold = True
        image_note.add_run(entity["images"]["label"])
        if entity["images"]["valid"]:
            for image_path in entity["images"]["valid"]:
                document.add_picture(image_path, width=Cm(7))
        if entity["best_candidate_id"] in INITIAL_IDS:
            selected_number = INITIAL_IDS.index(entity["best_candidate_id"]) + 1
            selection = f"最终选中：文本 {selected_number}（{entity['best_candidate_id']}）"
        else:
            selection = (f"最终选中修复候选：{entity['best_candidate_id']}。"
                         "以下保留三条初始文本，未用修复文本替换。")
        document.add_paragraph(selection, "Caption")
        document.add_heading("候选评分（0–1）", level=2)
        table(document, ["文本", "综合总分", "KG 精确率 P", "KG 召回率 R", "KG 对齐 F1", "Sentence-BERT", "Judge 总分"],
              [[f"文本 {text['number']}", *(score(text["scores"][key]) for key in
                 ["final", "kg_precision", "kg_recall", "kg_f1", "sentence_bert", "judge"])]
               for text in entity["texts"]], [1.5, 2.65, 2.65, 2.65, 2.65, 2.65, 2.65])
        document.add_heading("Judge 四维评分（0–4）", level=2)
        table(document, ["文本", *(label for _, label in RUBRICS)],
              [[f"文本 {text['number']}", *(text["scores"][key] for key, _ in RUBRICS)]
               for text in entity["texts"]], [1.5, 3.6, 5.1, 3.6, 3.6])
        for text in entity["texts"]:
            label = f"文本 {text['number']}  /  {text['candidate_id']}"
            if text["selected"]:
                label += "  /  最终选中"
            document.add_heading(label, level=2)
            paragraph = document.add_paragraph(text["text"])
            paragraph.paragraph_format.keep_together = True
        if entity["distinct_texts"] < 3:
            document.add_paragraph(
                f"原始生成结果含重复内容：三条文本共 {entity['distinct_texts']} 种不同文本，已逐条原样保留。",
                "Caption")
    document.add_heading("数据来源", level=1).paragraph_format.page_break_before = True
    for label, value in [("数据集", str(dataset_dir)), ("生成任务", str(run_dir))]:
        document.add_paragraph(label, "Heading 2")
        document.add_paragraph(value, "Caption")
    document.add_paragraph(
        "成功范围来自 entity_status.json；文本来自各实体目录的 text_candidates.json；"
        "主评分与四维评分来自 4_kg_aware_candidate_consistency_ranking.json；"
        "KG 精确率、召回率来自 ranking_model_calls.jsonl；原图通过数据集图片映射与文件可解码性核对。")
    document.add_paragraph(
        "配套 Excel 保留每条文本的完整内容、分数和 Judge 四维评分理由；"
        "export_manifest.json 记录原文 SHA-256、源结果目录及图片核对结果，便于追溯。")
    document.save(path)


def format_sheet(sheet, widths, numeric=None):
    sheet.freeze_panes = "D2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.row_dimensions[1].height = 32
    for cell in sheet[1]:
        cell.font = Font(name="等线", size=10, color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for letter, width in widths.items():
        sheet.column_dimensions[letter].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="等线", size=10)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if cell.row % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="F1F5F7")
            if numeric and cell.column_letter in numeric:
                cell.number_format = "0.000000"
            # All generated content is literal text, even if it begins with '='.
            if cell.data_type == "f":
                cell.data_type = "s"
        sheet.row_dimensions[row[0].row].height = 66


def write_excel(path, entities, summary):
    workbook = Workbook()
    totals = workbook.active
    totals.title = "评分汇总"
    totals.append(["指标", "量程", f"本册{summary['text_count']}条均值", "最小值", "最大值"])
    for key, label, scale in METRICS:
        values = summary["metric_summary"][key]
        totals.append([label, scale, values["mean"], values["minimum"], values["maximum"]])
    format_sheet(totals, dict(A=28, B=12, C=22, D=18, E=18), set("CDE"))
    totals.freeze_panes = "A2"
    for row in range(2, totals.max_row + 1):
        totals.row_dimensions[row].height = 24
    sheet = workbook.create_sheet("全部三文本及评分")
    sheet.append(["序号", "实体 ID", "实体名称", "实体键", "候选 ID", "最终选中", "综合总分", "KG 精确率 P", "KG 召回率 R",
                  "KG 对齐 F1", "Sentence-BERT", "Judge 总分", *(label for _, label in RUBRICS),
                  "图片状态", "生成文本完整原文", "同实体不同文本数", "最终候选 ID"])
    for entity in entities:
        for text in entity["texts"]:
            s = text["scores"]
            sheet.append([entity["number"], entity["entity_id"], entity["label"], entity["entity_key"],
                          text["candidate_id"], "是" if text["selected"] else "否",
                          *(s[key] for key in ["final", "kg_precision", "kg_recall", "kg_f1", "sentence_bert", "judge"]),
                          *(s[key] for key, _ in RUBRICS), entity["images"]["label"], text["text"],
                          entity["distinct_texts"], entity["best_candidate_id"]])
    format_sheet(sheet, dict(A=8, B=11, C=32, D=35, E=15, F=12,
                            **{letter:17 for letter in "GHIJKL"},
                            M=15, N=23, O=15, P=17, Q=48, R=115, S=21, T=19), set("GHIJKL"))
    reasons = workbook.create_sheet("Judge 四维理由")
    reasons.append(["序号", "实体名称", "候选 ID", *(label for _, label in RUBRICS)])
    for entity in entities:
        for text in entity["texts"]:
            reasons.append([entity["number"], entity["label"], text["candidate_id"],
                            *(text["judge_reasons"][key] for key, _ in RUBRICS)])
    format_sheet(reasons, dict(A=8, B=32, C=15, D=75, E=75, F=75, G=75))
    image_sheet = workbook.create_sheet("实体及图片核对")
    image_sheet.append(["序号", "实体 ID", "实体名称", "实体键", "图片状态", "原始图片文件数", "可用图片数",
                        "0 字节文件数", "图片路径", "结果来源目录"])
    for entity in entities:
        image_sheet.append([entity["number"], entity["entity_id"], entity["label"], entity["entity_key"],
                            entity["images"]["label"], len(entity["images"]["discovered"]),
                            len(entity["images"]["valid"]), len(entity["images"]["zero_byte"]),
                            "\n".join(entity["images"]["discovered"]), entity["source_dir"]])
    format_sheet(image_sheet, dict(A=8, B=11, C=32, D=35, E=48, F=20, G=17, H=18, I=100, J=100))
    notes = workbook.create_sheet("说明")
    for row in [
        ["项目", "说明"],
        ["收录范围", f"{summary['entity_count']} 个成功实体，每实体 3 条初始文本，共 {summary['text_count']} 条。"],
        ["筛选口径", (f"从 {summary['source_completed_entities']} 个成功实体中筛选三条原始文本两两不完全相同的实体；"
                       "沿用此前 9 个实体的统计口径，未进一步排除近似表达。"
                       if summary.get("selection_policy") == "three_distinct_original_texts" else "全部成功实体。")],
        ["初始候选", "text_001、text_002、text_003；重复文本分别保留。"],
        ["修复候选", "最终选中修复候选的实体在最终候选 ID 列标明；修复候选没有替换三条初始文本。"],
        ["总分", "0.20 × Sentence-BERT + 0.45 × KG 对齐 F1 + 0.35 × Judge，再受实体语义和已验证事实一致性上限约束。"],
        ["Judge", "实体语义、语义覆盖、文本可用性三维归一化平均，按实体语义和已验证事实一致性封顶；四维各 0–4。"],
        ["评分来源", "保存的 Stage 4 原始评分，未重新评分。"],
        ["图片", "对数据集内已对齐的图片文件检查存在性、大小及可解码性。"],
    ]:
        notes.append(row)
    format_sheet(notes, dict(A=22, B=125))
    notes.freeze_panes = "A2"
    workbook.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "outputs/mkgy_test_missing_text_144_3text_20261111")
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT / "datasets/MKG-Y")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--only-three-distinct", action="store_true",
                        help="Only include entities whose three initial raw text strings differ pairwise")
    parser.add_argument("--snapshot-date", default=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat())
    args = parser.parse_args()
    run_dir, dataset_dir = args.run_dir.resolve(), args.dataset_dir.resolve()
    output_dir = (args.output_dir or run_dir / ("exports_three_distinct" if args.only_three_distinct else "exports")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    entities, summary = collect(run_dir, dataset_dir, only_three_distinct=args.only_three_distinct)
    stem = f"MKG-Y_{summary['entity_count']}实体_三文本{'不重复' if args.only_three_distinct else ''}及评分"
    word_path, excel_path = output_dir / f"{stem}.docx", output_dir / f"{stem}.xlsx"
    write_word(word_path, entities, summary, run_dir, dataset_dir, args.snapshot_date)
    write_excel(excel_path, entities, summary)
    manifest = dict(snapshot_date=args.snapshot_date, run_dir=str(run_dir), dataset_dir=str(dataset_dir),
                    word=str(word_path), excel=str(excel_path), summary=summary, entities=entities)
    (output_dir / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(word=str(word_path), excel=str(excel_path), summary=summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
