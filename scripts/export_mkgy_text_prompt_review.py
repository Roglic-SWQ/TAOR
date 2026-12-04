#!/usr/bin/env python3
"""Export saved text prompts, candidates and Judge assessments without model requests."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import statistics

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RUBRICS = (
    ('entity_semantics', '实体语义'),
    ('verified_fact_consistency', '事实一致性'),
    ('semantic_coverage', '语义覆盖'),
    ('textual_usability', '文本可用性'),
)
STATUSES = {'supported': '支持', 'missing': '缺失', 'contradicted': '矛盾',
            'unverifiable': '无法核实'}
NAVY, TEAL, GRAY = '17354C', '24788A', '5A6874'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def plain(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def collect(job):
    states = load(job/'entity_status.json')
    entities, counts = [], Counter()
    for key, state in states.items():
        if state.get('status') != 'completed':
            continue
        directory = Path(state['entity_dir'])
        final = load(directory/'final.json')
        ranking_data = load(directory/'4_kg_aware_candidate_consistency_ranking.json')['data']
        ranking = ranking_data['text_ranking']
        scored = {row['candidate_id']: row for row in ranking['ranked_candidates'] + ranking['rejected_candidates']}
        candidates = load(directory/'text_candidates.json')
        calls = [json.loads(line) for line in (directory/'model_calls.jsonl').read_text(encoding='utf-8').splitlines()
                 if line.strip()]
        generation = []
        for number, call in enumerate(calls, 1):
            if not call.get('candidate_id') or not call.get('prompt'):
                continue
            if call.get('generated_modality') == 'image':
                continue
            if 'text' not in call['candidate_id']:
                continue
            generation.append({'log_line': number, **call})
        for candidate in candidates:
            ident = candidate['candidate_id']
            text = candidate['generated_content']['value']
            assert text == scored[ident]['generated_content']['value'], (key, ident, 'text/score mismatch')
            matches = [call for call in generation if call['candidate_id'] == ident and call['response_text'] == text
                       and call.get('presentation_disposition') != 'duplicate_rewrite']
            assert matches, (key, ident, 'missing actual prompt')
            candidate['_call_line'] = matches[-1]['log_line']
        used = {candidate['_call_line']: candidate for candidate in candidates}
        prompts, grouped = {}, []
        for call in generation:
            raw = call['prompt']
            if raw not in prompts:
                ident = f"P{len(prompts)+1:02d}"
                prompts[raw] = ident
                grouped.append({'id': ident, 'prompt': raw, 'sha256': digest(raw), 'call_lines': []})
            call['prompt_id'] = prompts[raw]
            next(group for group in grouped if group['id'] == call['prompt_id'])['call_lines'].append(call['log_line'])
            call['scored'] = call['log_line'] in used
        for candidate in candidates:
            candidate['_prompt_id'] = next(call['prompt_id'] for call in generation
                if call['log_line'] == candidate['_call_line'])
        profile = ranking_data['ranking_profile']
        assert profile['candidate_score_weights']['text'] == {'sentence_bert': .3, 'judge': .7}
        for ident, row in scored.items():
            parts = row['scores']['components']
            aggregation = row['judge_rubrics']['rubric_aggregation']
            expected = min(.3*parts['sentence_bert']+.7*parts['gpt4omini_judge'], *aggregation['caps'].values())
            assert abs(expected-row['final_score']) < 1e-9, (key, ident, 'score formula changed')
        stage1 = load(directory/'1_knowledge_modeling.json')['data']
        stage2 = load(directory/'2_fine_grained_relation_selection.json')['data']
        entities.append({'entity': final['entity'], 'key': key, 'directory': str(directory),
            'best_id': ranking['best_candidate_id'], 'candidates': candidates, 'scores': scored,
            'calls': generation, 'prompts': grouped, 'profile': profile, 'stage1': stage1,
            'stage2': stage2, 'regeneration': ranking_data.get('stage3_regeneration')})
        counts.update(entities=1, candidates=len(candidates), generation_calls=len(generation),
            unique_prompts=len(grouped), unscored_calls=sum(not call['scored'] for call in generation),
            repaired_candidates=sum(candidate['candidate_id'].startswith('text_safe') for candidate in candidates))
    entities.sort(key=lambda row: row['entity']['entity_id'])
    assert len(entities) == sum(s.get('status') == 'completed' for s in states.values())
    return entities, dict(counts)


def set_font(style, size, *, bold=False, color=NAVY, latin='Liberation Sans'):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Noto Sans CJK SC')


def shade(cell, color):
    element = OxmlElement('w:shd')
    element.set(qn('w:fill'), color)
    cell._tc.get_or_add_tcPr().append(element)


def table(document, headers, rows, widths, size=8.5):
    result = document.add_table(rows=1, cols=len(headers))
    result.autofit = False
    for cell, heading in zip(result.rows[0].cells, headers):
        cell.text = heading
    repeat = OxmlElement('w:tblHeader')
    result.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        cells = result.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = str(value)
    for column, width in zip(result.columns, widths):
        column.width = Cm(width)
    for index, row in enumerate(result.rows):
        together = OxmlElement('w:cantSplit')
        row._tr.get_or_add_trPr().append(together)
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.space_after = Pt(2)
                paragraph.paragraph_format.line_spacing = 1.05
                for run in paragraph.runs:
                    run.font.size = Pt(size)
                    if index == 0:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
            if index == 0:
                shade(cell, NAVY)
            elif index % 2:
                shade(cell, 'F0F5F7')
    document.add_paragraph().paragraph_format.space_after = Pt(1)
    return result


def bookmark(paragraph, name, identifier):
    start, end = OxmlElement('w:bookmarkStart'), OxmlElement('w:bookmarkEnd')
    start.set(qn('w:id'), str(identifier)); start.set(qn('w:name'), name)
    end.set(qn('w:id'), str(identifier))
    paragraph._p.insert(0, start); paragraph._p.append(end)


def anchor(paragraph, name, text):
    link = OxmlElement('w:hyperlink'); link.set(qn('w:anchor'), name)
    run, props, value = OxmlElement('w:r'), OxmlElement('w:rPr'), OxmlElement('w:t')
    color = OxmlElement('w:color'); color.set(qn('w:val'), TEAL); props.append(color)
    run.append(props); value.text = text; run.append(value); link.append(run); paragraph._p.append(link)


def field(paragraph, instruction):
    value = OxmlElement('w:fldSimple'); value.set(qn('w:instr'), instruction); paragraph._p.append(value)


def code(document, text):
    # Preserve the actual prompt, including JSON field values and punctuation.
    for line in text.split('\n'):
        paragraph = document.add_paragraph(line, style='Prompt')
        paragraph.paragraph_format.keep_together = False
        paragraph.paragraph_format.keep_with_next = False


def fact_counts(row):
    return Counter(item['status'] for item in row.get('observation', {}).get('fact_checks', []))


def review_signals(row):
    counts = fact_counts(row)
    signals = [f"{STATUSES.get(key,key)} {value}" for key, value in counts.items() if key != 'supported']
    additions = row.get('judge_rubrics', {}).get('unverified_additions', [])
    unsupported = row.get('observation', {}).get('unsupported_claims', [])
    if additions:
        signals.append(f'未核实新增 {len(additions)}')
    if unsupported:
        signals.append(f'无依据断言 {len(unsupported)}')
    return '；'.join(signals) or '无上述提示'


def candidate_scores(document, candidate, row, best_id):
    ident = candidate['candidate_id']
    document.add_heading(ident + ('  最终选中' if ident == best_id else ''), level=3)
    text = candidate['generated_content']['value']
    paragraph = document.add_paragraph(text, style='Candidate Text')
    if ident == best_id:
        properties = paragraph._p.get_or_add_pPr()
        fill = OxmlElement('w:shd'); fill.set(qn('w:fill'), 'E9F3EF'); properties.append(fill)
    word_count = len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b", text))
    counts = fact_counts(row)
    document.add_paragraph(f"实际 Prompt：{candidate['_prompt_id']}；原日志行：{candidate['_call_line']}；"
        f"正文 {word_count} 词；"
        f"原始排名：{row.get('rank', '—')}。", style='Caption')
    components = row['scores']['components']
    dimensions = row['judge_rubrics']['rubric_scores']
    table(document, ['综合分', 'Sentence-BERT', 'Judge', '实体语义', '事实一致性', '语义覆盖', '文本可用性'], [[
        f"{row['final_score']:.6f}", f"{components['sentence_bert']:.6f}", f"{components['gpt4omini_judge']:.6f}",
        *[f"{dimensions[key]['score']} / 4" for key, _ in RUBRICS]]], [2.1,2.8,2.1,2.5,2.8,2.4,2.7], size=8)
    aggregation = row['judge_rubrics']['rubric_aggregation']
    raw = .3*components['sentence_bert']+.7*components['gpt4omini_judge']
    caps = aggregation['caps']
    document.add_paragraph('融合前加权分 ' + f'{raw:.6f}' + '；评分上限 ' +
        '，'.join(f"{dict(RUBRICS).get(key,key)}={value:g}" for key,value in caps.items()) +
        f"；Gate={row.get('gate',{}).get('decision','未记录')}。", style='Caption')
    table(document, ['Judge 维度', '原始评分理由及引用'], [[f'{label}：{dimensions[key]["score"]}/4',
        dimensions[key].get('reason','') + ('\n引用：' + '；'.join(plain(e) for e in dimensions[key].get('evidence',[]))
                                       if dimensions[key].get('evidence') else '')] for key,label in RUBRICS], [3.1,14.3])
    document.add_paragraph('逐事实核查：' + '；'.join(f'{STATUSES.get(key,key)} {value}' for key,value in counts.items()) + '。',
                           style='Detail Label')
    checks = row.get('observation',{}).get('fact_checks',[])
    if checks:
        rows = []
        for check in checks:
            detail = '判断：' + check.get('observed','') + '\n理由：' + check.get('reason','')
            if check.get('evidence'):
                detail += '\n引用：' + '；'.join(plain(x) for x in check['evidence'])
            refs = check.get('evidence_refs', [])
            expected = check.get('expected') or check.get('claim','')
            if refs:
                expected += '\n来源：' + ', '.join(refs)
            rows.append([str(check.get('fact_id') or 'identity')+'\n'+STATUSES.get(check['status'],check['status']),
                         expected, detail])
        table(document, ['事实 / 结果', '应表达的事实与来源', 'Judge 原始判断、理由与引用'], rows, [2.0,5.4,10.0], size=8)
    for key, label, source in (
            ('unverified_additions','未核实的新增内容',row['judge_rubrics']),
            ('unsupported_claims','无依据断言',row.get('observation',{})),
            ('repair_suggestions','Judge 修复建议',row['judge_rubrics'])):
        values = source.get(key, [])
        if values:
            document.add_paragraph(label, style='Detail Label')
            for value in values:
                if isinstance(value, dict):
                    text = '\n'.join(f'{name}: {plain(item)}' for name,item in value.items())
                else:
                    text = plain(value)
                document.add_paragraph(text, style='Audit Note')
    document.add_paragraph('人工审阅备注：________________________________________________', style='Caption')


def frozen_system(job):
    path = job/'code_snapshot/mmkgc/generation_prompts.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'TEXT_SYSTEM'
                                               for target in node.targets):
            return ast.literal_eval(node.value), str(path)
    raise ValueError('TEXT_SYSTEM missing from frozen code')


def write_document(path, job, entities, counts):
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.7), Cm(1.6)
    section.left_margin, section.right_margin = Cm(1.8), Cm(1.8)
    section.header_distance, section.footer_distance = Cm(.7), Cm(.7)
    set_font(document.styles['Normal'], 10, color='263746')
    document.styles['Normal'].paragraph_format.space_after = Pt(5)
    document.styles['Normal'].paragraph_format.line_spacing = 1.12
    for name, size in [('Title',25),('Subtitle',13),('Heading 1',16),('Heading 2',12),('Heading 3',11)]:
        set_font(document.styles[name], size, bold=name != 'Subtitle')
    for name,size,latin in [('Prompt',8.2,'Liberation Mono'),('Candidate Text',11,'Liberation Sans'),
                           ('Detail Label',9.5,'Liberation Sans'),('Audit Note',8.8,'Liberation Sans')]:
        style = document.styles.add_style(name, 1)
        set_font(style,size,latin=latin)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.05
    set_font(document.styles['Caption'],8,color=GRAY)
    document.styles['Detail Label'].font.bold = True
    header = section.header.paragraphs[0]
    header.text = 'MKG-Y  /  历史成功实体文本审阅  /  2026-11-17 17:59 批次'
    set_font(document.styles['Header'],8,color=GRAY)
    footer = section.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('第 '); field(footer,'PAGE'); footer.add_run(' 页 / 共 '); field(footer,'NUMPAGES'); footer.add_run(' 页')
    document.add_heading('成功实体文本审阅',0)
    document.add_paragraph('实际生成 Prompt · 候选正文 · 原始评分与逐事实核查',style='Subtitle')
    document.add_paragraph(f"{counts['entities']} 个实体  /  {counts['candidates']} 条已评分文本  /  "
                           f"{counts['generation_calls']} 次正文请求",style='Subtitle')
    document.add_paragraph('源任务：'+job.name)
    document.add_paragraph('整理时间：'+datetime.now().astimezone().isoformat(timespec='minutes'),style='Caption')
    document.add_heading('阅读说明',level=1)
    for text in (
        '范围为该停止任务中 entity_status.json 标记 completed 的 32 个实体，含 96 条初始候选和 2 条修复候选。'
        '失败、候选不足及未完成评分的实体不在本册中。',
        '每个实体先列最终选中正文及评分对比，再列实际 User Prompt、各候选的原文和完整 Judge 核查。'
        '相同 Prompt 在同一实体内仅列一次，各候选均有 P 编号对应；Prompt 内容直接取自保存的调用日志，未截断或重建。',
        '另列 5 条因重复而淘汰的草稿和 2 条未生效修复稿，并保留它们各自的 Prompt。这 7 次请求未独立评分，明确标为未评分。',
        '正文模型为 Qwen/Qwen2-VL-7B-Instruct；Judge 模型为日志中的 gpt-6-luna。组件键 gpt4omini_judge '
        '是代码历史名称，不能当作实际模型名称。全部正文 Prompt 版本为 entity_semantics_text_v10。',
        '综合分、Sentence-BERT 和 Judge 均为 0–1，四个 Judge 维度均为 0–4。综合分先按 Sentence-BERT×0.30 '
        '+ Judge×0.70 计算，再应用 Judge 的证据评分上限，因此部分综合分低于直接加权值。本批没有独立 KG 对齐 F1 分数。',
        'completed 表示流程完成；Gate=pass 也不代表所有事实完全覆盖。缺失事实、矛盾、未核实新增及原始评分理由均照录，'
        '便于检查 Judge 是否误判。本册没有重新生成文本或重新评分，也未把后续源码修改套入历史结果。',
    ):
        document.add_paragraph(text)
    system, system_source = frozen_system(job)
    document.add_heading('共用 System Prompt',level=2)
    code(document,system)
    document.add_paragraph('System Prompt 依据此任务冻结代码的 TEXT_SYSTEM 提取；各次实际 User Prompt 来自 model_calls.jsonl。',style='Caption')
    document.add_page_break()
    document.add_heading('实体索引与最终选中结果',level=1)
    index_rows = []
    for index, entity in enumerate(entities,1):
        best = entity['scores'][entity['best_id']]
        index_rows.append([f"{index:02d}", entity['entity']['label'],entity['best_id'],f"{best['final_score']:.4f}",review_signals(best)])
    index_table = table(document,['序号','实体（点击跳转）','选中候选','综合分','选中稿核查提示'],index_rows,[1,5.2,2.7,1.7,6.8],size=8)
    for index,row in enumerate(index_table.rows[1:],1):
        paragraph=row.cells[1].paragraphs[0];paragraph.clear()
        anchor(paragraph,f'entity_{index}',entities[index-1]['entity']['label'])
    document.add_paragraph('提示由保存的 Judge 核查字段汇总；“无上述提示”不等于人工验证无误。',style='Caption')
    for index,entity in enumerate(entities,1):
        document.add_page_break()
        title=document.add_heading(f"{index:02d}  {entity['entity']['label']}",level=1)
        bookmark(title,f'entity_{index}',index)
        document.add_paragraph(f"实体 ID：{entity['entity']['entity_id']}；实体键：{entity['key']}；最终选中：{entity['best_id']}。",style='Caption')
        document.add_heading('最终选中文本',level=2)
        document.add_paragraph(entity['scores'][entity['best_id']]['generated_content']['value'],style='Candidate Text')
        document.add_heading('候选评分对比',level=2)
        rows=[]
        for candidate in entity['candidates']:
            ident=candidate['candidate_id'];row=entity['scores'][ident];parts=row['scores']['components'];dims=row['judge_rubrics']['rubric_scores']
            rows.append([ident+(' ✓' if ident==entity['best_id'] else ''),f"{row['final_score']:.4f}",
                f"{parts['sentence_bert']:.4f}",f"{parts['gpt4omini_judge']:.4f}",
                ' / '.join(str(dims[key]['score']) for key,_ in RUBRICS),candidate['_prompt_id'],review_signals(row)])
        table(document,['候选','综合分','SBERT','Judge','四维分¹','提示词','核查提示'],rows,[2.6,1.5,1.5,1.5,3.0,1.3,6.0],size=8)
        document.add_paragraph('¹ 四维顺序：实体语义 / 事实一致性 / 语义覆盖 / 文本可用性（各 0–4）。✓ 为最终选中。',style='Caption')
        document.add_heading('实际生成 Prompt',level=2)
        for group in entity['prompts']:
            calls=[call for call in entity['calls'] if call['log_line'] in group['call_lines']]
            labels=[]
            for call in calls:
                label=call['candidate_id']
                if not call['scored']:
                    label += '（未评分尝试）'
                if label not in labels:
                    labels.append(label)
            document.add_heading(group['id']+'  '+ '、'.join(labels),level=3)
            document.add_paragraph('User Prompt 全文：',style='Detail Label')
            code(document,group['prompt'])
            document.add_paragraph('Prompt SHA-256：'+group['sha256'],style='Caption')
            for call in calls:
                usage=call.get('response',{}).get('usage',{})
                sampling=call.get('sampling_attempts',[])
                document.add_paragraph(f"{call['candidate_id']} / 日志行 {call['log_line']} / "
                    f"采样 {plain(sampling)} / 输入 {usage.get('prompt_tokens','未记录')} tokens / "
                    f"输出 {usage.get('completion_tokens','未记录')} tokens",style='Caption')
        document.add_heading('候选原文、评分与事实核查',level=2)
        for candidate in entity['candidates']:
            candidate_scores(document,candidate,entity['scores'][candidate['candidate_id']],entity['best_id'])
        extras=[call for call in entity['calls'] if not call['scored']]
        if extras:
            document.add_heading('未独立评分的生成尝试',level=2)
            for call in extras:
                reason=('修复未改变正文，按日志跳过新增候选与评分' if call.get('repair_status')=='unchanged'
                        else '正文被判为重复，随后定向重写')
                document.add_paragraph(f"{call['candidate_id']} / Prompt {call['prompt_id']} / 日志行 {call['log_line']}：{reason}。",
                                       style='Detail Label')
                document.add_paragraph(call.get('response_text',''),style='Candidate Text')
                document.add_paragraph('评分：未独立评分；不借用同名候选或相同正文的其他评分。',style='Caption')
        document.add_heading('来源定位',level=2)
        document.add_paragraph(entity['directory'],style='Caption')
        document.add_paragraph('正文与 Prompt：model_calls.jsonl、text_candidates.json；评分与事实核查：'
            '4_kg_aware_candidate_consistency_ranking.json；最终选中：final.json。',style='Caption')
    document.core_properties.title='MKG-Y 成功实体：实际 Prompt、候选文本与评分审阅'
    document.core_properties.subject=job.name
    document.core_properties.author='Knowledge-Bridger'
    document.save(path)
    return system_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    job=args.job.resolve();output=args.output.resolve();output.parent.mkdir(parents=True,exist_ok=True)
    entities,counts=collect(job)
    system_source=write_document(output,job,entities,counts)
    manifest={'job_dir':str(job),'document':str(output),'counts':counts,'system_prompt_source':system_source,
        'entities':[{'entity_id':e['entity']['entity_id'],'entity_key':e['key'],'source_dir':e['directory'],
            'best_candidate_id':e['best_id'],
            'candidates':[{'candidate_id':c['candidate_id'],'text_sha256':digest(c['generated_content']['value']),
                'prompt_id':c['_prompt_id'],'model_call_line':c['_call_line'],
                'score':e['scores'][c['candidate_id']]['final_score']} for c in e['candidates']],
            'prompts':e['prompts']} for e in entities]}
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'document':str(output),'bytes':output.stat().st_size,**counts},ensure_ascii=False))


if __name__=='__main__':
    main()
