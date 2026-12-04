#!/usr/bin/env python3
"""Export saved image prompts, candidate PNGs and scores without model calls."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import statistics
import zipfile
from zoneinfo import ZoneInfo

from PIL import Image


RUBRICS = (
    ("entity_semantics", "实体语义"),
    ("fact_expression_consistency", "事实表达一致性"),
    ("visual_semantic_coverage", "视觉语义覆盖"),
    ("visual_usability", "视觉可用性"),
)
STATUS = {"supported": "支持", "contradicted": "矛盾", "missing": "缺失",
          "unverifiable": "无法核实", "uncertain": "不确定"}
EXPRESSION_STATUS = {"expressed": "已表达", "partially_expressed": "部分表达",
                     "not_expressed": "未表达", "background_only": "仅作背景",
                     "conflicting": "存在冲突"}
HTML_NAME = "图片评分报告.html"
XLSX_NAME = "图片评分明细.xlsx"
DOCX_NAME = "图片效果审阅.docx"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def esc(value):
    return html.escape(str(value if value is not None else ""), quote=True)


def number(value, digits=4):
    return f"{value:.{digits}f}" if isinstance(value, (float, int)) else "—"


def score_rows(ranking):
    rows = {}
    for item in ranking.get("ranked_candidates", []) + ranking.get("rejected_candidates", []):
        rows[item["candidate_id"]] = item
    return rows


def collect(job):
    manifest = load(job / "entity_manifest.json")
    entities, profile = [], None
    for index, item in enumerate(manifest, 1):
        checkpoint = load(job / "checkpoints" / (item["entity_key"] + ".json"))
        if checkpoint.get("status") != "completed":
            raise ValueError("Entity did not complete scoring: " + item["entity_key"])
        directory = Path(checkpoint["artifact_dir"])
        data = load(directory / "4_kg_aware_candidate_consistency_ranking.json")["data"]
        image_ranking = data["image_ranking"]
        best = image_ranking["best_candidate_id"]
        scored = score_rows(image_ranking)
        # Recognition failures have pixels and an audit, but deliberately no
        # Stage 4 score. Show them without fabricating a zero quality score.
        for path in (directory / "generated_images").glob("*.png"):
            if path.stem in scored:
                continue
            metadata = load(path.with_suffix(".json"))
            if not metadata.get("image_text_edit") or not metadata.get("image_text_verification"):
                raise ValueError("Generated image has no scoring or text-verification record: " + str(path))
            scored[path.stem] = {"candidate_id": path.stem, "scores": {"components": {}}, "final_score": None,
                "scoring_deferred": True, "gate": {"decision": "not_evaluated"}, "repair_eligible": False,
                **{key: metadata.get(key) for key in ("source_candidate_id", "reflection_kind", "expression_target",
                                                     "image_text_edit", "image_text_verification")}}
        profile = data["ranking_profile"]
        assert profile["candidate_score_weights"]["image"] == {"clip": .2, "blip_itm": .3, "judge": .5}
        description = load(directory / "entity_description.json")
        calls = [json.loads(line) for line in (directory / "ranking_model_calls.jsonl").read_text().splitlines() if line.strip()]
        source_hashes = {image["candidate_id"]: image["image_sha256"] for image in item["source_images"]}
        candidates = []
        for candidate_id, score in sorted(scored.items(), key=lambda pair: (pair[0].startswith("image_safe_"), pair[0])):
            if not re.fullmatch(r"image_(?:safe_)?\d+", candidate_id):
                raise ValueError("Unexpected candidate ID")
            path = directory / "generated_images" / (candidate_id + ".png")
            metadata = load(path.with_suffix(".json"))
            assert (metadata["entity_key"], metadata["candidate_id"]) == (item["entity_key"], candidate_id)
            with Image.open(path) as opened:
                opened.verify()
            digest = sha256(path)
            if candidate_id in source_hashes:
                assert digest == source_hashes[candidate_id], (item["entity_key"], candidate_id, "source bytes changed")
            components = score["scores"]["components"]
            rubric_data = score.get("judge_rubrics", {})
            dimensions = rubric_data.get("rubric_scores", {})
            judge_valid = bool(dimensions) and isinstance(components.get("gpt4omini_judge"), (int, float))
            errors = []
            deferred = score.get("scoring_deferred", False)
            if deferred:
                errors.append({"error_type": "TextVerificationFailed", "message": "文字检查未通过，未进行 Stage 4 评分",
                               "validation_errors": []})
            elif not judge_valid:
                for call in calls:
                    if call.get("candidate_id") != candidate_id or call.get("scorer") != "gpt4omini_judge" or call.get("status") != "failed":
                        continue
                    details = call.get("details", {})
                    attempts = details.get("validation_attempts", [])
                    errors.append({"error_type": details.get("error_type", "ScoringError"),
                                   "message": details.get("error", "Judge 未返回有效评分"),
                                   "validation_errors": [a.get("error", a.get("errors", [])) for a in attempts]})
            elif all(key in components for key in ("clip", "blip_itm", "gpt4omini_judge")):
                expected = .2 * components["clip"] + .3 * components["blip_itm"] + .5 * components["gpt4omini_judge"]
                caps = rubric_data.get("rubric_aggregation", {}).get("caps", {})
                expected = min([expected] + list(caps.values()))
                assert abs(expected - score["final_score"]) < 1e-7, (item["entity_key"], candidate_id, "score mismatch")
            else:
                # A valid Judge can reject an identity mismatch before the
                # engine loads or runs either local visual matching scorer.
                assert score.get("gate", {}).get("decision") == "reject" and score["final_score"] == 0
            candidate = {"candidate_id": candidate_id, "selected": candidate_id == best,
                "is_repair": candidate_id.startswith("image_safe_"),
                "source_candidate_id": score.get("source_candidate_id"),
                "rank": score.get("rank"), "prompt": metadata["positive_prompt"],
                "negative_prompt": metadata.get("negative_prompt", ""),
                "image_source": str(path.resolve()), "image_sha256": digest,
                "seed": metadata.get("seed"), "width": metadata.get("width"), "height": metadata.get("height"),
                "steps": metadata.get("steps"), "guidance_scale": metadata.get("guidance_scale"),
                "candidate_kind": metadata.get("image_candidate_kind", "repair" if candidate_id.startswith("image_safe_") else "distinct_prompt"),
                "prompt_source_candidate_id": metadata.get("prompt_source_candidate_id"),
                "scoring_status": "not_evaluated" if deferred else "scored" if judge_valid else "failed",
                "final_score": score["final_score"], "clip": components.get("clip"),
                "blip_itm": components.get("blip_itm"), "judge": components.get("gpt4omini_judge"),
                "judge_rubrics": dimensions, "judge_aggregation": rubric_data.get("rubric_aggregation", {}),
                "gate": score.get("gate", {}), "observation": score.get("observation", {}),
                "fact_expression_checks": rubric_data.get("fact_expression_checks", []),
                "visual_observations": rubric_data.get("visual_observations", []),
                "repair_suggestions": rubric_data.get("repair_suggestions", []),
                "unverified_additions": rubric_data.get("unverified_additions", []),
                "repair_eligible": score.get("repair_eligible"), "repair_outcomes": score.get("repair_outcomes", []),
                **{key: score.get(key) for key in ("reflection_kind", "expression_target", "expression_review",
                                                  "expression_outcomes", "expression_eligible", "expression_skip_reason",
                                                  "image_reflection_review", "repair_acceptance_scope", "visual_repair_outcomes",
                                                  "image_text_edit", "image_text_verification")},
                "errors": errors,
            }
            candidates.append(candidate)
        assert len([c for c in candidates if not c["is_repair"]]) == 3
        assert {p.stem for p in (directory / "generated_images").glob("*.png")} == set(scored)
        assert sum(c["selected"] for c in candidates) == 1
        reflection = load(directory / "reflection_summary.json")
        feedback = reflection.get("feedback", {}).get("candidate_feedback", [])
        operations = [{"candidate_id": entry.get("candidate_id"), "operations": entry.get("operations", [])}
                      for entry in feedback]
        entities.append({"index": index, "entity_id": item["entity_id"], "entity_key": item["entity_key"],
            "label": item["label"], "description": description.get("description", ""),
            "best_candidate_id": best, "best_score": next(c["final_score"] for c in candidates if c["selected"]),
            "artifact_source": str(directory.resolve()), "seconds": checkpoint.get("seconds"),
            "reflection_attempted": bool(reflection.get("attempted")), "reflection_operations": operations,
            "candidates": candidates})
    candidates = [c for e in entities for c in e["candidates"]]
    summary = {"entity_count": len(entities), "candidate_count": len(candidates),
               "initial_image_count": sum(not c["is_repair"] for c in candidates),
               "repair_image_count": sum(c["is_repair"] for c in candidates),
               "selected_image_count": sum(c["selected"] for c in candidates),
               "scored_candidate_count": sum(c["scoring_status"] == "scored" for c in candidates),
               "scoring_failure_count": sum(c["scoring_status"] == "failed" for c in candidates),
               "text_verification_skipped_count": sum(c["scoring_status"] == "not_evaluated" for c in candidates),
               "gate_rejected_count": sum(c["gate"].get("decision") == "reject" for c in candidates),
               "valid_judge_rejected_count": sum(c["scoring_status"] == "scored" and c["gate"].get("decision") == "reject" for c in candidates),
               "seed_variant_count": sum(c["candidate_kind"] == "seed_variant" for c in candidates),
               "reflection_entity_count": sum(e["reflection_attempted"] for e in entities),
               "mean_best_score": statistics.mean(e["best_score"] for e in entities),
               "best_score_min": min(e["best_score"] for e in entities), "best_score_max": max(e["best_score"] for e in entities)}
    return {"exported_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "source_job": str(job), "summary": summary, "ranking_profile": profile, "entities": entities}


def prepare_images(report, output):
    for entity in report["entities"]:
        for candidate in entity["candidates"]:
            basename = str(entity["entity_id"]) + "/" + candidate["candidate_id"]
            relative = "images/" + basename + ".png"
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate["image_source"], target)
            assert sha256(target) == candidate["image_sha256"]
            preview = output / "previews" / (basename + ".jpg")
            preview.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(target) as image:
                image = image.convert("RGB")
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                image.save(preview, "JPEG", quality=85, optimize=True)
            candidate["image_path"] = relative
            candidate["preview_path"] = preview.relative_to(output).as_posix()
            candidate["_preview_url"] = "data:image/jpeg;base64," + base64.b64encode(preview.read_bytes()).decode("ascii")


def kind_label(candidate):
    if candidate.get("reflection_kind") == "expression":
        return "Reflection 表达改进图"
    if candidate["is_repair"]:
        return "Reflection 修复图"
    return "同提示词 · 不同种子" if candidate["candidate_kind"] == "seed_variant" else "独立提示词"


def error_text(candidate):
    parts = []
    for error in candidate["errors"]:
        if error["error_type"] == "URLError":
            parts.append("Judge 接口连接失败（ConnectError）")
        elif error["error_type"] == "GPT4OMiniJudgeParseError":
            parts.append("Judge 输出未通过结构校验")
        else:
            parts.append(error["error_type"] + ": " + str(error["message"]))
        parts.extend(str(value) for value in error["validation_errors"][:3])
    return "；".join(parts) or "Judge 未返回有效评分"


def fact_rows(candidate):
    expressions = {check["check_id"]: check for check in candidate["fact_expression_checks"]}
    observations = {row["id"]: row["description"] for row in candidate["visual_observations"]}
    for check in candidate["observation"].get("fact_checks", []):
        expression = expressions.get(check["check_id"], {})
        status = check.get("status", "")
        expression_status = expression.get("status", "")
        yield (
            check["check_id"], check.get("claim", check.get("expected", "")),
            STATUS.get(status, status), check.get("observed", ""), check.get("reason", ""),
            EXPRESSION_STATUS.get(expression_status, expression_status or "无保存记录"),
            expression.get("reason", ""),
            "\n".join(observations.get(ref, ref) for ref in expression.get("evidence_refs", [])),
        )


def fact_table_html(facts):
    if not facts:
        return '<p class="candidate-meta">无有效逐事实观察。</p>'
    rows = []
    for _, claim, status, observed, reason, expression, expression_reason, evidence in facts:
        pixels = "<br>".join(esc(line) for line in evidence.splitlines())
        evidence_html = f'<br><small>像素证据：{pixels}</small>' if pixels else ""
        rows.append(
            f'<tr><td colspan="2"><b>{esc(claim)}</b></td></tr>'
            f'<tr><td><b>{esc(status)}</b><br>{esc(observed)}<br><small>{esc(reason)}</small></td>'
            f'<td><b>{esc(expression)}</b><br>{esc(expression_reason)}{evidence_html}</td></tr>'
        )
    return ('<div class="fact-scroll"><table style="table-layout:fixed"><thead><tr>'
            '<th scope="col">事实核实</th><th scope="col">画面表达</th>'
            '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


def candidate_html(candidate):
    badges = []
    if candidate["selected"]:
        badges.append('<span class="badge best">最终最佳</span>')
    if candidate["is_repair"]:
        label = "表达改进" if candidate.get("reflection_kind") == "expression" else "Reflection 修复"
        badges.append(f'<span class="badge repair">{label}</span>')
    if candidate["scoring_status"] == "failed":
        badges.append('<span class="badge failed">评分失败</span>')
    elif candidate["scoring_status"] == "not_evaluated":
        badges.append('<span class="badge failed">文字检查未通过 · 未评分</span>')
    elif candidate["gate"].get("decision") == "reject":
        badges.append('<span class="badge failed">身份不符 · 拒绝</span>')
    if candidate["repair_eligible"] is False:
        badges.append('<span class="badge warn">修复有效性未确认</span>')
    metrics = "".join(f'<div><span>{label}</span><strong>{number(candidate[key])}</strong></div>'
                      for key, label in (("clip", "CLIP"), ("blip_itm", "BLIP"), ("judge", "Judge")))
    rubric_rows = []
    for key, label in RUBRICS:
        dimension = candidate["judge_rubrics"].get(key, {})
        rubric_rows.append(f'<div class="rubric"><b>{label}<span>{esc(dimension.get("score", "—"))} / 4</span></b>'
                           f'<p>{esc(dimension.get("reason", "本候选无有效评分"))}</p></div>')
    facts = list(fact_rows(candidate))
    error = f'<div class="error-note">{esc(error_text(candidate))}<br>记录中的总分为 0；此值表示评分失败，不代表正常质量评分。</div>' if candidate["scoring_status"] == "failed" else ""
    if candidate["scoring_status"] == "not_evaluated":
        error = '<div class="error-note">文字检查未通过，未进入 Stage 4；没有质量评分，原图保留。</div>'
    if candidate["scoring_status"] == "scored" and candidate["gate"].get("decision") == "reject":
        error = '<div class="error-note">Judge 判定实体身份不匹配，候选被拒绝；CLIP / BLIP 未继续计算，因此显示为 —。</div>'
    repair_note = ""
    if candidate.get("reflection_kind") == "expression":
        plan = candidate.get("expression_target") or {}
        review = candidate.get("expression_review") or {}
        check = review.get("check") or {}
        result = "可入选" if candidate.get("expression_eligible") else "未通过表达改进验收"
        repair_note = (f'<p class="candidate-meta">表达目标：{esc(plan.get("visual_detail", ""))}<br>'
                       f'复评：{esc(check.get("status", "uncertain"))} · {result}<br>'
                       f'{esc(check.get("reason", candidate.get("expression_skip_reason", "")))}</p>')
    if candidate["repair_eligible"] is False:
        outcomes = "、".join(str(item.get("status", "")) for item in candidate["repair_outcomes"])
        repair_note = f'<p class="error-note">修复效果判定：{esc(outcomes)}。修复图未进入最终优选，原最佳图保留。</p>'
    comparison = (candidate.get("image_reflection_review") or {}).get("comparison") or {}
    if comparison:
        rows = []
        for key, label in (("goals", "指定目标"), ("preservation_checks", "原有内容"), ("quality_checks", "画面质量")):
            for item in comparison.get(key, []):
                state = (item.get("before_status", "") + " → " + item.get("after_status", "")) if key == "goals" else item.get("status", "")
                rows.append(f'<tr><td>{label}</td><td>{esc(item.get("issue_id") or item.get("check_id") or item.get("dimension"))}</td>'
                            f'<td>{esc(state)}</td><td>{esc(item.get("reason", ""))}</td></tr>')
        repair_note += ('<details><summary>原图与新图对比验收</summary><table><thead><tr>'
                        '<th>检查类型</th><th>目标</th><th>结果</th><th>像素对比结论</th></tr></thead><tbody>'
                        + ''.join(rows) + '</tbody></table></details>')
    if candidate.get("repair_acceptance_scope") == "visible_error_correction_only" and candidate.get("repair_eligible"):
        repair_note += '<p class="candidate-meta">可见错误修复已通过；完整历史关系的逐事实核实结果另行保留。</p>'
    if candidate.get("image_text_edit"):
        audit = candidate.get("image_text_verification") or {}
        repair_note += (f'<p class="candidate-meta">来源说明性标注 · 文字转写检查：{esc(audit.get("status", "未检查"))}。'
                        '程序添加的文字不能证明原始封面、身份或历史关系。</p>')
        repair_note += '<details><summary>准确文字与实际转写</summary><pre>' + esc(json.dumps(
            audit.get("checks", []), ensure_ascii=False, indent=2)) + '</pre></details>'
    prompt_label = "文字排版指令" if candidate.get("image_text_edit") else "实际用于 SDXL 的 Prompt"
    return f'''<article class="candidate {'selected' if candidate['selected'] else ''}">
      <div class="candidate-title"><b>{esc(candidate['candidate_id'])}</b><div>{''.join(badges)}</div></div>
      <a class="image-link" href="{esc(candidate['image_path'])}" target="_blank" rel="noopener" title="打开完整 1024px 原图">
        <img loading="lazy" width="512" height="512" src="{candidate['_preview_url']}" alt="{esc(candidate['candidate_id'])}"></a>
      <div class="score-row"><span>综合分 <small>0–1</small></span><strong>{number(candidate['final_score'])}</strong></div>
      <div class="score-bar"><i style="width:{(candidate['final_score'] or 0)*100:.3f}%"></i></div>
      <div class="metrics">{metrics}</div>{error}{repair_note}
      <div class="candidate-meta">{esc(kind_label(candidate))} · seed {esc(candidate['seed'])} · 排名 {esc(candidate['rank'])}</div>
      <div class="prompt-label">{prompt_label}</div><pre class="prompt">{esc(candidate['prompt'])}</pre>
      <details><summary>Judge 四项分数与理由</summary>{''.join(rubric_rows)}</details>
      <details><summary>逐事实观察（{len(facts)} 项）</summary>{fact_table_html(facts)}</details>
    </article>'''


def write_html(report, output):
    summary = report["summary"]
    sections = []
    options = []
    for entity in report["entities"]:
        candidates = entity["candidates"]
        has_failure = any(c["scoring_status"] == "failed" for c in candidates)
        has_variant = any(c["candidate_kind"] == "seed_variant" for c in candidates)
        options.append(f'<option value="entity-{entity["index"]}">{entity["index"]:02d} · {esc(entity["label"])}</option>')
        reflection = ""
        if entity["reflection_attempted"]:
            operations = [o for group in entity["reflection_operations"] for o in group["operations"]]
            detail = " ".join(o.get("observed") or o.get("visual_edit", "") for o in operations)
            reflection = f'<div class="reflection-note"><b>本实体触发 Reflection</b> · {esc(detail)}<br>下方展示 3 张初始图和 1 张修复图。最终选择以绿色标记为准。</div>'
        sections.append(f'''<section class="entity" id="entity-{entity['index']}" data-order="{entity['index']}"
          data-search="{esc((entity['label']+' '+entity['entity_key']).casefold())}" data-best="{entity['best_score']}"
          data-reflection="{int(entity['reflection_attempted'])}" data-failure="{int(has_failure)}" data-variant="{int(has_variant)}">
          <div class="entity-heading"><div><span class="eyebrow">ENTITY {entity['index']:02d} / {summary['entity_count']}</span>
          <h2>{esc(entity['label'])}</h2><p class="entity-key">{esc(entity['entity_key'])} · 整数 ID {entity['entity_id']}</p></div>
          <div class="best-summary"><span>最终最佳 · {esc(entity['best_candidate_id'])}</span><strong>{number(entity['best_score'])}</strong></div></div>
          {f'<p class="description">已有描述：{esc(entity["description"])}</p>' if entity['description'] else ''}
          {reflection}<div class="candidates">{''.join(candidate_html(c) for c in candidates)}</div></section>''')
    document = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MKG-Y · 50 个实体图片效果审阅</title><style>
:root{--ink:#1c2b3b;--muted:#617486;--line:#dce4eb;--blue:#1b5d86;--green:#177b5d;--paper:#f3f6f9}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:system-ui,-apple-system,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;line-height:1.55}a{color:var(--blue)}.page{max-width:1550px;margin:auto;padding:30px 28px 80px}.hero{background:#17354c;color:#fff;border-radius:14px;padding:30px 34px}.eyebrow{font-size:11px;letter-spacing:.15em;color:#7790a4;font-weight:700}.hero .eyebrow{color:#b4d2e5}h1{font-size:32px;line-height:1.25;margin:8px 0 12px}.hero p{margin:0;color:#d7e5ef}.stats{display:flex;gap:32px;flex-wrap:wrap;margin-top:24px}.stats div{display:flex;flex-direction:column}.stats b{font-size:28px}.stats span{font-size:12px;color:#bad0df}.downloads{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}.downloads a{background:#fff;padding:8px 14px;text-decoration:none;border:1px solid var(--line);border-radius:7px;font-size:13px}.method{font-size:13px;color:var(--muted);margin:18px 0}.method details{margin-top:8px}.controls{position:sticky;top:0;z-index:3;display:flex;align-items:center;gap:10px;flex-wrap:wrap;background:rgba(243,246,249,.98);padding:14px 0;border-bottom:1px solid var(--line)}input,select{font:inherit;font-size:13px;padding:9px 10px;border:1px solid #c7d4df;border-radius:6px;background:#fff;color:var(--ink)}input{min-width:250px;flex:1}label{font-size:13px;white-space:nowrap}label input{min-width:0;margin-right:6px}.visible-count{font-size:12px;color:var(--muted)}.entity{margin-top:26px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:24px;scroll-margin-top:100px}.entity[hidden]{display:none}.entity-heading{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:18px}h2{font-size:24px;margin:3px 0;overflow-wrap:anywhere}.entity-key{font-size:12px;color:var(--muted);margin:0;overflow-wrap:anywhere}.best-summary{display:flex;flex-direction:column;text-align:right;white-space:nowrap;color:var(--green);font-size:12px}.best-summary strong{font-size:30px}.description{font-size:13px;color:var(--muted);margin:0 0 16px}.candidates{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;align-items:start}.candidate{border:1px solid var(--line);border-radius:9px;padding:12px;overflow:hidden;min-width:0}.candidate.selected{border:2px solid var(--green);padding:11px;background:#fcfffd}.candidate-title{display:flex;align-items:flex-start;justify-content:space-between;gap:6px;margin-bottom:10px;font-size:13px;min-height:24px}.candidate-title>div{display:flex;gap:4px;flex-wrap:wrap;justify-content:flex-end}.badge{padding:2px 6px;border-radius:4px;font-size:10px;white-space:nowrap}.badge.best{background:#e0f2e9;color:#146246}.badge.repair{background:#e7edf9;color:#4c4a91}.badge.failed{background:#ffe9e8;color:#a42d2d}.badge.warn{background:#fff0cf;color:#805414}.image-link{display:block;background:#eaf0f4;border-radius:5px;overflow:hidden}.image-link img{display:block;width:100%;height:auto;aspect-ratio:1;object-fit:contain}.score-row{display:flex;align-items:center;justify-content:space-between;margin-top:12px}.score-row span{font-size:13px}.score-row small{font-size:10px;color:var(--muted)}.score-row strong{font-size:24px;color:var(--blue)}.score-bar{height:4px;border-radius:3px;background:#e5edf4;margin:5px 0 12px;overflow:hidden}.score-bar i{display:block;height:100%;background:#3889aa}.metrics{display:flex;gap:9px;justify-content:space-between;border-bottom:1px solid var(--line);padding-bottom:10px}.metrics div{display:flex;flex-direction:column;font-size:12px}.metrics span{color:var(--muted);font-size:10px}.candidate-meta{font-size:11px;color:var(--muted);margin:10px 0}.prompt-label{font-size:11px;font-weight:700;color:var(--muted)}.prompt{font:12px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0 12px;min-height:118px;padding:9px;background:#f3f6fa;border-radius:5px}.candidate details{font-size:12px;border-top:1px solid var(--line);padding:9px 0 0;margin-top:8px}summary{cursor:pointer;font-weight:600}.rubric{padding:10px 0 0}.rubric b{display:flex;justify-content:space-between;gap:8px}.rubric p{font-size:11px;color:var(--muted);margin:5px 0}.fact-scroll{overflow:auto;max-height:360px}table{border-collapse:collapse;width:100%;font-size:10px}th,td{padding:7px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}th{background:#eef3f7;white-space:nowrap}td small{color:var(--muted)}.error-note{font-size:11px;overflow-wrap:anywhere;color:#92472b;background:#fff3e9;padding:9px;border-radius:5px;margin-top:10px}.reflection-note{font-size:12px;background:#edf1fc;border-left:3px solid #6978b5;padding:12px;margin-bottom:16px}.footer{font-size:12px;color:var(--muted);margin-top:30px}.empty{padding:70px;text-align:center;color:var(--muted)}body.only-best .candidate:not(.selected){display:none}body.only-best .candidates{grid-template-columns:minmax(0,450px)}@media(max-width:900px){.page{padding:14px}.hero{padding:24px}.stats{gap:20px}.candidates{grid-template-columns:1fr}.entity{padding:16px}.controls{position:static}.entity-heading{align-items:flex-start}.best-summary strong{font-size:23px}h2{font-size:20px}.prompt{min-height:0}.image-link img{max-height:550px}.candidate-title{font-size:14px}}@media print{body{background:#fff}.page{max-width:none;padding:0}.hero{background:#fff;color:#17354c;border:1px solid #ddd}.hero p,.stats span{color:#617486}.controls,.downloads{display:none}.entity{break-before:page;border:0;padding:0}.candidate{break-inside:avoid}.prompt{font-size:9px;min-height:0}.candidates{gap:8px}.score-row strong{font-size:18px}}
</style></head><body><main class="page"><header class="hero"><span class="eyebrow">MKG-Y / IMAGE REVIEW</span>
<h1>50 个实体 · 生成图片与评分</h1><p>逐张查看实际出图 Prompt、候选图片与 Stage 4 评分；绿色标记为最终最佳图。</p>
<div class="stats">__STATS__</div></header><div class="downloads"><a href="图片效果审阅.docx">下载 Word 图文版</a><a href="图片评分明细.xlsx">下载 Excel 评分表</a><a href="逐图评分.csv">下载 CSV</a><a href="review_data.json">完整整理数据</a></div>
<div class="method">综合分、CLIP、BLIP、Judge 为 0–1；Judge 四项维度为 0–4。总分按 20% CLIP + 30% BLIP + 50% Judge 融合，并受实体语义和事实表达上限约束。<br>
Judge 模型：gpt-6-luna。3 张评分失败的候选已明确标注，其记录中的 0 分不能视为正常质量评分；另有 1 张被 Judge 以身份不符拒绝，未继续计算 CLIP / BLIP。修复图还需通过修复有效性检查才能参与最终优选。
<details><summary>阅读说明</summary>图片点击后可打开原始 PNG。Prompt 为实际提交 SDXL 的原文，保留英文；同一提示词的不同种子变体单独标注。缩略图已嵌入本 HTML，单独打开也能浏览全部图片；完整原图位于随附 images/ 目录。每实体仍保留全部候选，报告未重新生成或重新评分。</details></div>
<div class="controls"><input id="query" type="search" placeholder="搜索实体名称或 ID…" aria-label="搜索实体"><select id="filter" aria-label="筛选"><option value="all">全部实体</option><option value="reflection">仅 Reflection</option><option value="failure">含评分失败</option><option value="variant">含种子变体</option></select><select id="sort" aria-label="排序"><option value="order">实体原顺序</option><option value="high">最佳分从高到低</option><option value="low">最佳分从低到高</option></select><label><input type="checkbox" id="best-only">只看最佳图</label><select id="jump" aria-label="跳转实体"><option value="">跳转实体…</option>__OPTIONS__</select><span class="visible-count" id="visible-count"></span></div>
<div id="entities">__SECTIONS__</div><div id="empty" class="empty" hidden>没有匹配的实体。</div><p class="footer">整理时间：__DATE__（北京时间）。来源：已完成的随机 50 实体 Stage 4 / Reflection 任务。原始数据与评分文件保持原样。</p></main>
<script>
const holder=document.getElementById('entities'),sections=Array.from(holder.children),query=document.getElementById('query'),filter=document.getElementById('filter'),sort=document.getElementById('sort');
function update(){let n=0;const term=query.value.trim().toLowerCase();sections.forEach(e=>{const ok=(!term||e.dataset.search.includes(term))&&(filter.value==='all'||e.dataset[filter.value]==='1');e.hidden=!ok;if(ok)n++;});const ordered=sections.slice().sort((a,b)=>sort.value==='order'?Number(a.dataset.order)-Number(b.dataset.order):sort.value==='high'?Number(b.dataset.best)-Number(a.dataset.best):Number(a.dataset.best)-Number(b.dataset.best));ordered.forEach(e=>holder.appendChild(e));document.getElementById('visible-count').textContent=n+' / '+sections.length+' 个实体';document.getElementById('empty').hidden=n>0;}
query.addEventListener('input',update);filter.addEventListener('change',update);sort.addEventListener('change',update);document.getElementById('best-only').addEventListener('change',e=>document.body.classList.toggle('only-best',e.target.checked));document.getElementById('jump').addEventListener('change',e=>{if(e.target.value){query.value='';filter.value='all';update();document.getElementById(e.target.value).scrollIntoView();}});update();
</script></body></html>'''
    stat_html = "".join(f'<div><b>{value}</b><span>{label}</span></div>' for value, label in (
        (summary["entity_count"], "实体"), (summary["initial_image_count"], "初始候选图"),
        (summary["repair_image_count"], "Reflection 修复图"), (summary["selected_image_count"], "最终最佳图"),
        (summary["scoring_failure_count"], "候选评分失败")))
    document = document.replace("__STATS__", stat_html).replace("__OPTIONS__", "".join(options)).replace("__SECTIONS__", "".join(sections)).replace("__DATE__", esc(report["exported_at"]))
    (output / HTML_NAME).write_text(document, encoding="utf-8")


def flat_rows(report):
    result = []
    for entity in report["entities"]:
        for candidate in entity["candidates"]:
            row = {"序号": entity["index"], "实体名称": entity["label"], "实体键": entity["entity_key"],
                   "实体整数ID": entity["entity_id"], "候选ID": candidate["candidate_id"],
                   "最终最佳": "是" if candidate["selected"] else "否", "候选类型": kind_label(candidate),
                   "评分状态": {"scored": "已评分", "failed": "评分失败", "not_evaluated": "文字检查未通过，未评分"}[candidate["scoring_status"]],
                   "门槛结果": {"reject": "拒绝", "pass": "通过"}.get(candidate["gate"].get("decision"), "未评估"),
                   "综合分_0到1": candidate["final_score"], "CLIP_0到1": candidate["clip"],
                   "BLIP_0到1": candidate["blip_itm"], "Judge_0到1": candidate["judge"]}
            for key, label in RUBRICS:
                row[label + "_0到4"] = candidate["judge_rubrics"].get(key, {}).get("score")
            row.update({"随机种子": candidate["seed"], "实际生成Prompt": candidate["prompt"],
                        "原图相对路径": candidate["image_path"], "评分失败原因": error_text(candidate) if candidate["scoring_status"] == "failed" else "",
                        "修复可入选": "未确认" if candidate["repair_eligible"] is False else "不适用" if not candidate["is_repair"] else "是"})
            if candidate.get("reflection_kind") == "expression":
                row["修复可入选"] = "不适用（表达改进）"
            row.update({"Reflection类型": candidate.get("reflection_kind") or ("事实纠错" if candidate["is_repair"] else "无"),
                        "表达改进可入选": ("是" if candidate.get("expression_eligible") else "否")
                        if candidate.get("reflection_kind") == "expression" else "不适用",
                        "表达改进目标": (candidate.get("expression_target") or {}).get("visual_detail", ""),
                        "表达改进验收原因": candidate.get("expression_skip_reason") or ""})
            for key, label in RUBRICS:
                row[label + "评分理由"] = candidate["judge_rubrics"].get(key, {}).get("reason", "")
            result.append((row, entity, candidate))
    return result


def write_tables(report, output):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.drawing.image import Image as SheetImage
    from openpyxl.utils import get_column_letter
    rows = flat_rows(report)
    with (output / "逐图评分.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0][0]))
        writer.writeheader()
        writer.writerows(row for row, _, _ in rows)
    book = Workbook()
    summary = book.active
    summary.title = "实体汇总"
    summary.append(["序号", "实体名称", "实体键", "最佳候选", "最佳综合分", "候选数", "Reflection", "候选评分失败数", "最佳原图"])
    for entity in report["entities"]:
        best = next(c for c in entity["candidates"] if c["selected"])
        summary.append([entity["index"], entity["label"], entity["entity_key"], entity["best_candidate_id"], entity["best_score"],
                        len(entity["candidates"]), "触发" if entity["reflection_attempted"] else "未触发",
                        sum(c["scoring_status"] == "failed" for c in entity["candidates"]), best["image_path"]])
        summary.cell(summary.max_row, 9).hyperlink = best["image_path"]
        summary.cell(summary.max_row, 9).style = "Hyperlink"
    detail = book.create_sheet("逐图评分与Prompt")
    headers = list(rows[0][0]) + ["图片预览"]
    detail.append(headers)
    for index, (row, entity, candidate) in enumerate(rows, 2):
        detail.append(list(row.values()))
        detail.row_dimensions[index].height = 115
        image = SheetImage(str(output / candidate["preview_path"]))
        image.width = 145
        image.height = 145
        detail.add_image(image, f"{get_column_letter(len(headers))}{index}")
        if candidate["selected"]:
            for cell in detail[index]:
                cell.fill = PatternFill("solid", fgColor="E6F3EB")
        if candidate["scoring_status"] == "failed":
            detail.cell(index, 8).fill = PatternFill("solid", fgColor="FFE3E0")
        path_column = headers.index("原图相对路径") + 1
        detail.cell(index, path_column).hyperlink = candidate["image_path"]
        detail.cell(index, path_column).style = "Hyperlink"
    facts = book.create_sheet("逐事实观察")
    facts.append(["实体名称", "实体键", "候选 ID", "最终选中", "检查 ID", "事实", "事实核实",
                  "实际观察", "核实理由", "画面表达", "表达理由", "表达像素证据"])
    for _, entity, candidate in rows:
        for fact in fact_rows(candidate):
            facts.append([entity["label"], entity["entity_key"], candidate["candidate_id"],
                          "是" if candidate["selected"] else "否", *fact])
    note = book.create_sheet("阅读说明")
    for row in [
        ["范围", f"{report['summary']['entity_count']} 个实体，150 张初始图片 + 1 张修复图"],
        ["总分", "0–1，融合 20% CLIP + 30% BLIP + 50% Judge，再应用实体语义与事实表达上限"],
        ["Judge 维度", "实体语义、事实表达一致性、视觉语义覆盖、视觉可用性；各 0–4"],
        ["逐事实观察", "事实核实记录图片能否支持该事实；画面表达记录图片呈现了哪些相关内容。无法核实的事实也可能被部分表达。"],
        ["模型", "gpt-6-luna；评分版本 " + report["ranking_profile"]["score_version"]],
        ["评分失败", "3 张候选无有效 Judge 评分；保存的 0 分是失败结果，不是正常质量分"],
        ["修复结果", "His Guardian Auto 生成 1 张修复图并复评；修复有效性未确认，最终仍保留原 image_003"],
        ["图片", "预览嵌入 Excel；点击原图相对路径可打开随附 images/ 中的完整 PNG"],
        ["实际 Prompt", "逐图评分表保留了实际提交 SDXL 的完整 Prompt，没有翻译或改写"],
        ["来源任务", report["source_job"]],
    ]:
        note.append(row)
    for sheet in book:
        sheet.freeze_panes = "D2" if sheet is detail else "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 28
        for cell in sheet[1]:
            cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="17354C")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        for column in range(1, sheet.max_column + 1):
            sheet.column_dimensions[get_column_letter(column)].width = 17
    for key, width in (("B", 34), ("C", 44), ("I", 46)):
        summary.column_dimensions[key].width = width
    for index, header in enumerate(headers, 1):
        width = 72 if "Prompt" in header else 65 if "理由" in header or "原因" in header else 40 if header in {"实体名称", "实体键", "原图相对路径"} else 23 if header == "图片预览" else 18
        detail.column_dimensions[get_column_letter(index)].width = width
        if "0到" in header:
            for row_index in range(2, detail.max_row + 1):
                detail.cell(row_index, index).number_format = "0.0000" if "0到1" in header else "0"
    note.column_dimensions["A"].width = 22
    note.column_dimensions["B"].width = 115
    facts.freeze_panes = "E2"
    for col in ("F", "H", "I", "K", "L"):
        facts.column_dimensions[col].width = 58
    for index in range(2, facts.max_row + 1):
        facts.row_dimensions[index].height = 66
    for index in range(1, note.max_row + 1):
        note.row_dimensions[index].height = 38
    book.save(output / XLSX_NAME)


def write_word(report, output):
    from docx import Document
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.6), Cm(1.4)
    section.left_margin = section.right_margin = Cm(1.5)
    normal = document.styles["Normal"]
    normal.font.name = "Liberation Sans"
    normal.font.size = Pt(9)
    normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Noto Sans CJK SC")
    normal.paragraph_format.space_after = Pt(4)
    for name in ("Title", "Heading 1", "Heading 2"):
        document.styles[name].font.color.rgb = RGBColor.from_string("17354C")
        document.styles[name].element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Noto Sans CJK SC")
    document.add_heading("MKG-Y 图片效果审阅", 0)
    document.add_paragraph("随机 50 个实体 · 150 张初始候选图 · 1 张 Reflection 修复图")
    document.add_paragraph("本册逐实体展示初始 3 张图片、实际 SDXL Prompt 及评分。Reflection 修复图在册末单独对比。完整评分理由与逐事实检查见随附 HTML，结构化明细见 Excel。")
    document.add_heading("评分口径", 1)
    document.add_paragraph("综合分、CLIP、BLIP、Judge 均为 0–1；Judge 的实体语义、事实表达一致性、视觉语义覆盖、视觉可用性各为 0–4。总分按 20% CLIP + 30% BLIP + 50% Judge 融合，再应用实体语义与事实表达上限。Judge 模型为 gpt-6-luna。")
    document.add_paragraph("共有 3 张候选因接口连接或输出校验失败而缺少有效评分，已单独标注。它们记录中的综合分为 0，不能视为正常质量评价。所有 50 个实体均有其他有效候选，并已选出最佳图。")
    document.add_heading("实体目录", 1)
    for entity in report["entities"]:
        document.add_paragraph(f"{entity['index']:02d}. {entity['label']}  |  {entity['best_candidate_id']}  |  {entity['best_score']:.4f}", style="Normal")

    def add_card(cell, candidate, width):
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        properties = cell._tc.get_or_add_tcPr()
        if candidate["selected"]:
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "ECF7F0")
            properties.append(shade)
        p = cell.paragraphs[0]
        p.add_run(candidate["candidate_id"] + ("  ★ 最佳" if candidate["selected"] else "")).bold = True
        cell.add_paragraph().add_run().add_picture(str(output / candidate["preview_path"]), width=Cm(width))
        p = cell.add_paragraph()
        p.add_run("综合分 " + number(candidate["final_score"])).bold = True
        cell.add_paragraph(f"CLIP {number(candidate['clip'])}  |  BLIP {number(candidate['blip_itm'])}\nJudge {number(candidate['judge'])}")
        dimensions = " / ".join(str(candidate["judge_rubrics"].get(key, {}).get("score", "—")) for key, _ in RUBRICS)
        cell.add_paragraph("四项（0–4）：" + dimensions)
        cell.add_paragraph(kind_label(candidate) + "\nseed " + str(candidate["seed"]))
        cell.add_paragraph("实际生成 Prompt：").runs[0].bold = True
        cell.add_paragraph(candidate["prompt"])
        if candidate["scoring_status"] == "failed":
            kinds = {error["error_type"] for error in candidate["errors"]}
            short_error = "Judge 接口连接失败" if "URLError" in kinds else "Judge 输出未通过结构校验"
            p = cell.add_paragraph("评分失败：" + short_error + "。完整错误见 HTML / Excel 明细。")
            for run in p.runs:
                run.font.color.rgb = RGBColor.from_string("A03A2D")
        elif candidate["gate"].get("decision") == "reject":
            cell.add_paragraph("身份不符，被 Judge 拒绝；CLIP / BLIP 未继续计算。")
        if candidate["repair_eligible"] is False:
            cell.add_paragraph("修复有效性未确认，未进入最终优选。")
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(8)

    for entity in report["entities"]:
        document.add_page_break()
        document.add_heading(f"{entity['index']:02d}. {entity['label']}", 1)
        document.add_paragraph(f"{entity['entity_key']}  |  整数 ID {entity['entity_id']}  |  最佳 {entity['best_candidate_id']} · {entity['best_score']:.4f}")
        if entity["description"]:
            document.add_paragraph("已有描述：" + entity["description"])
        table = document.add_table(rows=1, cols=3)
        table.autofit = False
        for cell, candidate in zip(table.rows[0].cells, [c for c in entity["candidates"] if not c["is_repair"]]):
            cell.width = Cm(6)
            add_card(cell, candidate, 5.35)
        document.add_paragraph("四项顺序：实体语义 / 事实表达一致性 / 视觉语义覆盖 / 视觉可用性。")
        if entity["reflection_attempted"]:
            document.add_paragraph("本实体触发 Reflection，原图与修复图的对比见册末。")
    for entity in [e for e in report["entities"] if e["reflection_attempted"]]:
        document.add_page_break()
        document.add_heading("Reflection 对比 · " + entity["label"], 1)
        operations = [o for group in entity["reflection_operations"] for o in group["operations"]]
        document.add_paragraph("触发原因：" + " ".join(o.get("observed", "") for o in operations))
        repairs = [c for c in entity["candidates"] if c["is_repair"]]
        for repair in repairs:
            original = next(c for c in entity["candidates"] if c["candidate_id"] == repair["source_candidate_id"])
            table = document.add_table(rows=1, cols=2)
            table.autofit = False
            for cell, candidate in zip(table.rows[0].cells, (original, repair)):
                cell.width = Cm(9)
                add_card(cell, candidate, 7.9)
            document.add_paragraph("结果：修复图已经重新评分；修复目标是否解决仍为 uncertain，因此最终保留原 image_003。")
    document.core_properties.title = "MKG-Y 50 个实体图片效果审阅"
    document.core_properties.subject = "实际生成 Prompt、候选图片、Stage 4 评分与 Reflection"
    document.save(output / DOCX_NAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    job = args.job_dir.resolve()
    output = (args.output_dir or job / "review_50_entities").resolve()
    output.relative_to(job)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    report = collect(job)
    output.mkdir(parents=True)
    prepare_images(report, output)
    write_html(report, output)
    write_tables(report, output)
    write_word(report, output)
    for entity in report["entities"]:
        for candidate in entity["candidates"]:
            candidate.pop("_preview_url")
    (output / "review_data.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.txt").write_text(
        "先打开 图片评分报告.html，可搜索、筛选和并排查看图片。\n"
        "HTML 与 Excel 的逐事实观察同时展示事实核实和画面表达。\n"
        "图片效果审阅.docx 为可离线阅读的图文版；图片评分明细.xlsx 和 逐图评分.csv 为明细表。\n"
        "images/ 中为未经改动的全部 151 张原始 PNG；previews/ 为文档使用的预览。\n"
        "3 张无有效评分的候选已明确标记；全部 Prompt、分数及最佳图标记均来自保存结果。\n", encoding="utf-8")
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as package:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                package.write(path, path.relative_to(output.parent))
    print(json.dumps({"report_dir": str(output), "html": str(output / HTML_NAME),
                      "word": str(output / DOCX_NAME), "excel": str(output / XLSX_NAME),
                      "archive": str(archive), "summary": report["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
