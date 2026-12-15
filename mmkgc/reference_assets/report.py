"""Offline HTML review and machine-readable coverage reports."""
from __future__ import annotations

import csv
import html
from io import StringIO
import json
import os
from pathlib import Path
import tempfile

from .client import save_json
from .service import entity_filename


STATUS_LABELS = {"not_found": "未找到 ID 对应项", "id_conflict": "P646 未核实",
    "ambiguous": "多个对应项", "disambiguation_item": "对应消歧义页",
    "no_direct_image": "已对齐，无直接关联图片", "assets_available": "素材待审阅",
    "partial": "部分素材获取失败", "download_failed": "素材获取失败", "error": "接口或解析失败"}
USE_LABELS = {"appearance_reference": "外观参考候选", "identity_material": "身份素材",
              "scene_example": "场景示例", "reject": "拒绝", "uncertain": "不确定"}
PERMISSION_LABELS = {"allow": "可借鉴", "forbid": "禁止借鉴", "context_required": "需场景确认"}
CATEGORY_LABELS = {"subject_appearance": "主体外观", "clothing_accessory": "服装与道具", "background": "背景",
                   "other_subject": "其他主体", "lighting_composition": "光照与构图", "text_symbol": "文字与标志"}


def review_details(asset):
    review = asset.get("review", {})
    if not review:
        return "待审阅", ""
    label = USE_LABELS.get(review.get("decision"), "待审阅")
    if review.get("status") == "error":
        label = "审核错误，禁止采用"
    sections = [("允许借鉴", review.get("allowed_details", [])),
                ("禁止带入", review.get("forbidden_details", [])),
                ("需结合生成场景确认", review.get("context_required_details", [])),
                ("局限", review.get("limitations", [])),
                ("程序限制", review.get("program_reasons", []))]
    details = "".join(f'<p><b>{esc(title)}：</b>{esc("；".join(values)) or "无"}</p>' for title, values in sections)
    usage = review.get("usage_review", {})
    visual = review.get("visual", {})
    details = (f'<p>主体关系：{esc(usage.get("subject_relation", "未确认"))}；'
               f'时间一致性：{esc(review.get("temporal_status", usage.get("temporal_status", "未确认")))}</p>'
               f'<p>画面观察：{esc(visual.get("main_subject", "未完成"))}</p>'
               f'<p>判断理由：{esc(usage.get("reason", ""))}</p>' + details)
    permissions = []
    for item in review.get("detail_permissions", []):
        period = item.get("applicable_period", {})
        time_ids = period.get("asset_evidence_ids", []) + period.get("target_evidence_ids", [])
        reason = item.get("reason", "") + "；" + "；".join(item.get("program_reasons", []))
        permissions.append(f'<tr><td>{esc(item["id"])}：{esc(item["text"])}</td>'
            f'<td>{esc(CATEGORY_LABELS.get(item["category"], item["category"]))} / {esc(item["subject"])} / {esc(item["visibility"])}</td>'
            f'<td>{esc(PERMISSION_LABELS.get(item["permission"], item["permission"]))}</td>'
            f'<td>{esc(period.get("scope"))} / {esc(period.get("status"))} / {esc(", ".join(time_ids))}</td>'
            f'<td>{esc(reason)}</td></tr>')
    if permissions:
        details += ('<details><summary>逐项细节权限与适用时期</summary><div class="permission-table"><table>'
            '<thead><tr><th>观察</th><th>类别 / 归属 / 可见程度</th><th>权限</th><th>适用时期与证据</th><th>原因</th></tr></thead>'
            '<tbody>' + "".join(permissions) + '</tbody></table></div></details>')
    if review.get("error_message"):
        details += f'<p class="error">{esc(review["error_message"])}</p>'
    evidence = [{"id": row["id"], "kind": row["kind"], "text": row["text"]} for row in review.get("evidence", [])]
    details += ('<details><summary>引用证据（原文由程序还原）</summary><pre>'
                + esc(json.dumps(evidence, ensure_ascii=False, indent=2)) + '</pre></details>')
    return label, details


def esc(value):
    return html.escape(str(value or ""), quote=True)


def atomic_text(path, text):
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_reports(root: Path, rows, summary):
    save_json(root / "summary.json", summary)
    atomic_text(root / "manifest.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    stream = StringIO(newline="")
    fields = ("entity_key", "label", "status", "qid", "direct_file_count", "downloaded_count",
              "unique_downloaded_count", "total_seconds", "review_status", "review_decisions", "appearance_eligible", "error")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    sections = []
    for row in rows:
        alignment, assets = row["alignment"], row["assets"]
        downloaded = [asset for asset in assets if asset["status"] == "downloaded"]
        writer.writerow({"entity_key": row["entity_key"], "label": row["label"], "status": row["status"],
            "qid": alignment.get("qid", ""), "direct_file_count": row.get("direct_file_count", 0),
            "downloaded_count": len(downloaded),
            "unique_downloaded_count": sum(not asset.get("duplicate_of") for asset in downloaded),
            "review_status": row.get("reference_review", {}).get("status", "pending"),
            "review_decisions": "|".join(asset.get("review", {}).get("decision", "pending") for asset in assets),
            "appearance_eligible": sum(asset.get("appearance_reference_approved", False) for asset in assets),
            "total_seconds": row["timings"]["total_seconds"], "error": row.get("error_message", "")})
        qid = alignment.get("qid", "")
        link = f'<a href="https://www.wikidata.org/wiki/{esc(qid)}">{esc(qid)}</a>' if qid else "—"
        name_matches = "；".join(f"{match['language']} {match['kind']}: {match['value']}"
                                 for match in alignment.get("local_label_matches", [])) or "无精确名称命中，需核对别名"
        types = []
        for type_id, labels in alignment.get("types", {}).items():
            label = (labels.get("zh") or labels.get("en") or {}).get("value", type_id)
            types.append(f'<a href="https://www.wikidata.org/wiki/{esc(type_id)}">{esc(label)}</a>')
        cards = []
        for asset in assets:
            duplicate = f"重复内容：{esc(asset['duplicate_of'])}" if asset.get("duplicate_of") else ""
            picture = (f'<img src="{esc(asset["local_path"])}" loading="lazy" alt="{esc(asset["requested_title"])}">'
                       if asset["status"] == "downloaded" else '<div class="placeholder">无本地预览</div>')
            metadata = asset.get("metadata", {})
            # extmetadata values can contain HTML. Always render them as text.
            attribution = {key: metadata[key].get("value", "") for key in
                           ("Artist", "Credit", "LicenseShortName", "LicenseUrl", "ImageDescription") if key in metadata}
            source = asset.get("source_url", "")
            source_link = f'<a href="{esc(source)}">Commons 文件页</a>' if source else ""
            kinds = "/".join({"image": "图片", "logo": "标志", "poster": "海报"}[kind] for kind in asset["kinds"])
            review_label, details = review_details(asset)
            cards.append(f'''<figure>{picture}<figcaption><b>{esc(kinds)} · {esc(review_label)}</b>
                <p>{esc(asset['requested_title'])}</p><p>{esc(asset['status'])} {duplicate}</p>
                <p>{source_link}</p><p class="error">{esc(asset.get('error_message', ''))}</p>
                {details}
                <details><summary>作者、许可与文件描述</summary><pre>{esc(json.dumps(attribution, ensure_ascii=False, indent=2))}</pre></details>
                </figcaption></figure>''')
        checkpoint = "entities/" + entity_filename(row["entity_key"])
        warnings = "；".join(row["warnings"])
        review = row.get("reference_review", {})
        semantic = review.get("source", {})
        source_status = semantic.get("status", "待审核")
        review_status = review.get("status", "pending")
        semantic_details = (f'<p>来源语义审核：{esc(source_status)}；类型：{esc(semantic.get("entity_family", "未判断"))}；'
            f'实体范围：{esc(semantic.get("entity_scope", "未判断"))}；{esc(semantic.get("reason", ""))}</p>'
            f'<p class="error">{esc("；".join(semantic.get("program_reasons", [])))} {esc(review.get("error_message", ""))}</p>')
        sections.append(f'''<article data-status="{esc(row['status'])}" data-search="{esc(row['label'] + ' ' + row['entity_key'] + ' ' + qid)}">
            <h2>{esc(row['label'])} <small>{esc(row['entity_key'])}</small></h2>
            <p><b>{esc(STATUS_LABELS.get(row['status'], row['status']))}</b> · Wikidata：{link}
            · 原始 P646：{esc(alignment.get('status'))} · 用时 {row['timings']['total_seconds']:.2f}s</p>
            <p>来源类型：{'、'.join(types) or '待核对'}；模型审核状态：{esc(review_status)}</p>
            {semantic_details}
            <p>名称对应：{esc(name_matches)}</p><p class="error">{esc(warnings)} {esc(row.get('error_message', ''))}</p>
            <details><summary>原始描述</summary><p class="description">{esc(row['description'])}</p></details>
            <p>直接关联文件共 {row.get('direct_file_count', 0)} 个，本轮最多获取 {len(assets)} 个。
            <a href="{esc(checkpoint)}">完整来源链、别名、属性与接口缓存记录</a></p>
            <div class="assets">{''.join(cards)}</div></article>''')
    atomic_text(root / "coverage.csv", "\ufeff" + stream.getvalue())
    options = "".join(f'<option value="{esc(status)}">{esc(STATUS_LABELS.get(status, status))} ({count})</option>'
                      for status, count in sorted(summary["status_counts"].items()))
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>FB15k-237 参考素材审阅</title>
    <style>body{font:16px/1.6 system-ui,sans-serif;margin:24px auto;padding:0 20px;max-width:1400px;color:#203040}
    a{color:#1769aa}small,.muted{color:#607080}article{border-top:1px solid #ccd6df;padding:24px 0}
    .assets{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
    figure{margin:0;border:1px solid #ccd6df;padding:12px;min-width:0}img,.placeholder{width:100%;height:280px;object-fit:contain;background:#f2f5f8}
    .placeholder{display:grid;place-items:center;color:#607080}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
    p{overflow-wrap:anywhere}.description{white-space:pre-wrap}.error{color:#9c4420}input,select{padding:8px;margin:8px 12px 8px 0}
    .permission-table{overflow-x:auto}table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ccd6df;padding:6px;text-align:left;vertical-align:top}
    .notice{padding:14px;background:#eef6fd;border-left:4px solid #1769aa}[hidden]{display:none!important}</style>
    <h1>FB15k-237 参考素材审阅</h1><p class="notice">来源语义、画面观察、生成用途分别审核。
    模型结论仍需人工抽查；外观参考候选也必须在实际生成前核对目标时期与提示词。
    当前没有素材被自动采用，也没有接入生成或写回数据集。</p>'''
    document += (f'<p>已处理 {summary["processed_entities"]}/{summary["target_entities"]} 个实体；'
        f'P646 对齐 {summary["aligned_entities"]} 个；有直接关联图片 {summary["entities_with_direct_images"]} 个；'
        f'有本地图片 {summary["entities_with_downloads"]} 个；内容去重后 {summary["unique_downloaded_images"]} 张。</p>'
        f'<p>模型审核完成 {summary.get("reviewed_entities", 0)} 个实体；'
        f'外观参考候选 {summary.get("appearance_eligible_count", 0)} 份；'
        f'用途统计：{esc(json.dumps(summary.get("review_decision_counts", {}), ensure_ascii=False))}；实际采用 0 张。</p>'
        '<p><a href="summary.json">统计 JSON</a> · <a href="coverage.csv">实体统计 CSV</a> · '
        '<a href="manifest.jsonl">素材清单 JSONL</a></p>'
        f'<input id="search" type="search" placeholder="名称、MID 或 QID" aria-label="搜索实体">'
        f'<select id="status" aria-label="筛选状态"><option value="">全部状态</option>{options}</select>'
        + "".join(sections))
    document += '''<script>
    function filter(){const text=document.querySelector('#search').value.toLowerCase();
    const status=document.querySelector('#status').value;document.querySelectorAll('article').forEach(a=>{
    a.hidden=!(a.dataset.search.toLowerCase().includes(text)&&(!status||a.dataset.status===status));});}
    document.querySelector('#search').addEventListener('input',filter);
    document.querySelector('#status').addEventListener('change',filter);
    </script></html>'''
    atomic_text(root / "review.html", document)
