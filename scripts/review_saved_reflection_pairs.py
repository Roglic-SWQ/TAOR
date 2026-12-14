#!/usr/bin/env python3
"""Recheck saved Reflection pairs with current code, without generating or rescoring images."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rehydrate(row):
    result = deepcopy(row)
    gate = result["gate"]
    result["hard_gate"] = {"decision": gate["decision"], "hard_violations": gate.get("hard_violation_codes", []),
                           "soft_violations": gate.get("soft_violation_codes", [])}
    result["model_scores"] = {**result["scores"]["components"], "candidate_score": result["final_score"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, help="Optional frozen mmkgc package root")
    args = parser.parse_args()
    job, output = args.job_dir.resolve(), args.output_dir.resolve()
    output.relative_to(job)
    output.mkdir(parents=True, exist_ok=True)
    if args.code_root:
        sys.path.insert(0, str(args.code_root.resolve()))
    from mmkgc.defaults import load_runtime_environment
    from mmkgc.ranking.factory import build_model_fusion_engine
    from mmkgc.data import MKGWDataStore
    from mmkgc.io.resume import load_saved_image_run
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.stages.plan_context import ranking_knowledge
    from mmkgc.ranking.reflection_replay import restore_initial_ranking
    from mmkgc.ranking.image_input import ImageInput
    from mmkgc.pipeline import _generated_image_inputs, _merge_reflection_ranking
    from mmkgc.stages.image_expression import review_image_reflection_candidates
    from mmkgc.io.writer import _safe_output, _stage_artifact
    from dataclasses import replace
    config = json.loads((job / "job_config.json").read_text())
    saved = json.loads((job / "saved_initial_reflections.json").read_text())
    manifest = json.loads((job / "entity_manifest.json").read_text())
    load_runtime_environment(PROJECT)
    engine = build_model_fusion_engine(PROJECT, config["runtime_kwargs"]["stage4_config"])
    store = MKGWDataStore(config["dataset_dir"], graph_split="train")
    summary = {"source_job": str(job), "image_generation_repeated": False, "scoring_repeated": False,
               "started_at": datetime.now(timezone.utc).isoformat(), "status": "running", "entities": []}
    for item in manifest:
        key = item["entity_key"]
        summary["current_entity"] = key
        save(output / "summary.json", summary)
        print(json.dumps({"event": "PAIR_REVIEW_START", "entity": key}), flush=True)
        try:
            directory = job / "entities" / key
            record = store.build_record(item["entity_id"], "image")
            record = replace(record, ground_truth_modalities={}, existing_modalities={**record.existing_modalities, "image": None})
            prepared, generation = load_saved_image_run(item["source_entity_dir"], record, 3)
            context = build_ranking_context(key, record.label, "image", record.existing_modalities,
                ranking_knowledge(prepared.knowledge, prepared.reasoning), prepared.reasoning, generation,
                _generated_image_inputs(generation["generated_image_artifacts"]))
            initial = restore_initial_ranking(saved[key]["initial_ranking"], context)
            scored = json.loads((directory / "4_kg_aware_candidate_consistency_ranking.json").read_text())["data"]
            revised = [rehydrate(row) for row in scored["image_ranking"]["ranked_candidates"] if row.get("source_candidate_id")]
            if len(revised) != 1:
                raise ValueError("Expected exactly one saved Reflection image")
            candidate = revised[0]
            images = dict(context.generated_image_inputs)
            images[candidate["candidate_id"]] = ImageInput.from_bytes(entity_key=key, candidate_id=candidate["candidate_id"],
                image_bytes=(directory / "generated_images" / (candidate["candidate_id"] + ".png")).read_bytes())
            context = replace(context, generated_image_inputs=images)
            retry = {"image_ranking": {"ranked_candidates": revised, "rejected_candidates": [],
                                       "best_candidate_id": candidate["candidate_id"]}}
            calls = review_image_reflection_candidates(initial, retry,
                lambda original, current: engine.review_image_reflection(context, original, current))
            merged = _merge_reflection_ranking(initial, retry)
            row = next(c for c in merged["image_ranking"]["ranked_candidates"] if c["candidate_id"] == candidate["candidate_id"])
            save(output / key / "ranking.json", _safe_output(_stage_artifact("kg_aware_candidate_consistency_ranking", merged)))
            save(output / key / "model_calls.json", _safe_output(calls))
            entry = {"entity_key": key, "candidate_id": row["candidate_id"], "source_candidate_id": row["source_candidate_id"],
                "accepted": bool(row.get("expression_eligible") or row.get("repair_eligible")),
                "best_candidate_id": merged["image_ranking"]["best_candidate_id"],
                "final_score": row["final_score"], "expression_outcomes": row.get("expression_outcomes"),
                "visual_repair_outcomes": row.get("visual_repair_outcomes"),
                "pair_review_status": calls[0]["status"] if calls else "unavailable",
                "reason": row.get("expression_skip_reason") or (row.get("image_reflection_review") or {}).get("error", ""),
                "goals": (row.get("image_reflection_review") or {}).get("comparison", {}).get("goals", [])}
            summary["entities"].append(entry)
            print(json.dumps({"event": "PAIR_REVIEW_DONE", **entry}, ensure_ascii=False), flush=True)
        except Exception as exc:
            summary["entities"].append({"entity_key": key, "pair_review_status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
            print(json.dumps({"event": "PAIR_REVIEW_FAILED", "entity": key, "error": str(exc)}), flush=True)
        save(output / "summary.json", summary)
    summary.update(status="completed", current_entity=None, finished_at=datetime.now(timezone.utc).isoformat(),
        accepted_count=sum(row.get("accepted", False) for row in summary["entities"]),
        review_failure_count=sum(row.get("pair_review_status") != "observed" for row in summary["entities"]))
    save(output / "summary.json", summary)
    esc = lambda value: html.escape(str(value or ""), quote=True)
    cards = []
    for entry in summary["entities"]:
        key = entry["entity_key"]
        if "candidate_id" not in entry:
            cards.append(f'<article><h2>{esc(key)}</h2><p>{esc(entry.get("error"))}</p></article>')
            continue
        folder = job / "entities" / key
        olddir = Path(saved[key]["prior_entity_dir"])
        ids = [entry["source_candidate_id"], saved[key]["prior_reflection"]["candidate_id"], entry["candidate_id"]]
        panes = []
        for label, directory, cid in zip(("原候选图", "上次 Reflection", "本次 Reflection"), (folder, olddir, folder), ids):
            path = directory / "generated_images" / (cid + ".png")
            import os
            relative = os.path.relpath(path.resolve(), output)
            prompt = json.loads(path.with_suffix(".json").read_text())["positive_prompt"]
            panes.append(f'<section><h3>{label}</h3><a href="{esc(relative)}"><img src="{esc(relative)}"></a><pre>{esc(prompt)}</pre></section>')
        result = "通过验收" if entry["accepted"] else "保留原图"
        goals = " ".join(f'{g["before_status"]} → {g["after_status"]}: {g["reason"]}' for g in entry["goals"])
        cards.append(f'<article><h2>{esc(key)} · {result}</h2><p>本次新图综合分 {entry["final_score"]:.4f}；最终候选 {esc(entry["best_candidate_id"])}</p><p>{esc(goals or entry["reason"])}</p><div class="images">{"".join(panes)}</div></article>')
    page = '<!doctype html><meta charset="utf-8"><title>5 个 Reflection 实体重测</title><style>body{font:16px sans-serif;background:#f3f4f6;margin:24px}article{background:white;padding:20px;margin:20px 0;border-radius:10px}.images{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}img{width:100%;height:auto}pre{white-space:pre-wrap;font-size:13px}p{line-height:1.6}</style><h1>5 个 Reflection 实体重测</h1><p>原图、上次 Reflection、本次 Reflection；复用原始评分和改进目标，仅生成一次新候选。此报告为格式问题修复后的成对复核，未再次生成图片或重算分数。</p>' + ''.join(cards)
    (output / "reflection_comparison.html").write_text(page, encoding="utf-8")
    print(json.dumps({"status": "completed", "accepted": summary["accepted_count"], "failures": summary["review_failure_count"], "output": str(output)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
