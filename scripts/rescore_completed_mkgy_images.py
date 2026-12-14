#!/usr/bin/env python3
"""Rejudge selected MKG-Y completion images with E/X/C/U, using saved facts."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import fields, is_dataclass
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

PROJECT = next(p for p in Path(__file__).resolve().parents
               if (p / "mmkgc").is_dir() and (p / "configs").is_dir())
DIMENSIONS = ("entity_semantics", "fact_expression_consistency",
              "visual_semantic_coverage", "visual_usability")
LABELS = ("实体语义 E", "事实表达一致性 X", "视觉语义覆盖 C", "视觉可用性 U")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def plain(value):
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def dimensions(rubrics):
    result = {d: rubrics[d]["score"] for d in DIMENSIONS}
    if any(type(v) is not int or not 0 <= v <= 4 for v in result.values()):
        raise ValueError("A successful readable-image judgment requires four integer scores 0..4")
    return result


def source_directory(row):
    for directory in (Path(row["source_ranking_file"]).parent,
                      Path(row["source_job"]) / "entities" / row["entity_key"]):
        if (directory / "1_knowledge_modeling.json").is_file():
            return directory
    raise FileNotFoundError("Saved Stage 1/2 context missing: " + row["entity_key"])


def restore_request(dataset, row):
    """Restore owned facts/plans offline; old judgments never enter the request."""
    from mmkgc.data.contracts import EntityRecord
    from mmkgc.io.resume import load_saved_image_run
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.ranking.image_input import ImageInput
    from mmkgc.stages.plan_context import ranking_knowledge

    directory = source_directory(row)
    knowledge = read(directory / "1_knowledge_modeling.json")["data"]
    sources = deepcopy(knowledge.get("source_inputs", knowledge["modality_state"]["existing"]))
    record = EntityRecord(row["entity_id"], row["entity_key"], knowledge["entity"]["label"],
                          sources.get("text") or "", [], sources, {})
    budget = read(directory / "3_relation_alternation_generation.json")["data"]["candidate_budget"]
    prepared, _ = load_saved_image_run(directory, record, budget)
    evidence_path = dataset / row["evidence_file"]
    evidence = read(evidence_path)
    old = evidence["selected_judgment"]
    if old["candidate_id"] != row["candidate_id"]:
        raise ValueError("Selected judgment candidate mismatch")
    metadata = evidence["image_metadata"]
    # Explicit allowlist prevents old scores, observations or review outcomes
    # from priming the new judgment, including for annotated Reflection images.
    allowed = ("candidate_id", "source_candidate_id", "verification_targets",
               "generated_content", "source_fact_refs", "source_plan_id",
               "target_modality", "primary_relation", "generation_angle")
    candidate = {k: deepcopy(old[k]) for k in allowed if k in old}
    candidate.update(positive_prompt=metadata.get("positive_prompt", ""),
                     negative_prompt=metadata.get("negative_prompt", ""))
    image_path = (dataset / row["exported_image"]).resolve(strict=True)
    if sha(image_path) != row["image_sha256"]:
        raise ValueError("Exported image fingerprint mismatch")
    image = ImageInput.from_bytes(entity_key=row["entity_key"], candidate_id=row["candidate_id"],
                                  image_bytes=image_path.read_bytes())
    context = build_ranking_context(record.entity_key, record.label, "image", record.existing_modalities,
        ranking_knowledge(prepared.knowledge, prepared.reasoning), prepared.reasoning,
        {"relation_alternation_generation": {"image_candidates": [candidate]}}, {candidate["candidate_id"]: image})
    candidate = plain(context.image_candidates[0])
    request = {"entity_id": row["entity_id"], "entity_key": row["entity_key"],
        "image_path": str(image_path), "image_sha256": row["image_sha256"],
        "context": context.to_prompt_payload(), "candidate": candidate}
    baseline = {**row, "old_scores": dimensions(old["judge_rubrics"]["rubric_scores"]),
        "old_judge_normalized_score": old["judge_rubrics"]["rubric_aggregation"]["normalized_score"]}
    return request, baseline, directory, evidence_path


def context_from_request(request):
    from mmkgc.ranking.context import RankingContext
    from mmkgc.ranking.image_input import ImageInput
    candidate = request["candidate"]
    if sha(request["image_path"]) != request["image_sha256"]:
        raise ValueError("Image changed after preparation")
    image = ImageInput.from_bytes(entity_key=request["entity_key"], candidate_id=candidate["candidate_id"],
                                  image_bytes=Path(request["image_path"]).read_bytes())
    payload = request["context"]
    context = RankingContext(entity_key=payload["entity_key"], entity_label=payload["entity_label"],
        missing_mode="image", existing_modalities=payload["existing_modalities"],
        entity_profile=payload["entity_profile"], relation_facts=tuple(payload["relation_facts"]),
        supported_facts=tuple(payload["supported_facts"]), safe_inferences=tuple(payload["safe_inferences"]),
        modality_constraints=payload["modality_constraints"], forbidden_content=tuple(payload["forbidden_content"]),
        text_candidates=(), image_candidates=(candidate,), generated_image_inputs={candidate["candidate_id"]: image})
    if context.to_prompt_payload() != payload or plain(context.image_candidates[0]) != candidate:
        raise ValueError("Frozen request did not round-trip exactly")
    return context, candidate, image


def prepare(args):
    from mmkgc.ranking.scorers.gpt4omini_judge import build_image_judge_prompt
    dataset, output = args.dataset.resolve(strict=True), args.output.resolve()
    output.relative_to(PROJECT / "outputs")
    if output.exists():
        raise FileExistsError(output)
    manifest = dataset / "completion_metadata/generated_image_manifest.jsonl"
    rows = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    if len({r["entity_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate entity in selected-image manifest")
    output.mkdir(parents=True)
    shutil.copytree(PROJECT / "mmkgc", output / "code_snapshot/mmkgc",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(__file__, output / "runner.py")
    shutil.copy2(args.model_config, output / "judge.yaml")
    baseline, fingerprints = [], {str(manifest): sha(manifest)}
    for row in rows:
        request, old, directory, evidence = restore_request(dataset, row)
        context, candidate, image = context_from_request(request)
        folder = output / "requests" / str(row["entity_id"])
        save(folder / "request.json", request)
        (folder / "prompt.txt").write_text(build_image_judge_prompt(context, candidate, image_input=image,
            use_rubrics=True, use_image_fact_expression=True), encoding="utf-8")
        baseline.append(old)
        for p in [evidence, *[directory / name for name in ("0_coarse_relation_filtering.json",
                "1_knowledge_modeling.json", "2_fine_grained_relation_selection.json",
                "3_relation_alternation_generation.json", "model_calls.jsonl")]]:
            fingerprints[str(p)] = sha(p)
    save(output / "baseline.json", baseline)
    for p in output.rglob("*"):
        if p.is_file():
            fingerprints[str(p)] = sha(p)
    save(output / "job_config.json", {"dataset": str(dataset), "created_at": now(),
        "entity_count": len(rows), "workers": args.workers, "timeout_seconds": args.timeout,
        "rubric": "image_observation_judge_v5:E/X/C/U", "source_facts": "saved_original_stage1_stage2",
        "old_judgments_sent": False, "generation_enabled": False, "reflection_enabled": False,
        "source_sha256": fingerprints})
    save(output / "summary.json", {"status": "prepared", "total": len(rows), "completed": 0, "failed": 0})
    print(json.dumps({"event": "PREPARED", "entities": len(rows), "output": str(output)}, ensure_ascii=False), flush=True)


class AuditedClient:
    """Persist requests/responses, excluding credentials and image base64."""
    def __init__(self, client, directory):
        self.client, self.directory, self.calls = client, directory, 0

    def complete_multimodal_structured(self, prompt, image_data_url, response_schema):
        self.calls += 1
        path = self.directory / f"call_{self.calls:02d}.json"
        event = {"started_at": now(), "prompt": prompt, "response_schema": response_schema,
                 "pixels_attached": True}
        save(path, event)
        try:
            response = self.client.complete_multimodal_structured(prompt, image_data_url, response_schema)
            event.update(finished_at=now(), response_text=response, status="returned",
                         response_metadata=getattr(self.client, "last_response_metadata", None))
            save(path, event)
            return response
        except Exception as exc:
            event.update(finished_at=now(), status="failed", error_type=type(exc).__name__, error=str(exc))
            save(path, event)
            raise


def run_one(output, config, row):
    from mmkgc.adapters.qwen import load_qwen_config
    from mmkgc.ranking.factory import build_judge_completion_client
    from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
    folder = output / "results" / str(row["entity_id"])
    previous = read(folder / "result.json") if (folder / "result.json").exists() else {}
    attempt = previous.get("attempt", 0) + 1
    calls = folder / f"attempt_{attempt:02d}"
    calls.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {"entity_id": row["entity_id"], "entity_key": row["entity_key"],
              "candidate_id": row["candidate_id"], "image_sha256": row["image_sha256"],
              "started_at": now(), "attempt": attempt}
    try:
        request = read(output / "requests" / str(row["entity_id"]) / "request.json")
        context, candidate, image = context_from_request(request)
        cfg = load_qwen_config(output / "judge.yaml")
        result.update(model_name=cfg.model_name, api_protocol=cfg.api_protocol)
        client = AuditedClient(build_judge_completion_client(cfg,
            timeout_seconds=config["timeout_seconds"]), calls)
        judge = GPT4OMiniRankingJudge(client, model_name=cfg.model_name, max_retries=1,
            retry_backoff_seconds=1, use_rubrics=True, use_image_fact_expression=True)
        judgment = judge.judge_image(context, candidate, image_input=image)
        scores = dimensions(judgment.score.details["rubric_scores"])
        result.update(status="completed", scores=scores, judge_result=plain(judgment), model_name=cfg.model_name,
                      score_delta={d: scores[d] - row["old_scores"][d] for d in DIMENSIONS})
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      details=plain(getattr(exc, "details", {})))
    result.update(finished_at=now(), elapsed_seconds=round(time.monotonic() - started, 3))
    save(folder / "result.json", result)
    return result


def summarize(output, baseline, results, status, started_at):
    done = [r for r in results.values() if r["status"] == "completed"]
    failed = [r for r in results.values() if r["status"] == "failed"]
    old = {r["entity_id"]: r for r in baseline}
    stats = {}
    for d in DIMENSIONS:
        before = [old[r["entity_id"]]["old_scores"][d] for r in done]
        after = [r["scores"][d] for r in done]
        stats[d] = {"old_distribution_paired": dict(Counter(before)), "new_distribution": dict(Counter(after)),
            "old_mean_paired": sum(before)/len(before) if before else None,
            "new_mean": sum(after)/len(after) if after else None,
            "increased": sum(a>b for b,a in zip(before,after)),
            "decreased": sum(a<b for b,a in zip(before,after)),
            "unchanged": sum(a==b for b,a in zip(before,after))}
    summary = {"status": status, "started_at": started_at, "updated_at": now(), "total": len(baseline),
        "completed": len(done), "failed": len(failed), "pending": len(baseline)-len(results),
        "statistics_denominator": len(done), "dimensions": stats,
        "failures": [{k: r.get(k) for k in ("entity_id", "entity_key", "error_type", "error")} for r in failed]}
    save(output / "summary.json", summary)
    import csv
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        names = ["entity_id", "entity_key", "candidate_id", "status"]
        names += [f"{prefix}_{d}" for d in DIMENSIONS for prefix in ("old", "new", "delta")]
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for row in baseline:
            r = results.get(row["entity_id"], {})
            item = {k: row[k] for k in names[:3]}
            item["status"] = r.get("status", "pending")
            for d in DIMENSIONS:
                item[f"old_{d}"] = row["old_scores"][d]
                item[f"new_{d}"] = r.get("scores", {}).get(d)
                item[f"delta_{d}"] = r.get("score_delta", {}).get(d)
            writer.writerow(item)
    lines = [f"MKG-Y 最终补全图片四维 Judge 重评：{status}", "",
        f"总计 {len(baseline)} 张；成功 {len(done)} 张；失败 {len(failed)} 张。", "",
        "使用实际图片和原先保存的事实依据，旧分数不进入请求。仅重评 Judge，未重算 CLIP/BLIP 融合分。",
        "分布与新旧对照仅纳入成功重评的相同图片，失败不当作 0 分。", "",
        "|维度|0分|1分|2分|3分|4分|旧均分（配对）|新均分|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d, label in zip(DIMENSIONS, LABELS):
        s = stats[d]
        counts = [s["new_distribution"].get(i, 0) for i in range(5)]
        means = ["—" if s[k] is None else f"{s[k]:.3f}" for k in ("old_mean_paired", "new_mean")]
        lines.append("|" + "|".join([label, *map(str,counts), *means]) + "|")
    (output / "report.zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def run(args):
    from mmkgc.defaults import load_runtime_environment
    output = args.output.resolve(strict=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(output / "job_config.json")
    for path, digest in config["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError("Frozen input changed: " + path)
    load_runtime_environment(PROJECT)
    baseline = read(output / "baseline.json")
    results = {}
    for row in baseline:
        p = output / "results" / str(row["entity_id"]) / "result.json"
        if p.exists():
            results[row["entity_id"]] = read(p)
    pending = [r for r in baseline if r["entity_id"] not in results or
               (args.retry_failed and results[r["entity_id"]]["status"] == "failed")]
    if args.limit:
        pending = pending[:args.limit]
    started_at = read(output / "summary.json").get("started_at", now())
    summarize(output, baseline, results, "running", started_at)
    print(json.dumps({"event": "RUN_START", "pending_this_run": len(pending), "workers": config["workers"]}), flush=True)
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        futures = {pool.submit(run_one, output, config, row): row for row in pending}
        for future in as_completed(futures):
            result = future.result()
            results[result["entity_id"]] = result
            summary = summarize(output, baseline, results, "running", started_at)
            print(json.dumps({"event": "ENTITY_DONE", "entity": result["entity_key"], "status": result["status"],
                "completed": summary["completed"], "failed": summary["failed"],
                "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    status = ("completed" if len(results) == len(baseline) and not any(r["status"] == "failed" for r in results.values())
              else "completed_with_failures" if len(results) == len(baseline) else "partial")
    summary = summarize(output, baseline, results, status, started_at)
    print(json.dumps({k: summary[k] for k in ("status", "completed", "failed", "pending")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--dataset", type=Path, default=PROJECT / "datasets/MKG-Y-completed-20261123")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=PROJECT / "configs/openai-gpt4o-mini-judge.yaml")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.timeout <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("workers, timeout and limit must be positive")
    sys.path.insert(0, str(args.output.resolve() / "code_snapshot") if args.mode == "run" else str(PROJECT))
    if args.mode == "run":
        run(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
