"""Complete missing MKG-Y descriptions with resumable, separately saved candidates."""
from __future__ import annotations

import argparse
from copy import copy, deepcopy
import csv
from dataclasses import asdict, replace
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def missing_text_manifest(dataset, *, scope="all", text_policy="usable_description"):
    if scope not in {"all", "test"} or text_policy not in {"usable_description", "empty_description", "abstract"}:
        raise ValueError("invalid missing-text scope or policy")
    entities = {key: int(entity_id) for line in (dataset / "entity2id.txt").read_text(encoding="utf-8").splitlines()
                if line.strip() for key, entity_id in [line.split()]}
    if scope == "test":
        test = {token for line in (dataset / "test.txt").read_text(encoding="utf-8").splitlines()
                for token in line.split()[:3:2]}
        entities = {key: value for key, value in entities.items() if key in test}
    texts = {}
    if (dataset / "entity_texts.tsv").is_file():
        with (dataset / "entity_texts.tsv").open(encoding="utf-8", newline="") as stream:
            texts = {row["entity_key"]: row for row in csv.DictReader(stream, delimiter="\t")}
    info = json.loads((dataset / "entity_info.json").read_text(encoding="utf-8"))
    manifest = []
    for key, entity_id in entities.items():
        row = texts.get(key, {})
        abstract = (row.get("abstract") or "").strip() if row.get("abstract_status") == "found" else ""
        short = (info.get(key, {}).get("description") or "").strip()
        disambiguation = "disambiguation" in short.casefold()
        if abstract or (text_policy != "abstract" and short and
                        (text_policy == "empty_description" or not disambiguation)):
            continue
        manifest.append({"entity_key": key, "entity_id": entity_id,
                         "short_description": short if not disambiguation else "",
                         "original_short_description": short,
                         "reason": "missing_encyclopedia_abstract" if text_policy == "abstract" else
                                   "disambiguation_placeholder" if disambiguation else "empty_description"})
    manifest.sort(key=lambda row: row["entity_id"])
    return manifest


def exclude_completed(manifest, source, dataset, budget):
    """Snapshot valid selected successes; partial scores with a valid winner count."""
    source = Path(source).resolve()
    current, seen, sources, successes = source, set(), [], {}
    while current is not None:
        current = Path(current).resolve()
        if current in seen:
            raise ValueError('cycle in completed-job ancestry')
        seen.add(current)
        config, previous_manifest = check_job(current)
        if Path(config['dataset_dir']).resolve() != dataset.resolve():
            raise ValueError('skip source must use the same dataset')
        if config['candidate_budget'] != budget:
            raise ValueError('skip source must use the same candidate budget')
        states_path = current / 'entity_status.json'
        states = json.loads(states_path.read_text())
        sources.append({'source_job': str(current), 'source_status_sha256': digest(states_path)})
        for previous in previous_manifest:
            state = states.get(previous['entity_key'], {})
            if (state.get('status') == 'completed' and state.get('best_text_candidate_id')
                    and state.get('scoring_status') in {'completed', 'partial'}
                    and state.get('ranking_status') in {'completed', 'degraded'}):
                successes.setdefault((previous['entity_key'], previous['entity_id']), {
                    'source_job': str(current), 'source_entity_dir': state.get('entity_dir'),
                    'best_text_candidate_id': state['best_text_candidate_id'],
                    'scoring_status': state['scoring_status']})
        current = config.get('skip_completed_from')
    remaining, skipped = [], []
    for row in manifest:
        success = successes.get((row['entity_key'], row['entity_id']))
        if success:
            skipped.append({**row, **success})
        else:
            remaining.append(row)
    return remaining, {'source_job': str(source), 'source_status_sha256': sources[0]['source_status_sha256'],
                       'source_jobs': sources,
                       'policy': 'completed_with_valid_selected_text_including_partial_scoring',
                       'skipped_count': len(skipped), 'entities': skipped}


def prepare(project, root, budget, *, scope="all", text_policy="usable_description", skip_completed_from=None):
    import yaml
    dataset = project / "datasets/MKG-Y"
    root.resolve().relative_to((project / "outputs").resolve())
    manifest = missing_text_manifest(dataset, scope=scope, text_policy=text_policy)
    original_count = len(manifest)
    skip_report = None
    if skip_completed_from is not None:
        manifest, skip_report = exclude_completed(manifest, skip_completed_from, dataset, budget)
    if not manifest or type(budget) is not int or budget < 1:
        raise ValueError("nonempty missing-text scope and positive candidate budget required")
    root.mkdir(parents=True, exist_ok=False)
    snapshots = root / "config_snapshots"
    snapshots.mkdir()
    shutil.copytree(project / "mmkgc", root / "code_snapshot/mmkgc",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(__file__, snapshots / "completion_runner.py")
    for name in ("qwen7b-mainline.yaml", "qwen7b-stage1.yaml", "qwen7b-stage2.yaml"):
        config = yaml.safe_load((project / "configs" / name).read_text())
        key = config.get("lmm", {}).get("api_key")
        if key and key != "EMPTY":
            raise ValueError("local model config unexpectedly contains a credential")
        (snapshots / name).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    judge_config = yaml.safe_load((project / "configs/openai-gpt4o-mini-judge.yaml").read_text())
    if judge_config.get("lmm", {}).get("api_key"):
        raise ValueError("Judge config must reference credentials through environment variables")
    (snapshots / "openai-gpt4o-mini-judge.yaml").write_text(yaml.safe_dump(judge_config, sort_keys=False), encoding="utf-8")
    profile = yaml.safe_load((project / "configs/stage4-model-fusion-gpu1-visible.yaml").read_text())
    profile["gpt4omini_judge"]["model_config"] = str(snapshots / "openai-gpt4o-mini-judge.yaml")
    profile["gpt4omini_judge"]["max_concurrency"] = 3
    for name in ("bertscore", "clip", "blip_itm"):
        profile[name].update(enabled=False, required=False)
    (snapshots / "stage4.yaml").write_text(yaml.safe_dump(profile, sort_keys=False), encoding="utf-8")
    input_names = ["entity2id.txt", "relation2id.txt", "train.txt", "test.txt", "entity_info.json"]
    input_names += [name for name in ("entity_texts.tsv", "image_alignment/entity2images.json",
                                     "image_alignment/entity_id2images.json") if (dataset / name).is_file()]
    inputs = {name: digest(dataset / name) for name in input_names}
    save(root / "entity_manifest.json", manifest)
    config = {"created_at": now(), "project_root": str(project), "dataset_dir": str(dataset),
              "scope": scope, "text_policy": text_policy, "expected_entities": len(manifest),
              "missing_reason_counts": {reason: sum(row["reason"] == reason for row in manifest)
                                        for reason in sorted({row["reason"] for row in manifest})},
              "candidate_budget": budget, "expected_initial_texts": budget * len(manifest),
              "graph_split": "train", "missing_mode": "text", "skip_stage4": False,
              "short_description_policy": "available_short_description_is_partial_text_evidence",
              "image_policy": "only_existing_decodable_png_jpeg; record_invalid_inputs",
              "generated_text_policy": "separate_candidates_and_selected_exports; retain_source_abstracts",
              "text_candidate_policy": "shared_facts; planned_presentations; bounded_duplicate_rewrites; explicit_shortfall",
              "text_reference_policy": "text_reference_bindings_v1",
              "text_execution_policy": "single_writer; max_2_inflight_entities; max_3_judge_requests; durable_generation_before_scoring",
              "max_inflight_entities": 2, "max_judge_requests": 3,
              "cache_policy": "validated_image_descriptions_and_facts; content_bound_generation_and_judgments",
              "input_sha256": inputs, "max_passes": 2,
              "absent_inputs": ["entity_texts.tsv"] if not (dataset / "entity_texts.tsv").exists() else [],
              "runtime_kwargs": {"missing_mode": "text", "candidate_budget": budget,
                  "dataset_root": str(dataset), "model_config": str(snapshots / "qwen7b-mainline.yaml"),
                  "stage1_model_config": str(snapshots / "qwen7b-stage1.yaml"),
                  "stage2_model_config": str(snapshots / "qwen7b-stage2.yaml"),
                  "stage1_reranker_model_dir": str(project / "Qwen3-Reranker-4B"),
                  "stage1_reranker_device": "cuda:0", "model_call_timeout_seconds": 120,
                  "knowledge_stage_timeout_seconds": 300, "max_selected_facts": 64,
                  "relevance_fact_budget": 64}}
    if skip_report is not None:
        save(root / 'skipped_completed_entities.json', skip_report)
        config.update(original_expected_entities=original_count,
            skip_completed_from=skip_report['source_job'], skipped_completed_entities=skip_report['skipped_count'])
    save(root / "job_config.json", config)
    save(root / "progress.json", {"status": "prepared", "updated_at": now(),
         "expected_entities": len(manifest), "completed_entities": 0,
         "candidate_budget": budget, "initial_text_count": 0})
    (root / "README.md").write_text(
        f"MKG-Y {'全数据集' if scope == 'all' else '测试集'}缺少文本的 {len(manifest)} 个实体，每实体目标 {budget} 条初始文本候选。\n\n"
        "使用训练集图谱、已有短描述和可解码原图；运行 Stage 0–4 及有界 Reflect。\n"
        "消歧义占位描述不作为证据。Stage 4 采用 Sentence-BERT 30% + Judge 70%，不计算独立 KG 对齐分。\n"
        "生成内容保存在 candidates.tsv、selected_texts.tsv 和逐实体阶段文件中；不冒充百科摘要。\n"
        "progress.json 保存实时进度，worker.log 保存日志，attempts/ 保留每次尝试。\n",
        encoding="utf-8")
    print(json.dumps({"job_dir": str(root), "entities": len(manifest), "candidate_budget": budget,
                      "expected_initial_texts": budget * len(manifest)}, ensure_ascii=False), flush=True)


def source_record(store, row):
    from mmkgc.data.contracts import build_modality_completion_policy, existing_image_paths
    from mmkgc.ranking.image_input import ImageInput
    record = store.build_record(row["entity_id"], "text")
    if record.entity_key != row["entity_key"]:
        raise ValueError("entity key mismatch")
    good, bad = [], []
    for value in existing_image_paths(record):
        try:
            checked = ImageInput.from_bytes(entity_key=record.entity_key, candidate_id="source_image",
                                            image_bytes=Path(value).read_bytes())
            checked.open_pil().load()
            good.append(value)
        except Exception as exc:
            bad.append({"path": value, "error_type": type(exc).__name__, "reason": str(exc)})
    short = row["short_description"]
    existing = {**record.existing_modalities, "text": short or None,
                "image": good[0] if good else None,
                "image_summary": record.existing_modalities.get("image_summary") if good else None}
    truth = {"text": None, "image": good[0] if good else None}
    requested = {"text": {"status": "partial_missing", "reason": "Missing abstract; short description retained as evidence"}} if short else {}
    policy = build_modality_completion_policy("text", existing, truth, requested_statuses=requested)
    return replace(record, description=short, existing_modalities=existing, ground_truth_modalities=truth,
                   modality_completion_policy=policy, image_paths=good), bad


def export(root, manifest, states, status, current=None):
    job_config = json.loads((root / 'job_config.json').read_text())
    candidate_rows, selected_rows = [], []
    for row in manifest:
        state = states.get(row["entity_key"], {})
        if not state.get("entity_dir"):
            continue
        directory = Path(state["entity_dir"])
        if not (directory / "text_candidates.json").is_file():
            continue
        candidates = json.loads((directory / "text_candidates.json").read_text())
        best = (state.get("best_text_candidate_id") if state.get("status") == "completed"
                and state.get("scoring_status") in {None, "completed", "partial"} else None)
        for candidate in candidates:
            content = candidate.get("generated_content", {}).get("value", "").strip()
            if not content:
                continue
            item = {"entity_id": row["entity_id"], "entity_key": row["entity_key"],
                    "candidate_id": candidate["candidate_id"], "text": content,
                    "is_repair": bool(candidate.get("source_candidate_id")),
                    "is_selected": candidate["candidate_id"] == best,
                    "entity_status": state.get("status"), "scoring_status": state.get("scoring_status", "unknown"),
                    "source": "mmkgc_generated", "artifact_dir": str(directory)}
            candidate_rows.append(item)
            if item["is_selected"]:
                selected_rows.append(item)
    fields = ["entity_id", "entity_key", "candidate_id", "text", "is_repair", "is_selected",
              "entity_status", "scoring_status", "source", "artifact_dir"]
    for name, rows in (("candidates.tsv", candidate_rows), ("selected_texts.tsv", selected_rows)):
        temporary = root / (name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(root / name)
    save(root / "entity_status.json", states)
    completed = sum(state.get("status") == "completed" for state in states.values())
    failed = sum(state.get("status") == "failed" for state in states.values())
    insufficient = sum(state.get("status") == "insufficient_evidence" for state in states.values())
    shortfall = sum(state.get("status") == "diversity_shortfall" for state in states.values())
    inflight = {key: state.get("phase", state.get("status")) for key, state in states.items()
                if state.get("status") in {"generating", "generated", "scoring"}}
    save(root / "progress.json", {"status": status, "updated_at": now(), "current_entity": current,
         "expected_entities": len(manifest), "completed_entities": completed, "failed_entities": failed,
         "insufficient_evidence_entities": insufficient, "diversity_shortfall_entities": shortfall,
         "pending_entities": len(manifest) - completed - failed - insufficient - shortfall,
         "active_entities": inflight, "max_inflight_entities": 2, "max_judge_requests": 3,
         "generated_waiting_for_scoring": sum(state.get("status") == "generated" for state in states.values()),
         "initial_text_count": sum(not row["is_repair"] for row in candidate_rows),
         "repair_text_count": sum(row["is_repair"] for row in candidate_rows),
         "partial_scoring_entities": sum(state.get("status") == "completed" and state.get("scoring_status") == "partial"
                                         for state in states.values()),
         "scored_text_count": sum(state.get("scored_texts", 0) for state in states.values()),
         "valid_scored_text_count": sum(state.get("valid_scored_texts", 0) for state in states.values()),
         "failed_scoring_text_count": sum(state.get("failed_scoring_texts", 0) for state in states.values()),
         "selected_entities": len(selected_rows), "candidate_budget": job_config["candidate_budget"],
         "skipped_completed_entities": job_config.get('skipped_completed_entities', 0),
         "original_expected_entities": job_config.get('original_expected_entities', len(manifest))})


def text_scoring_summary(result, candidates):
    """Judge failures belong to individual candidates; only a judged survivor can win."""
    ranking = result.get("kg_aware_candidate_consistency_ranking", {})
    candidate_ids = {candidate["candidate_id"] for candidate in candidates}
    scored, eligible, failed = set(), set(), set()
    for item in ranking.get("text_ranking", {}).get("ranked_candidates", []):
        candidate_id = item.get("candidate_id")
        score = item.get("model_scores", {}).get("gpt4omini_judge")
        if candidate_id in candidate_ids and type(score) in {int, float} and math.isfinite(score):
            scored.add(candidate_id)
            if item.get("hard_gate", {}).get("decision") == "pass" and item.get("repair_eligible") is not False:
                eligible.add(candidate_id)
    calls = list(result.get("ranking_model_calls", [])) + list(ranking.get("evaluation_failures", []))
    for call in calls:
        if call.get("scorer") != "gpt4omini_judge" or call.get("kind") != "text":
            continue
        candidate_id = call.get("candidate_id")
        if candidate_id in candidate_ids and call.get("status") == "failed":
            failed.add(candidate_id)
    failed -= scored
    best = result.get("final", {}).get("best_text_candidate_id")
    valid_best = best in eligible and ranking.get("ranking_status") in {"completed", "degraded"}
    return {"scoring_status": "partial" if valid_best and failed else "completed" if valid_best else "failed",
            "scored_texts": len(scored), "valid_scored_texts": len(eligible),
            "failed_scoring_texts": len(failed), "failed_scoring_candidate_ids": sorted(failed)}


def check_job(root):
    config = json.loads((root / "job_config.json").read_text())
    dataset = Path(config["dataset_dir"])
    for name, expected in config["input_sha256"].items():
        if digest(dataset / name) != expected:
            raise ValueError("dataset input changed: " + name)
    for name in config.get("absent_inputs", []):
        if (dataset / name).exists():
            raise ValueError("dataset input was added after preparation: " + name)
    manifest = json.loads((root / "entity_manifest.json").read_text())
    if len(manifest) != config["expected_entities"] or len({row["entity_key"] for row in manifest}) != len(manifest):
        raise ValueError("entity manifest is incomplete or duplicated")
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("任务已在运行，请查看 progress.json 和 worker.log") from exc
    return config, manifest


def check_services(root):
    from urllib import request
    config, _ = check_job(root)
    project = Path(config["project_root"])
    sys.path.insert(0, str(root / "code_snapshot"))
    from mmkgc.defaults import load_runtime_environment
    from mmkgc.adapters.qwen import load_qwen_config
    load_runtime_environment(project)
    for name, path in (("千问", config["runtime_kwargs"]["model_config"]),
                       ("Judge", root / "config_snapshots/openai-gpt4o-mini-judge.yaml")):
        model = load_qwen_config(path)
        headers = {"Content-Type": "application/json"}
        if model.api_key:
            headers["Authorization"] = "Bearer " + model.api_key
        body = json.dumps({"model": model.model_name,
                           "messages": [{"role": "user", "content": "Reply OK."}],
                           "max_tokens": 8, "temperature": 0}).encode()
        req = request.Request(model.base_url.rstrip('/') + '/chat/completions', data=body, headers=headers)
        try:
            with request.urlopen(req, timeout=45) as response:
                payload = json.load(response)
            if not payload.get("choices", [{}])[0].get("message", {}).get("content"):
                raise ValueError("empty model response")
        except Exception as exc:
            code = getattr(exc, "code", None)
            raise RuntimeError(f"{name}接口未就绪：{type(exc).__name__}" +
                               (f" HTTP {code}" if code else "") +
                               "。千问请先启动 run_qwen7b.sh；Judge 请检查 .env。任务已保留，可用 --resume 恢复。") from None
        print(f"{name}接口检查通过：{model.model_name}", flush=True)


def launch(root):
    check_job(root)
    runner = root / "config_snapshots/completion_runner.py"
    with (root / "worker.log").open("a") as stream:
        process = subprocess.Popen([sys.executable, "-u", str(runner), "--job-dir", str(root), "--worker"],
                                   cwd=Path(json.loads((root / "job_config.json").read_text())["project_root"]),
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1",
                                                                "PYTHONDONTWRITEBYTECODE": "1"})
    receipt = {"pid": process.pid, "started_at": now(), "job_dir": str(root),
               "log": str(root / "worker.log"), "pipeline_gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    save(root / "launch.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def run_text_pass(root, config, rows, manifest, states, pipeline, store, writer, cache):
    """Persist generation immediately, overlap only remote scoring, retain retry checkpoints."""
    from mmkgc.data import EntityRecord
    from mmkgc.io.writer import _safe_output, _entity_dir_name
    from mmkgc.pipeline import PreparedEntity
    from mmkgc.io import RunWriter
    from mmkgc.text_completion.cache import content_key
    from mmkgc.text_completion.runtime import (
        run_text_queue, generate_text_candidates, clear_text_call_history,
    )
    checkpoint_dir = root / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    generation_writer = RunWriter(writer.run_dir, "generation_preview", config)

    def generation_candidates(result):
        payload = result["relation_alternation_generation"]["relation_alternation_generation"]
        candidates = payload["text_candidates"]
        initial = [candidate for candidate in candidates if not candidate.get("source_candidate_id")]
        search = payload.get("text_presentation_search", {})
        outcome = search.get("status", "completed")
        if ((len(initial) != config["candidate_budget"] and outcome not in
                {"insufficient_evidence", "diversity_shortfall"}) or any(
                not c.get("generated_content", {}).get("value", "").strip() for c in initial)):
            raise ValueError("expected exactly the configured number of nonempty initial text candidates")
        return candidates, initial, search, outcome

    def write_result(row, result, output_writer=None):
        output_writer = output_writer or writer
        candidates, initial, search, outcome = generation_candidates(result)
        output_writer.write_entity(result)
        directory = output_writer.entities_dir / _entity_dir_name(row["entity_key"])
        if not (directory / "final.json").is_file():
            raise ValueError("unexpected entity output directory")
        save(directory / "text_candidates.json", _safe_output(candidates))
        link = root / "entities" / _entity_dir_name(row["entity_key"])
        link.parent.mkdir(exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(os.path.relpath(directory, root / "entities"), target_is_directory=True)
        return directory, candidates, initial, search, outcome

    def generate(row):
        key = row["entity_key"]
        started = time.perf_counter()
        states[key] = {**states.get(key, {}), "status": "generating", "phase": "stage0_to_3", "updated_at": now(),
                       "generation_checkpoint_reused": False, "scoring_status": "not_evaluated",
                       "scored_texts": 0, "valid_scored_texts": 0, "failed_scoring_texts": 0,
                       "failed_scoring_candidate_ids": []}
        export(root, manifest, states, "running", key)
        print(f"[{now()}] generation entity={key}", flush=True)
        checkpoint = checkpoint_dir / f"{row['entity_id']}.json"
        source_checkpoint = checkpoint_dir / f"{row['entity_id']}_source.json"
        generated_checkpoint = checkpoint_dir / f"{row['entity_id']}_generation.json"
        try:
            record, invalid = source_record(store, row)
            if invalid:
                save(checkpoint.with_name(f"{row['entity_id']}_excluded_images.json"), invalid)
            source = {"record": _safe_output(asdict(record)),
                      "images": {path: digest(path) for path in record.image_paths}}
            source_signature = content_key(source)
            trusted = (source_checkpoint.is_file() and
                       json.loads(source_checkpoint.read_text()).get("signature") == source_signature)
            if checkpoint.is_file() and trusted:
                raw = json.loads(checkpoint.read_text())
                raw["record"] = EntityRecord(**raw["record"])
                raw.pop("image_retrieval", None)  # Ignore the retired field in historical checkpoints.
                prepared = PreparedEntity(**raw)
            else:
                prepared = pipeline.prepare(record, "text")
                save(checkpoint, _safe_output(asdict(prepared)))
                save(source_checkpoint, {"signature": source_signature})
            prepared_hash = digest(checkpoint)
            generated = json.loads(generated_checkpoint.read_text()) if generated_checkpoint.is_file() else None
            if (generated is not None and generated.get("entity_key") == key
                    and generated.get("prepared_sha256") == prepared_hash
                    and generated.get("generation_sha256") == content_key(generated.get("generation"))):
                generation = generated["generation"]
                states[key]["generation_checkpoint_reused"] = True
            else:
                generation = generate_text_candidates(pipeline, prepared)
                # Save the whole generation result, calls and search diagnostics
                # before the first scoring request. No text is regenerated on a
                # subsequent scoring retry with the same prepared evidence.
                serialized_generation = _safe_output(generation)
                save(generated_checkpoint, {"entity_key": key, "prepared_sha256": prepared_hash,
                    "generation": serialized_generation, "generation_sha256": content_key(serialized_generation),
                    "saved_at": now()})
            preview = copy(pipeline)
            preview.skip_stage4 = True
            deferred = preview.finish(prepared, generation_result=deepcopy(generation))
            directory, candidates, initial, search, outcome = write_result(row, deferred, generation_writer)
            states[key].update(status="generated", phase="waiting_for_scoring", updated_at=now(),
                entity_dir=str(directory), initial_texts=len(initial), total_texts=len(candidates),
                text_presentation_search=search, generation_checkpoint=str(generated_checkpoint),
                best_text_candidate_id=None, ranking_status="not_evaluated")
            export(root, manifest, states, "running", key)
            return {"row": row, "prepared": prepared, "generation": generation,
                    "started": started, "generated_checkpoint": generated_checkpoint}
        finally:
            cache.flush()
            clear_text_call_history(pipeline)

    def score(entry):
        row = entry["row"]
        states[row["entity_key"]].update(status="scoring", phase="stage4", updated_at=now())
        export(root, manifest, states, "running", row["entity_key"])
        try:
            result = pipeline.finish(entry["prepared"], generation_result=deepcopy(entry["generation"]))
            return result
        finally:
            cache.flush()
            clear_text_call_history(pipeline)

    def persist(entry, result):
        row, key = entry["row"], entry["row"]["entity_key"]
        directory, candidates, initial, search, outcome = write_result(row, result)
        ranking_status = result["final"].get("ranking_status")
        scoring = text_scoring_summary(result, candidates)
        scoring_failure = scoring["scoring_status"] == "failed"
        if outcome != "insufficient_evidence" and scoring_failure:
            outcome = "failed"
        states[key].update(status=outcome, phase="scoring_failed" if scoring_failure else "finished",
            **scoring,
            updated_at=now(), entity_dir=str(directory), elapsed_seconds=round(time.perf_counter() - entry["started"], 2),
            initial_texts=len(initial), total_texts=len(candidates),
            distinct_initial_texts=len({c["generated_content"]["value"].strip() for c in initial}),
            best_text_candidate_id=result["final"].get("best_text_candidate_id"), ranking_status=ranking_status,
            text_presentation_search=search)
        if outcome != "failed":
            for name in ("error", "error_type"):
                states[key].pop(name, None)
        print(f"[{now()}] status={outcome} entity={key} texts={len(candidates)}", flush=True)
        writer.write_summary()
        export(root, manifest, states, "running")

    def failure(row, exc, phase):
        key = row["entity_key"]
        writer.record_failure(row, exc)
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        failure_phase = ("stage2_selection_review_incomplete" if
                         getattr(exc, "failure_code", None) == "stage2_selection_review_incomplete"
                         else phase + "_failed")
        states[key] = {**states.get(key, {}), "status": "failed", "phase": failure_phase,
            "updated_at": now(), "error_type": type(exc).__name__, "error": _safe_output(str(exc))}
        writer.write_summary()
        export(root, manifest, states, "running")

    try:
        return run_text_queue(rows, pipeline.ranking_engine, generate, score, persist, failure)
    finally:
        cache.flush()
        for key, state in states.items():
            if state.get("status") in {"generating", "generated", "scoring"}:
                state.update(status="interrupted", phase="resume_from_checkpoint", updated_at=now())
        export(root, manifest, states, "running")


def worker(root):
    config, manifest = check_job(root)
    project, dataset = Path(config["project_root"]), Path(config["dataset_dir"])
    sys.path.insert(0, str(root / "code_snapshot"))
    from mmkgc.data import MKGWDataStore
    from mmkgc.defaults import build_default_mainline_runtime, load_runtime_environment
    from mmkgc.io import RunWriter
    from mmkgc.ranking.factory import build_model_fusion_engine
    load_runtime_environment(project)
    states = json.loads((root / "entity_status.json").read_text()) if (root / "entity_status.json").is_file() else {}
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(root / "worker_pid.json", {"pid": os.getpid(), "started_at": now()})
        export(root, manifest, states, "waiting_for_local_model")
        from urllib import request
        deadline = time.monotonic() + 1200
        from mmkgc.adapters.qwen import load_qwen_config
        local = load_qwen_config(config["runtime_kwargs"]["model_config"])
        while True:
            try:
                body = json.dumps({"model": local.model_name, "messages": [{"role": "user", "content": "Reply OK."}],
                                   "max_tokens": 4, "temperature": 0}).encode()
                probe = request.Request(local.base_url.rstrip('/') + '/chat/completions', data=body,
                                        headers={"Content-Type": "application/json", "Authorization": "Bearer " + local.api_key})
                with request.urlopen(probe, timeout=30) as response:
                    if response.status == 200 and json.load(response).get("choices"):
                        break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("local Qwen service was not ready within 20 minutes")
            time.sleep(5)
        print(f"[{now()}] local Qwen service ready", flush=True)
        export(root, manifest, states, "initializing")
        # Initialize the frozen pipeline's scorers using the actual project resource root.
        runtime = build_default_mainline_runtime(**config["runtime_kwargs"], skip_stage4=True)
        pipeline = runtime.pipeline
        pipeline.ranking_engine = build_model_fusion_engine(project, root / "config_snapshots/stage4.yaml")
        pipeline.skip_stage4 = False
        from mmkgc.text_completion.runtime import install_text_runtime
        cache = install_text_runtime(pipeline, root / "validated_cache")
        store = MKGWDataStore(dataset, graph_split=config["graph_split"])
        for pass_number in range(1, config["max_passes"] + 1):
            pending = [row for row in manifest if states.get(row["entity_key"], {}).get("status") not in
                       {"completed", "insufficient_evidence", "diversity_shortfall"}]
            if not pending:
                break
            attempt_name = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S") + f"_pass{pass_number}"
            writer = RunWriter(root / "attempts", attempt_name, config)
            queue_stats = run_text_pass(root, config, pending, manifest, states, pipeline, store, writer, cache)
            save(root / "execution_stats.json", {**queue_stats, "pass": pass_number,
                                                 "cache_hits": dict(cache.hits), "updated_at": now()})
        complete = all(states.get(row["entity_key"], {}).get("status") == "completed" for row in manifest)
        failed = any(state.get("status") == "failed" for state in states.values())
        partial = any(state.get("scoring_status") == "partial" for state in states.values())
        export(root, manifest, states, "completed_with_partial_scoring" if complete and partial else "completed" if complete else
               "completed_with_failures" if failed else "completed_with_shortfalls")
        print((root / "progress.json").read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, default=3)
    parser.add_argument("--scope", choices=("all", "test"), default="all")
    parser.add_argument("--text-policy", choices=("usable_description", "empty_description", "abstract"),
                        default="usable_description")
    parser.add_argument('--skip-completed-from', type=Path,
                        help='New job only: exclude completed entities with a valid selected text from this job')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--worker", action="store_true")
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--check-services", action="store_true")
    actions.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.skip_completed_from and any((args.worker, args.check, args.check_services, args.launch)):
        parser.error('--skip-completed-from is only valid when preparing a new job')
    root = args.job_dir.resolve()
    if args.check:
        config, manifest = check_job(root)
        print(json.dumps({"job_dir": str(root), "entities": len(manifest),
                          "candidate_budget": config["candidate_budget"], "scope": config["scope"],
                          "text_policy": config["text_policy"]}, ensure_ascii=False))
    elif args.check_services:
        check_services(root)
    elif args.launch:
        launch(root)
    elif args.worker:
        worker(root)
    else:
        prepare(PROJECT, root, args.candidate_budget, scope=args.scope, text_policy=args.text_policy,
                skip_completed_from=args.skip_completed_from)


if __name__ == "__main__":
    main()
