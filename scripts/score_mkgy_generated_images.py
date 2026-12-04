"""Sample saved MKG-Y candidates and run Stage 4 plus bounded Reflection.

Initial images and Stage 0-2 are restored, never regenerated. Results, per-round
rankings and optional repair images are written to a separate resumable job.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sys
import threading
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("image_scoring_batch", Path(__file__).with_name("complete_mkgw_missing_images.py"))
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


def saved_stage4_failure_images(source, directory, budget):
    """Recover a complete initial image set without changing failed checkpoints."""
    directory = Path(directory).resolve(strict=True)
    directory.relative_to(source)
    generation = batch.load(directory / "3_relation_alternation_generation.json")["data"]
    candidates = generation["image_candidates"]
    ids = [item["candidate_id"] for item in candidates]
    if (generation.get("candidate_budget") != budget or len(ids) != budget
            or len(set(ids)) != budget or any(not re.fullmatch(r"image_[0-9]+", cid) for cid in ids)):
        raise ValueError("Stage 4 recovery requires a complete initial image set")
    images = []
    for cid in ids:
        path = (directory / "generated_images" / (cid + ".png")).resolve(strict=True)
        path.relative_to(directory)
        images.append({"candidate_id": cid, "image_path": str(path), "image_sha256": batch.sha256(path)})
    return images


def apply_record_text_overrides(store, manifest, overrides):
    """Restore the exact text used by the source job, keeping the dataset intact."""
    ids = {row["entity_key"]: row["entity_id"] for row in manifest}
    for key, item in overrides.items():
        if (ids.get(key) != item["entity_id"] or store.entity_key(item["entity_id"]) != key
                or not isinstance(item["text"], str) or not item["text"].strip()):
            raise ValueError("Text override entity is outside the scoring manifest")
        store.entity_info[key] = {**store.entity_info[key], "description": item["text"]}
        store.entity_texts.pop(key, None)


def select_sample(source, count, seed, *, exclude_keys=(), include_keys=None, recover_failed_stage4=False):
    source = Path(source).resolve()
    config = batch.load(source / "job_config.json")
    if recover_failed_stage4 and config.get("skip_stage4"):
        raise ValueError("Stage 4 recovery requires a full scoring source job")
    if not config.get("skip_stage4") and not recover_failed_stage4:
        raise ValueError("Source must be a Stage 0-3 generation job")
    budget = config["candidate_budget"]
    excluded = set(exclude_keys)
    included = set(include_keys) if include_keys is not None else None
    eligible = []
    for item in batch.load(source / "entity_manifest.json"):
        if item["entity_key"] in excluded:
            continue
        if included is not None and item["entity_key"] not in included:
            continue
        checkpoint = source / "checkpoints" / (item["entity_key"] + ".json")
        if not checkpoint.is_file():
            continue
        row = batch.load(checkpoint)
        if recover_failed_stage4:
            if (row.get("status") != "failed" or row.get("failed_stage") != "stage4"
                    or row.get("error_type") != "RankingEvaluationError"
                    or row.get("initial_image_count") != budget or row.get("generated_image_count") != budget):
                continue
            directory = Path(row["artifact_dir"]).resolve(strict=True)
            images = saved_stage4_failure_images(source, directory, budget)
            eligible.append({**item, "source_entity_dir": str(directory), "source_checkpoint": str(checkpoint),
                             "source_images": images, "source_failure": {key: row.get(key) for key in
                             ("status", "failed_stage", "error_type", "error_message")}})
        elif row.get("status") == "generated" and row.get("generated_image_count") == budget:
            eligible.append({**item, "source_entity_dir": str(Path(row["artifact_dir"]).resolve()),
                             "source_checkpoint": str(checkpoint), "source_images": row["generated_images"]})
    eligible.sort(key=lambda row: row["entity_id"])
    if included is not None and {r["entity_key"] for r in eligible} != included:
        raise ValueError("Requested reflection entities must all have their full original image budget")
    if type(count) is not int or count < 1 or count > len(eligible):
        raise ValueError(f"Sample size must be 1..{len(eligible)}")
    selected = random.Random(seed).sample(eligible, count)
    return sorted(selected, key=lambda row: row["entity_id"]), len(eligible), config


def completed_exclusions(prior_job):
    prior = Path(prior_job).resolve()
    config_path = prior / "job_config.json"
    config = batch.load(config_path)
    if config.get("skip_stage4") or config.get("observation_only"):
        raise ValueError("Exclusions must come from a full Stage 4 scoring job")
    manifest = prior / "entity_manifest.json"
    keys, paths = set(), [config_path, manifest]
    for item in batch.load(manifest):
        checkpoint = prior / "checkpoints" / (item["entity_key"] + ".json")
        if checkpoint.is_file() and batch.load(checkpoint).get("status") == "completed":
            keys.add(item["entity_key"])
            paths.append(checkpoint)
    return keys, paths


def prepare(source, root, count=50, seed=20261121, *, observation_only=False, prior_score_job=None,
            exclude_score_job=None, retest_reflections_from=None, recover_failed_stage4=False):
    import yaml
    sys.path.insert(0, str(PROJECT))
    source, root = Path(source).resolve(), Path(root).resolve()
    root.relative_to((PROJECT / "outputs").resolve())
    if root.exists():
        raise FileExistsError(root)
    if recover_failed_stage4 and (observation_only or prior_score_job or exclude_score_job or retest_reflections_from):
        raise ValueError("Stage 4 failure recovery cannot be combined with observation replay or reflection retests")
    excluded, exclusion_files = completed_exclusions(exclude_score_job) if exclude_score_job else (set(), [])
    retest, retest_files = {}, []
    if retest_reflections_from:
        if observation_only or exclude_score_job:
            raise ValueError("Reflection retest cannot be combined with observation-only or exclusions")
        prior_retest = Path(retest_reflections_from).resolve()
        for item in batch.load(prior_retest / "entity_manifest.json"):
            checkpoint = prior_retest / "checkpoints" / (item["entity_key"] + ".json")
            if not checkpoint.is_file():
                continue
            directory = Path(batch.load(checkpoint).get("artifact_dir", ""))
            final = directory / "4_kg_aware_candidate_consistency_ranking.json"
            if not final.is_file():
                continue
            ranking = batch.load(final)["data"]["image_ranking"]
            repairs = [r for r in ranking.get("ranked_candidates", []) if r.get("source_candidate_id")]
            if not repairs:
                continue
            if len(repairs) != 1:
                raise ValueError("Controlled retest requires exactly one prior reflection image per entity")
            initial = directory / "stage4_round_01.json"
            retest[item["entity_key"]] = {"initial_ranking": batch.load(initial),
                "expression_target": repairs[0].get("expression_target"), "prior_reflection": repairs[0],
                "prior_entity_dir": str(directory), "prior_initial_ranking": str(initial)}
            retest_files.extend((checkpoint, initial, final))
        if not retest:
            raise ValueError("Prior score job has no saved reflection candidates")
        count = len(retest)
    rows, eligible, original = select_sample(source, count, seed, exclude_keys=excluded,
                                            include_keys=retest if retest_reflections_from else None,
                                            recover_failed_stage4=recover_failed_stage4)
    prior_files, saved_selections = list(exclusion_files), {}
    if observation_only:
        if prior_score_job is None:
            raise ValueError("Observation-only replay requires a prior scored job")
        prior = Path(prior_score_job).resolve()
        prior_manifest = prior / "entity_manifest.json"
        if [row["entity_key"] for row in batch.load(prior_manifest)] != [row["entity_key"] for row in rows]:
            raise ValueError("Prior scored job must contain the same sampled entities in the same order")
        prior_files.append(prior_manifest)
        for row in rows:
            checkpoint = prior / "checkpoints" / (row["entity_key"] + ".json")
            directory = Path(batch.load(checkpoint)["artifact_dir"])
            ranking_file = directory / "4_kg_aware_candidate_consistency_ranking.json"
            ranking = batch.load(ranking_file)["data"]["image_ranking"]
            candidates = {c["candidate_id"]: c for c in
                          ranking.get("ranked_candidates", []) + ranking.get("rejected_candidates", [])}
            best = ranking["best_candidate_id"]
            ids = {image["candidate_id"] for image in row["source_images"]}
            if best not in ids or not ids <= set(candidates):
                raise ValueError("Observation replay requires the prior best to be an original candidate")
            saved_selections[row["entity_key"]] = {"best_candidate_id": best,
                "scores": {cid: candidates[cid]["final_score"] for cid in ids}}
            prior_files.extend((checkpoint, ranking_file))
    batch.verify_inputs(original)
    overrides = {}
    if original.get("record_text_overrides"):
        overrides_path = Path(original["record_text_overrides"]).resolve(strict=True)
        if original["input_sha256"].get(str(overrides_path)) != batch.sha256(overrides_path):
            raise ValueError("Source text overrides must be bound to the source job fingerprints")
        keys = {row["entity_key"] for row in rows}
        overrides = {key: value for key, value in batch.load(overrides_path).items() if key in keys}
        prior_files.append(overrides_path)
    if recover_failed_stage4:
        from mmkgc.data import MKGWDataStore
        from mmkgc.io.resume import load_saved_image_run
        store = MKGWDataStore(original["dataset_dir"], graph_split="train")
        apply_record_text_overrides(store, rows, overrides)
        for row in rows:
            record = batch.fresh_missing_record(store.build_record(row["entity_id"], "image"))
            load_saved_image_run(row["source_entity_dir"], record, original["candidate_budget"])
    # Verify all sampled PNGs before publishing a scoring job.
    for row in rows:
        for item in row["source_images"]:
            path = Path(item["image_path"]).resolve()
            path.relative_to(source)
            if batch.sha256(path) != item["image_sha256"]:
                raise ValueError("Source image fingerprint changed: " + str(path))
    root.mkdir(parents=True)
    snapshots = root / "config_snapshots"
    snapshots.mkdir()
    shutil.copytree(PROJECT / "mmkgc", root / "code_snapshot/mmkgc",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("SDXL", "Qwen3-Reranker-4B", "Qwen", "CLIP", "blip-itm-large-coco", "Sentence-BERT", "models", ".env"):
        path = PROJECT / name
        if path.exists():
            (root / "code_snapshot" / name).symlink_to(path, target_is_directory=path.is_dir())
    (root / "code_snapshot/configs").symlink_to(snapshots, target_is_directory=True)
    for name in ("qwen7b-mainline.yaml", "qwen7b-stage1.yaml", "qwen7b-stage2.yaml", "openai-gpt4o-mini-judge.yaml"):
        shutil.copy2(PROJECT / "configs" / name, snapshots / name)
    profile = yaml.safe_load((PROJECT / "configs/stage4-model-fusion-gpu1-visible.yaml").read_text())
    for name in (("sentence_bert", "bertscore", "clip", "blip_itm") if observation_only else ("sentence_bert", "bertscore")):
        profile[name].update(enabled=False, required=False)
    profile["gpt4omini_judge"]["model_config"] = str(snapshots / "openai-gpt4o-mini-judge.yaml")
    profile["gpt4omini_judge"]["max_concurrency"] = 3
    (snapshots / "stage4.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    shutil.copy2(__file__, snapshots / "completion_runner.py")
    shutil.copy2(batch.__file__, snapshots / "complete_mkgw_missing_images.py")
    batch.save(root / "entity_manifest.json", rows)
    kwargs = dict(original["runtime_kwargs"])
    kwargs.update(skip_stage4=False, stage4_config=str(snapshots / "stage4.yaml"),
                  model_config=str(snapshots / "qwen7b-mainline.yaml"),
                  stage1_model_config=str(snapshots / "qwen7b-stage1.yaml"),
                  stage2_model_config=str(snapshots / "qwen7b-stage2.yaml"))
    inputs = [root / "entity_manifest.json", source / "job_config.json", *prior_files]
    if overrides:
        batch.save(snapshots / "record_text_overrides.json", overrides)
    if observation_only:
        batch.save(root / "saved_selections.json", saved_selections)
        inputs.append(root / "saved_selections.json")
    if retest_reflections_from:
        batch.save(root / "saved_initial_reflections.json", retest)
        inputs.extend([root / "saved_initial_reflections.json", *retest_files])
    inputs += [p for p in (root / "code_snapshot/mmkgc").rglob("*") if p.is_file() and p.suffix in {".py", ".txt"}]
    inputs += list(snapshots.iterdir())
    # Dataset fingerprints from the generation job bind source text and graph.
    dataset = Path(original["dataset_dir"]).resolve()
    inputs += [Path(path) for path in original["input_sha256"] if Path(path).is_relative_to(dataset)]
    for row in rows:
        directory = Path(row["source_entity_dir"])
        inputs.append(Path(row["source_checkpoint"]))
        inputs += [p for p in directory.rglob("*") if p.is_file()]
    config = {"created_at": batch.now(), "project_root": str(root / "code_snapshot"),
              "source_project_root": str(PROJECT), "source_generation_job": str(source),
              "dataset_dir": str(dataset), "expected_entities": len(rows),
              "sampling": {"method": "uniform_without_replacement", "seed": seed,
                           "eligible_entities": eligible, "sample_size": count},
              "candidate_budget": original["candidate_budget"], "expected_initial_images": count * original["candidate_budget"],
              "graph_split": "train", "scope": "score_saved_candidates_and_bounded_reflection",
              "skip_stage4": False, "require_full_initial_budget": True, "entity_pipeline": False,
              "code_frozen": True, "prerequisite": None, "runtime_kwargs": kwargs,
              "qwen_endpoint": original["qwen_endpoint"], "storage_policy": batch.STORAGE_POLICY,
              "input_sha256": {str(p.resolve()): batch.sha256(p) for p in inputs}}
    if overrides:
        config["record_text_overrides"] = str(snapshots / "record_text_overrides.json")
        config["completed_text_source_dataset"] = original.get("completed_text_source_dataset")
    if recover_failed_stage4:
        config.update(recover_failed_stage4=True, scope="recover_failed_stage4_and_bounded_reflection")
        if len(rows) == eligible:
            config["sampling"] = {"method": "all_failed_stage4_entities", "sample_size": len(rows),
                                  "eligible_entities": eligible, "entity_keys": [r["entity_key"] for r in rows]}
    if observation_only:
        config.update(observation_only=True, prior_score_job=str(prior),
                      scope="fact_observations_and_bounded_reflection",
                      score_semantics="prior_selection_score_not_recomputed")
    if exclude_score_job:
        config["excluded_completed_scoring"] = {"job_dir": str(Path(exclude_score_job).resolve()),
                                                "entity_count": len(excluded), "entity_keys": sorted(excluded)}
    if retest_reflections_from:
        config.update(retest_reflections_from=str(prior_retest), initial_scoring_reused=True,
                      frozen_reflection_goals=True, scope="controlled_reflection_retest")
        config["sampling"] = {"method": "all_prior_reflection_entities", "sample_size": len(rows),
                              "eligible_entities": eligible, "entity_keys": [r["entity_key"] for r in rows]}
    batch.save(root / "job_config.json", config)
    job = batch.Job(root)
    batch.initialize_stage_layout(job)
    job.state.update(status="prepared", current_entity=None, current_stage="prepared")
    job.flush(reports=True)
    return root


def check(root, services=False):
    root = Path(root).resolve()
    config = batch.load(root / "job_config.json")
    batch.verify_inputs(config)
    if services:
        sys.path.insert(0, str(root / "code_snapshot"))
        from mmkgc.defaults import load_runtime_environment
        from mmkgc.adapters.qwen import load_qwen_config
        from mmkgc.ranking.profiles import load_stage4_profile, preflight_stage4_profile
        from urllib import request
        load_runtime_environment(config["source_project_root"])
        profile = load_stage4_profile(config["runtime_kwargs"]["stage4_config"], project_root=config["source_project_root"])
        failures = preflight_stage4_profile(profile, project_root=config["source_project_root"])
        if failures:
            raise RuntimeError("; ".join(failures))
        for label, filename in (("Qwen", config["runtime_kwargs"]["model_config"]),
                                ("Judge", profile.gpt4omini_judge.model_config)):
            model = load_qwen_config(filename)
            body = {"model": model.model_name, "messages": [{"role": "user", "content": "Reply OK."}],
                    "max_tokens": 8, "temperature": 0}
            probe = request.Request(model.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + model.api_key})
            try:
                with request.urlopen(probe, timeout=30) as response:
                    reply = json.load(response)
                if not reply.get("choices", [{}])[0].get("message", {}).get("content"):
                    raise ValueError("empty response")
            except Exception as exc:
                raise RuntimeError(f"{label} probe failed: {type(exc).__name__}") from None
            print(f"{label} ready: {model.model_name}", flush=True)
    return config


@contextmanager
def capture_ranking_rounds(pipeline, directory, row, job):
    """Durably capture initial and repair scoring before the next phase runs."""
    from mmkgc.io.writer import _safe_output, _stage_artifact
    original = pipeline.ranking_engine.rank
    rounds = []

    def rank(context, *args, **kwargs):
        row["current_stage"] = "stage4_initial" if not rounds else "stage4_after_reflection"
        job.state["current_stage"] = row["current_stage"]
        job.flush()
        result = original(context, *args, **kwargs)
        filename = f"stage4_round_{len(rounds) + 1:02d}.json"
        batch.save(directory / filename, _safe_output(_stage_artifact("kg_aware_candidate_consistency_ranking", result)))
        rounds.append({"file": filename, "ranking_status": result.get("ranking_status"),
                       "best_candidate_id": result.get("image_ranking", {}).get("best_candidate_id")})
        batch.save(directory / "scoring_rounds.json", rounds)
        row["scoring_round_count"] = len(rounds)
        job.checkpoint(row)
        return result

    with patch.object(pipeline.ranking_engine, "rank", rank):
        yield rounds


def run_replay(job, pipeline, store, writer, retry_failed=False):
    from mmkgc.io.resume import load_saved_image_run
    from mmkgc.io.writer import _entity_dir_name, _safe_output
    for index, item in batch.pending_entities(job, retry_failed):
        entry = batch.begin_entity(job, item, index)
        row = entry["row"]
        directory = writer.entities_dir / _entity_dir_name(item["entity_key"])
        directory.mkdir(exist_ok=True)
        try:
            record = batch.fresh_missing_record(store.build_record(item["entity_id"], "image"))
            if record.entity_key != item["entity_key"]:
                raise ValueError("Source entity identity mismatch")
            entry["record"] = record
            prepared, generation = load_saved_image_run(item["source_entity_dir"], record, job.config["candidate_budget"])
            # Verify bytes against the frozen manifest, not just metadata.
            for image in item["source_images"]:
                if batch.sha256(image["image_path"]) != image["image_sha256"]:
                    raise ValueError("Source image changed before scoring")
            batch.publish_entity_directory(job, row, directory)
            batch.save(directory / "source_generation.json", {"source_entity_dir": item["source_entity_dir"],
                       "source_images": item["source_images"], "initial_generation_reused": True})
            with batch.StageTimer(job, row), capture_ranking_rounds(pipeline, directory, row, job):
                result = pipeline.finish(prepared, generation_result=generation)
            ranking = result["kg_aware_candidate_consistency_ranking"]
            reflection = ranking.get("stage3_regeneration", {"attempted": False, "status": "not_triggered"})
            row.update(reflection_attempted=bool(reflection.get("attempted")),
                       reflection_status=reflection.get("status", "completed" if reflection.get("attempted") else "not_triggered"),
                       repair_image_count=sum(bool(a.get("image_bytes") if isinstance(a, dict) else a.image_bytes)
                           for a in result["generated_image_artifacts"]
                           if (a.get("candidate_id") if isinstance(a, dict) else a.candidate_id).startswith("image_safe_")),
                       initial_generation_reused=True)
            batch.persist_entity_result(job, writer, entry, result)
            batch.save(directory / "reflection_summary.json", _safe_output(reflection))
            result = None
        except Exception as exc:
            batch.record_entity_failure(job, writer, entry, exc)
        except BaseException:
            row["status"] = "interrupted"
            raise
        finally:
            batch.finish_entity(job, writer, entry)
            batch.clear_call_history(pipeline)
            summarize(job)


def summarize(job):
    processed = [r for r in job.rows.values() if r.get("status") in batch.TERMINAL]
    batch.save(job.root / "stage4_reflection_summary.json", {
        "updated_at": batch.now(), "target_entities": len(job.manifest), "processed_entities": len(processed),
        "entity_status_counts": dict(Counter(r.get("status") for r in job.rows.values())),
        "reflection_attempted_entities": sum(bool(r.get("reflection_attempted")) for r in processed),
        "reflection_status_counts": dict(Counter(r.get("reflection_status", "unavailable") for r in processed)),
        "repair_image_count": sum(r.get("repair_image_count", 0) for r in processed),
        "source_initial_images_reused": sum(r.get("initial_image_count", 0) for r in processed),
        "failures": [{k:r.get(k) for k in ("entity_key", "failed_stage", "error_type", "error_message")}
                     for r in processed if r.get("status") in {"failed", "export_failed"}],
    })
    if job.config.get("observation_only"):
        summarize_observations(job)


def summarize_observations(job):
    totals = {"all": Counter(), "selected": Counter()}
    expressions = {"all": Counter(), "selected": Counter()}
    diagnostics, enhancements = Counter(), Counter()
    valid_images = 0
    for row in job.rows.values():
        if row.get("status") not in batch.TERMINAL or not row.get("artifact_dir"):
            continue
        path = Path(row["artifact_dir"]) / "4_kg_aware_candidate_consistency_ranking.json"
        if not path.is_file():
            continue
        data = batch.load(path)["data"]
        ranking = data.get("image_ranking", {})
        items = {c["candidate_id"]: c for c in ranking.get("ranked_candidates", []) + ranking.get("rejected_candidates", [])}
        feedback = data.get("stage3_regeneration", {}).get("feedback", {})
        diagnostic = feedback.get("expression_enhancement", {})
        diagnostics[diagnostic.get("skip_reason") or diagnostic.get("status", "unavailable")] += 1
        for cid, item in items.items():
            checks = (item.get("observation") or {}).get("fact_checks", [])
            valid_images += bool(checks)
            groups = ("all", "selected") if cid == ranking.get("best_candidate_id") else ("all",)
            for group in groups:
                totals[group].update(c["status"] for c in checks)
                expressions[group].update(c["status"] for c in (item.get("judge_rubrics") or {}).get("fact_expression_checks", []))
            if item.get("reflection_kind") == "expression":
                enhancements["accepted" if item.get("expression_eligible") else item.get("expression_skip_reason", "not_accepted")] += 1
    batch.save(job.root / "fact_observation_summary.json", {
        "updated_at": batch.now(), "evaluation_mode": "fact_observations_and_reflection",
        "composite_ranking_recomputed": False, "valid_observed_images": valid_images,
        "fact_checks": {k:dict(v) for k,v in totals.items()},
        "fact_expression_checks": {k:dict(v) for k,v in expressions.items()},
        "expression_plan_results": dict(diagnostics), "expression_candidate_results": dict(enhancements)})


def worker(root, retry_failed=False):
    root = Path(root).resolve()
    config = check(root)
    sys.path.insert(0, str(root / "code_snapshot"))
    from mmkgc.data import MKGWDataStore
    from mmkgc.defaults import build_default_mainline_runtime
    from mmkgc.ranking.factory import build_model_fusion_engine
    from mmkgc.io import RunWriter
    job = batch.Job(root)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        job.clock_started = time.perf_counter()
        job.state.update(pid=os.getpid(), status="initializing", current_stage="initializing")
        job.flush(reports=True)
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(20):
                job.flush()

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            kwargs = dict(config["runtime_kwargs"])
            kwargs["skip_stage4"] = True
            pipeline = build_default_mainline_runtime(**kwargs).pipeline
            pipeline.ranking_engine = build_model_fusion_engine(config["source_project_root"], kwargs["stage4_config"])
            if config.get("observation_only"):
                from mmkgc.ranking.observation_replay import SavedSelectionObservationEngine
                pipeline.ranking_engine = SavedSelectionObservationEngine(
                    base_engine=pipeline.ranking_engine, saved_selections=batch.load(root / "saved_selections.json"))
            if config.get("retest_reflections_from"):
                from mmkgc.ranking.reflection_replay import SavedInitialReflectionEngine
                pipeline.ranking_engine = SavedInitialReflectionEngine(pipeline.ranking_engine,
                    batch.load(root / "saved_initial_reflections.json"))
            pipeline.skip_stage4 = False
            store = MKGWDataStore(config["dataset_dir"], graph_split="train")
            if config.get("record_text_overrides"):
                apply_record_text_overrides(store, job.manifest, batch.load(config["record_text_overrides"]))
            attempts = root / "attempts"
            number = max([int(p.name.split('_')[-1]) for p in attempts.glob('attempt_*') if p.is_dir()] or [0]) + 1
            writer = RunWriter(attempts, f"attempt_{number:04d}", config)
            job.state.update(status="running", current_stage="between_entities")
            job.event("SCORING_BATCH_START", expected_entities=len(job.manifest), initial_generation_reused=True)
            run_replay(job, pipeline, store, writer, retry_failed)
            job.state.update(status="completed" if all(r["status"]=="completed" for r in job.rows.values())
                             else "completed_with_failures", finished_at=batch.now())
            return 0
        except BaseException as exc:
            job.state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                             error_type=type(exc).__name__, error_message=str(exc))
            if not isinstance(exc, KeyboardInterrupt):
                import traceback
                traceback.print_exc()
            return 1
        finally:
            stop.set()
            thread.join(timeout=1)
            job.flush(reports=True)
            summarize(job)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path)
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--check-services", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--recover-failed-stage4", action="store_true",
                        help="Score preserved initial images from failed Stage 4 entries in a full pipeline job")
    parser.add_argument("--observations-only", action="store_true",
                        help="Run Judge observations and Reflection with saved best selection; skip CLIP/BLIP/fusion")
    parser.add_argument("--prior-score-job", type=Path)
    parser.add_argument("--exclude-score-job", type=Path,
                        help="Exclude entities already completed by this full Stage 4 scoring job")
    parser.add_argument("--retest-reflections-from", type=Path,
                        help="Retest every prior reflected entity, reusing initial scores and frozen visual goals")
    args = parser.parse_args(argv)
    if args.check:
        config = check(args.check, args.check_services)
        print(json.dumps({"job_dir": str(args.check.resolve()), "entities": config["expected_entities"],
                          "sampling": config["sampling"]}, ensure_ascii=False))
        return 0
    if args.worker:
        check(args.worker)
        if args.launch:
            batch.launch(args.worker, args.retry_failed)
            return 0
        return worker(args.worker, args.retry_failed)
    if not args.source_job or not args.job_dir:
        parser.error("--source-job and --job-dir are required for preparation")
    root = prepare(args.source_job, args.job_dir, args.sample_size, args.seed,
                   observation_only=args.observations_only, prior_score_job=args.prior_score_job,
                   exclude_score_job=args.exclude_score_job, retest_reflections_from=args.retest_reflections_from,
                   recover_failed_stage4=args.recover_failed_stage4)
    print(json.dumps({"prepared_job": str(root), "sample_size": len(batch.load(root / "entity_manifest.json")), "seed": args.seed}, ensure_ascii=False))
    if args.launch:
        check(root, services=True)
        batch.launch(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
