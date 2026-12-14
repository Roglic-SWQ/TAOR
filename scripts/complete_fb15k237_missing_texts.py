"""Generate missing FB15k-237 descriptions without Stage 4 scoring or source edits."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root, budget, endpoint):
    import yaml
    from mmkgc.data.fb15k237 import FB15k237DataStore
    if budget < 1:
        raise ValueError("Candidate budget must be positive")
    root.relative_to(PROJECT / "outputs")
    dataset = PROJECT / "datasets/FB15k-237"
    store = FB15k237DataStore(dataset, graph_split="train")
    manifest = store.missing_text_manifest()
    if not manifest:
        raise ValueError("No missing long descriptions")
    root.mkdir(parents=True, exist_ok=False)
    snapshots = root / "config_snapshots"
    snapshots.mkdir()
    shutil.copytree(PROJECT / "mmkgc", root / "code_snapshot/mmkgc",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(__file__, snapshots / "completion_runner.py")
    for name in ("qwen7b-mainline.yaml", "qwen7b-stage1.yaml", "qwen7b-stage2.yaml"):
        value = yaml.safe_load((PROJECT / "configs" / name).read_text())
        if value["lmm"].get("api_key") not in (None, "", "EMPTY"):
            raise ValueError("Local model configuration must not contain credentials")
        value["lmm"]["base_url"] = endpoint
        (snapshots / name).write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    inputs = ("entities.txt", "relations.txt", "entity2text.txt", "entity2textlong.txt",
              "relation2text.txt", "train.tsv", "image_alignment/entity2images.json")
    config = {"created_at": now(), "project_root": str(PROJECT), "dataset_dir": str(dataset),
        "dataset_type": "fb15k237", "graph_split": "train", "missing_mode": "text",
        "candidate_budget": budget, "expected_entities": len(manifest), "skip_stage4": True,
        "scoring_status": "not_evaluated", "source_files_modified": False,
        "input_sha256": {name: digest(dataset / name) for name in inputs},
        "image_sha256": {path: digest(path) for row in manifest for path in store.image_paths(row["entity_id"])},
        "runtime_kwargs": {"missing_mode": "text", "candidate_budget": budget,
            "dataset_root": str(dataset), "model_config": str(snapshots / "qwen7b-mainline.yaml"),
            "stage1_model_config": str(snapshots / "qwen7b-stage1.yaml"),
            "stage2_model_config": str(snapshots / "qwen7b-stage2.yaml"),
            "stage1_reranker_model_dir": str(PROJECT / "Qwen3-Reranker-4B"),
            "stage1_reranker_device": "cuda:0", "model_call_timeout_seconds": 120,
            "knowledge_stage_timeout_seconds": 300, "max_selected_facts": 64,
            "relevance_fact_budget": 64, "skip_stage4": True}}
    config["snapshot_sha256"] = {str(p.relative_to(root)): digest(p)
        for directory in (root / "code_snapshot", snapshots) for p in directory.rglob("*") if p.is_file()}
    save(root / "job_config.json", config)
    save(root / "entity_manifest.json", manifest)
    export(root, config, manifest, {}, "prepared")
    (root / "README.md").write_text(
        f"FB15k-237：{len(manifest)} 个实体，每实体目标 {budget} 条英文文本候选。\n\n"
        "仅使用训练图谱和已有原图；千问服务与本地 Qwen3-Reranker 使用不同 GPU。\n"
        "Stage 4 和依赖评分反馈的修复均未运行，不选择最佳稿，不覆盖源数据。\n"
        "candidates.tsv 保存生成文本；progress.json 和 worker.log 保存进度。\n"
        "checkpoints 和逐实体阶段文件保留事实、提示、调用与结果，供后续评分使用。\n",
        encoding="utf-8")
    print(json.dumps({"job_dir": str(root), "entities": len(manifest), "candidate_budget": budget,
                      "skip_stage4": True}, ensure_ascii=False), flush=True)


def check(root):
    config = json.loads((root / "job_config.json").read_text())
    if config["skip_stage4"] is not True or config["runtime_kwargs"]["skip_stage4"] is not True:
        raise ValueError("This runner requires deferred scoring")
    for name, expected in config["input_sha256"].items():
        if digest(Path(config["dataset_dir"]) / name) != expected:
            raise ValueError(f"Dataset input changed: {name}")
    for path, expected in config["image_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Source image changed: {path}")
    for name, expected in config["snapshot_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen code/config changed: {name}")
    manifest = json.loads((root / "entity_manifest.json").read_text())
    if len(manifest) != config["expected_entities"] or len({r["entity_key"] for r in manifest}) != len(manifest):
        raise ValueError("Incomplete or duplicated manifest")
    return config, manifest


def export(root, config, manifest, states, status, current=None):
    counts = Counter(state.get("status") for state in states.values())
    rows = []
    for row in manifest:
        state = states.get(row["entity_key"], {})
        path = Path(state["entity_dir"]) / "text_candidates.json" if state.get("entity_dir") else None
        if path is None or not path.is_file():
            continue
        for candidate in json.loads(path.read_text()):
            text = candidate.get("generated_content", {}).get("value", "").strip()
            if text:
                rows.append({"entity_id": row["entity_key"], "entity_name": row["label"],
                    "candidate_id": candidate["candidate_id"], "text": text,
                    "scoring_status": "not_evaluated", "source": "generated_train_graph_and_existing_images"})
    tmp = root / "candidates.tsv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=("entity_id", "entity_name", "candidate_id",
                               "text", "scoring_status", "source"))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(root / "candidates.tsv")
    save(root / "entity_status.json", states)
    save(root / "progress.json", {"status": status, "updated_at": now(), "current_entity": current,
        "expected_entities": len(manifest), "generated_entities": counts["generated"],
        "failed_entities": counts["failed"], "shortfall_entities": counts["diversity_shortfall"],
        "insufficient_evidence_entities": counts["insufficient_evidence"],
        "candidate_budget": config["candidate_budget"], "generated_texts": len(rows),
        "scoring_status": "not_evaluated", "stage4_deferred": True})


def source_record(store, row):
    from mmkgc.data.contracts import build_modality_completion_policy
    from mmkgc.ranking.image_input import ImageInput
    record = store.build_record(row["entity_id"], "text")
    if record.entity_key != row["entity_key"] or record.description:
        raise ValueError("Target ID mismatch or target already has a description")
    good, bad = [], []
    for path in record.image_paths:
        try:
            image = ImageInput.from_bytes(entity_key=record.entity_key, candidate_id="source_image",
                                          image_bytes=Path(path).read_bytes())
            image.open_pil().load()
            good.append(path)
        except Exception as exc:
            bad.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
    existing = {"text": None, "image": good[0] if good else None, "image_summary": None}
    truth = {"text": None, "image": existing["image"]}
    return replace(record, existing_modalities=existing, ground_truth_modalities=truth, image_paths=good,
                   modality_completion_policy=build_modality_completion_policy("text", existing, truth)), bad


def worker(root):
    config, manifest = check(root)
    sys.path.insert(0, str(root / "code_snapshot"))
    from mmkgc.data.fb15k237 import FB15k237DataStore
    from mmkgc.defaults import build_default_mainline_runtime
    from mmkgc.io import RunWriter
    from mmkgc.io.writer import _entity_dir_name, _safe_output
    from mmkgc.pipeline import PreparedEntity
    from mmkgc.data.contracts import EntityRecord
    from mmkgc.text_completion.runtime import install_text_runtime, clear_text_call_history
    from mmkgc.text_completion.cache import content_key
    states = json.loads((root / "entity_status.json").read_text())
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(root / "worker_pid.json", {"pid": os.getpid(), "started_at": now(),
                                       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
        export(root, config, manifest, states, "initializing")
        runtime = build_default_mainline_runtime(**config["runtime_kwargs"])
        pipeline = runtime.pipeline
        if pipeline.ranking_engine is not None:
            raise ValueError("Scoring engine must not be initialized")
        # Fail before processing entities when the CPU model environment is incompatible.
        pipeline.evidence_reranker._load()
        cache = install_text_runtime(pipeline, root / "validated_cache")
        store = FB15k237DataStore(config["dataset_dir"], graph_split="train")
        attempts = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        writer = RunWriter(root / "attempts", attempts, config)
        checkpoints = root / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        for row in manifest:
            key = row["entity_key"]
            if states.get(key, {}).get("status") in {"generated", "insufficient_evidence"}:
                continue
            states[key] = {"status": "generating", "label": row["label"], "updated_at": now()}
            export(root, config, manifest, states, "running", key)
            print(f"[{now()}] generating {key} {row['label']}", flush=True)
            prepared = None
            try:
                record, bad = source_record(store, row)
                stem = str(row["entity_id"])
                if bad:
                    save(checkpoints / f"{stem}_excluded_images.json", bad)
                signature = content_key(asdict(record))
                checkpoint = checkpoints / f"{stem}_prepared.json"
                if checkpoint.is_file():
                    raw = json.loads(checkpoint.read_text())
                    if raw["source_signature"] != signature:
                        raise ValueError("Prepared checkpoint source changed")
                    payload = raw["prepared"]
                    payload["record"] = EntityRecord(**payload["record"])
                    prepared = PreparedEntity(**payload)
                else:
                    prepared = pipeline.prepare(record, "text")
                    save(checkpoint, {"source_signature": signature, "prepared": _safe_output(asdict(prepared))})
                result = pipeline.finish(prepared)
                if result["ranking_model_calls"] or result["final"]["ranking_status"] != "not_evaluated":
                    raise ValueError("Unexpected scoring activity")
                writer.write_entity(result)
                directory = writer.entities_dir / _entity_dir_name(key)
                payload = result["relation_alternation_generation"]["relation_alternation_generation"]
                candidates = payload.get("text_candidates", [])
                save(directory / "text_candidates.json", _safe_output(candidates))
                count = sum(bool(c.get("generated_content", {}).get("value", "").strip()) for c in candidates)
                generation_status = result["final"]["generation_status"]
                state = "generated" if count == config["candidate_budget"] else generation_status
                if state not in {"generated", "insufficient_evidence", "diversity_shortfall"}:
                    raise ValueError(f"Unexpected generation shortfall: {state}, {count} candidates")
                states[key] = {"status": state, "label": row["label"], "entity_dir": str(directory),
                    "generated_texts": count, "scoring_status": "not_evaluated", "updated_at": now()}
                print(f"[{now()}] {state} {key} candidates={count}", flush=True)
            except Exception as exc:
                states[key] = {**states[key], "status": "failed", "error_type": type(exc).__name__,
                               "error": str(exc), "updated_at": now(), "scoring_status": "not_evaluated"}
                failure = {"state": states[key], "traceback": traceback.format_exc(),
                    "model_call": getattr(exc, "model_call", None),
                    "calls": {name: getattr(getattr(pipeline, name), "calls", []) for name in
                              ("knowledge_planner", "relation_planner", "evidence_reranker")}}
                save(checkpoints / f"{row['entity_id']}_failure.json", _safe_output(failure))
                print(f"[{now()}] failed {key}: {type(exc).__name__}: {exc}", flush=True)
            finally:
                cache.flush()
                clear_text_call_history(pipeline)
                export(root, config, manifest, states, "running")
        writer.write_summary()
        complete = all(states.get(row["entity_key"], {}).get("status") == "generated" for row in manifest)
        export(root, config, manifest, states, "generation_completed" if complete else "generation_completed_with_shortfalls")
        print((root / "progress.json").read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, default=3)
    parser.add_argument("--endpoint", default="http://127.0.0.1:12346/v1")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--worker", action="store_true")
    actions.add_argument("--launch", action="store_true")
    actions.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.job_dir.resolve()
    if args.worker:
        worker(root)
    elif args.launch:
        config, _ = check(root)
        with (root / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (root / "worker.log").open("a") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(root / "config_snapshots/completion_runner.py"),
                "--job-dir", str(root), "--worker"], cwd=config["project_root"], stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("PIPELINE_GPU", "1"), "PYTHONUNBUFFERED": "1",
                     "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "12", "MKL_NUM_THREADS": "12",
                     "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"})
        receipt = {"pid": process.pid, "launched_at": now(), "job_dir": str(root)}
        save(root / "launch.json", receipt)
        print(json.dumps(receipt), flush=True)
    elif args.check:
        config, manifest = check(root)
        print(json.dumps({"entities": len(manifest), "skip_stage4": config["skip_stage4"]}))
    else:
        sys.path.insert(0, str(PROJECT))
        prepare(root, args.candidate_budget, args.endpoint)


if __name__ == "__main__":
    main()
