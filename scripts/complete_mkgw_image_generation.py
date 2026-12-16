"""Prepare and resume generation-only jobs for all MKG-W missing-image entities."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "mkgw_image_batch", Path(__file__).with_name("complete_mkgw_missing_images.py"))
batch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(batch)


def missing_manifest(dataset):
    from mmkgc.data import MKGWDataStore

    keys, source = batch.original_missing_image_scope(dataset, "all")
    if any(not re.fullmatch(r"Q[0-9]+", key) for key in keys):
        raise ValueError("MKG-W missing-image list must use entity_qid, not integer entity_id")
    store = MKGWDataStore(dataset, graph_split="train")
    mapping = {store.entity_key(entity_id): entity_id for entity_id in store.entity_id_to_uri}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    manifest = []
    for key, row in zip(keys, rows):
        if key not in mapping or mapping[key] != int(row["entity_id"]):
            raise ValueError("Missing-image list and entity2id disagree: " + key)
        entity_id = mapping[key]
        manifest.append({"entity_key": key, "entity_id": entity_id,
                         "label": store.entity_metadata(entity_id)["label"],
                         "train_degree": len(store._adjacency.get(entity_id, [])),
                         "has_original_text": bool(store.entity_metadata(entity_id)["description"].strip()),
                         "text_source_selection": store.text_source_selection.get(key, {"selected_source": "entity_info.json"}),
                         "reason": row["reason"]})
    return sorted(manifest, key=lambda row: row["entity_id"])


def select_manifest(rows, path):
    """Resolve portable target lists against the current dataset, preserving order."""
    selected = batch.load(path)
    if not isinstance(selected, list) or not selected:
        raise ValueError("Entity manifest must be a nonempty list")
    canonical = {row["entity_key"]: row for row in rows}
    seen, result = set(), []
    for row in selected:
        if not isinstance(row, dict):
            raise ValueError("Entity manifest rows must be objects")
        key = row.get("entity_key")
        if not isinstance(key, str) or key not in canonical or key in seen:
            raise ValueError("Entity manifest must be a unique subset of original missing-image entities")
        if type(row.get("entity_id")) is not int or row["entity_id"] != canonical[key]["entity_id"]:
            raise ValueError("Entity mapping and manifest disagree: " + key)
        seen.add(key)
        result.append(canonical[key])
    return result


def prepare(args):
    sys.path.insert(0, str(PROJECT))
    rows = missing_manifest(Path(args.dataset_dir).resolve())
    target_manifest = getattr(args, "entity_manifest", None)
    if target_manifest:
        rows = select_manifest(rows, target_manifest)
    if args.expected_entities is not None and len(rows) != args.expected_entities:
        raise ValueError(f"Expected {args.expected_entities} missing entities, found {len(rows)}")
    shared = argparse.Namespace(**vars(args))
    shared.expected_entities = len(rows)
    shared.dataset_type = "mkgw"
    shared.image_scope = "all"
    shared.freeze_code = True
    shared.skip_stage4 = True
    shared.require_full_initial_budget = True
    shared.serial_entities = True
    shared.wait_for_run = None
    if target_manifest:
        shared.target_entity_keys = [row["entity_key"] for row in rows]
    with tempfile.TemporaryDirectory(prefix="mkgw-image-manifest-") as temporary:
        shared.entity_manifest = str(Path(temporary) / "manifest.json")
        batch.save(shared.entity_manifest, rows)
        root = batch.prepare(shared)
    snapshots = root / "config_snapshots"
    shutil.copy2(batch.__file__, snapshots / "complete_mkgw_missing_images.py")
    shutil.copy2(__file__, snapshots / "completion_runner.py")
    config = batch.load(root / "job_config.json")
    config["generation_entrypoint"] = "mkgw_stage03"
    if target_manifest:
        copied_manifest = snapshots / "source_entity_manifest.json"
        shutil.copy2(target_manifest, copied_manifest)
        config["source_entity_manifest"] = str(copied_manifest)
        config["input_sha256"][str(copied_manifest)] = batch.sha256(copied_manifest)
    config["runtime_kwargs"].update(
        stage1_identity_mode="semantic", knowledge_stage_timeout_seconds=300,
        keep_image_models_on_gpu=args.keep_image_models_on_gpu)
    for path in (snapshots / "completion_runner.py", snapshots / "complete_mkgw_missing_images.py"):
        config["input_sha256"][str(path)] = batch.sha256(path)
    batch.save(root / "job_config.json", config)
    (root / "README.md").write_text(
        f"MKG-W {'指定名单' if target_manifest else '全量缺图'}生成：{len(rows)} 个实体，每实体目标 {args.candidate_budget} 张候选。\n\n"
        "千问使用已有 GPU 0 服务；补全进程通过 CUDA_VISIBLE_DEVICES 使用 GPU 1。\n"
        f"Qwen3-Reranker 和 SDXL 显存策略：{'常驻 GPU' if args.keep_image_models_on_gpu else '按阶段切换'}；进程内均为 cuda:0。\n"
        "仅运行 Stage 0–3，候选未评分；图谱证据仅用 train.txt，原始数据不覆盖。\n"
        "entities/<QID>/generated_images/ 保存 PNG 和参数；progress.json 为实时进度。\n"
        "completion_manifest.jsonl 保存实体结果；launch.json 记录后台 PID 和日志。\n",
        encoding="utf-8")
    return root


def check(root, services=False, entity_manifest=None, expected_entities=None):
    job = batch.Job(root)
    if (job.config.get("generation_entrypoint") != "mkgw_stage03"
            or job.config.get("skip_stage4") is not True
            or job.config["runtime_kwargs"].get("skip_stage4") is not True):
        raise ValueError("This entry point requires an MKG-W generation-only job")
    batch.verify_inputs(job.config)
    if expected_entities is not None and len(job.manifest) != expected_entities:
        raise ValueError("Saved job entity count differs from this launcher")
    if entity_manifest:
        requested = batch.load(entity_manifest)
        if not isinstance(requested, list) or any(not isinstance(row, dict) for row in requested):
            raise ValueError("Entity manifest must be a list of objects")
        pairs = lambda rows: [(row.get("entity_key"), row.get("entity_id")) for row in rows]
        if pairs(requested) != pairs(job.manifest):
            raise ValueError("Saved job manifest differs from this launcher; use its own job directory")
    if services:
        batch.qwen_health(job.config["qwen_endpoint"])
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(PROJECT / "datasets/MKG-W"))
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--entity-manifest", type=Path, help="Portable subset of the original missing-image entities")
    parser.add_argument("--candidate-budget", type=int, default=3)
    parser.add_argument("--expected-entities", type=int, help="Optional assertion for the selected missing-image count")
    parser.add_argument("--sdxl-seed", type=int, default=20261215)
    parser.add_argument("--qwen-endpoint", default="http://127.0.0.1:12345/v1")
    parser.add_argument("--keep-image-models-on-gpu", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep Reranker and SDXL on GPU between stages (default); fall back on CUDA OOM")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--check-services", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.check:
        job = check(args.check, args.check_services, args.entity_manifest, args.expected_entities)
        print(json.dumps({"job_dir": str(job.root), "entities": len(job.manifest),
                          "stage4_deferred": True}, ensure_ascii=False))
    elif args.worker:
        check(args.worker)
        if args.launch:
            batch.launch(args.worker, retry_failed=args.retry_failed)
        else:
            return batch.worker(args.worker, args.retry_failed)
    else:
        if args.job_dir is None:
            parser.error("--job-dir is required for a new job")
        root = prepare(args)
        print(json.dumps({"prepared_job": str(root)}, ensure_ascii=False))
        if args.launch:
            batch.launch(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
