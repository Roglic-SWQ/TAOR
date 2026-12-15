"""Generate FB15k-237 missing-image candidates; keep Stage 4 deferred."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "fb15_image_batch", Path(__file__).with_name("complete_mkgw_missing_images.py"))
batch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(batch)


def missing_manifest(dataset):
    from mmkgc.data.fb15k237 import FB15k237DataStore
    store = FB15k237DataStore(dataset, graph_split="train")
    keys, _ = batch.original_missing_image_scope(dataset, "all")
    actual = {store.entity_key(entity_id) for entity_id in store.entity_id_to_uri
              if not store.image_paths(entity_id)}
    if actual != set(keys):
        raise ValueError("Original missing-image list disagrees with current coverage")
    return [{"entity_key": store.entity_key(entity_id), "entity_id": entity_id,
             "label": store.entity_metadata(entity_id)["label"],
             "train_degree": len(store._adjacency.get(entity_id, [])),
             "has_original_text": bool(store.entity_metadata(entity_id)["description"].strip()),
             "reason": "no_source_image"}
            for entity_id in store.entity_id_to_uri if store.entity_key(entity_id) in actual]


def prepare(args):
    sys.path.insert(0, str(PROJECT))
    rows = missing_manifest(Path(args.dataset_dir).resolve())
    if len(rows) != args.expected_entities:
        raise ValueError(f"Expected {args.expected_entities} missing-image entities, got {len(rows)}")
    shared = argparse.Namespace(**vars(args))
    shared.dataset_type = "fb15k237"
    shared.image_scope = "all"
    shared.freeze_code = True
    shared.skip_stage4 = True
    shared.require_full_initial_budget = True
    shared.serial_entities = True
    shared.wait_for_run = None
    with tempfile.TemporaryDirectory(prefix="fb15-image-manifest-") as temporary:
        shared.entity_manifest = str(Path(temporary) / "manifest.json")
        batch.save(shared.entity_manifest, rows)
        root = batch.prepare(shared)
    snapshots = root / "config_snapshots"
    shutil.copy2(batch.__file__, snapshots / "complete_mkgw_missing_images.py")
    shutil.copy2(__file__, snapshots / "completion_runner.py")
    config = batch.load(root / "job_config.json")
    config["runtime_kwargs"]["stage1_identity_mode"] = "semantic"
    config["runtime_kwargs"]["knowledge_stage_timeout_seconds"] = 300
    config["runtime_kwargs"]["relevance_fact_budget"] = 64
    config["runtime_kwargs"]["keep_image_models_on_gpu"] = getattr(args, "keep_image_models_on_gpu", False)
    config.update(text_evidence_policy="original_long_descriptions_only; unscored_generated_texts_excluded",
                  scoring_status="not_evaluated")
    for path in (snapshots / "completion_runner.py", snapshots / "complete_mkgw_missing_images.py"):
        config["input_sha256"][str(path)] = batch.sha256(path)
    batch.save(root / "job_config.json", config)
    (root / "README.md").write_text(
        f"FB15k-237 缺图补全：{len(rows)} 个实体，每实体目标 {args.candidate_budget} 张候选。\n\n"
        "只读取训练图谱和原始长描述；未评分的生成描述不作为已验证事实输入。\n"
        "千问使用已有本机服务；Reranker 与 SDXL 共用 PIPELINE_GPU 并按阶段错峰驻留。\n"
        "Stage 4、最佳图选择和依赖评分的 Reflect 关闭，原始数据集不覆盖。\n"
        "entities/<实体目录名>/generated_images/ 保存候选 PNG、提示词、种子和调用记录。\n"
        "progress.json 为进度；completion_manifest.jsonl 为逐实体结果和路径；\n"
        "timing_report.html 为自动刷新的报告；launch.json 记录后台进程和日志。\n",
        encoding="utf-8")
    return root


def check(root, services=False):
    job = batch.Job(root)
    batch.verify_inputs(job.config)
    if (job.config.get("dataset_type") != "fb15k237" or job.config.get("skip_stage4") is not True
            or job.config["runtime_kwargs"].get("skip_stage4") is not True):
        raise ValueError("This entry point requires an FB15k-237 generation-only job")
    if services:
        batch.qwen_health(job.config["qwen_endpoint"])
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(PROJECT / "datasets/FB15k-237"))
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--candidate-budget", type=int, default=3)
    parser.add_argument("--expected-entities", type=int, default=244)
    parser.add_argument("--sdxl-seed", type=int, default=20261213)
    parser.add_argument("--qwen-endpoint", default="http://127.0.0.1:12346/v1")
    parser.add_argument("--reranker-device", default="cuda:0")
    parser.add_argument("--keep-image-models-on-gpu", action="store_true",
                        help="For new jobs, keep Reranker and SDXL on GPU between stages.")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--check-services", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.check:
        job = check(args.check, args.check_services)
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
        print(json.dumps({"job_dir": str(root), "expected_entities": args.expected_entities,
                          "expected_initial_images": args.expected_entities * args.candidate_budget,
                          "stage4_deferred": True}, ensure_ascii=False))
        if args.launch:
            batch.launch(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
