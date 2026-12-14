"""Complete all 519 originally image-missing MKG-Y entities.

Run Stage 0-4 by default, or only Stage 0-3 with --skip-stage4.
All initial images, facts, prompts and model calls are saved for resuming.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys


PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "mkgy_image_batch", Path(__file__).with_name("complete_mkgw_missing_images.py"))
batch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(batch)


def missing_manifest(dataset):
    """Read the full-dataset original scope; never restrict it to test.txt."""
    keys, source = batch.original_missing_image_scope(dataset, "all")
    mapping = {key: int(raw_id) for line in (dataset / "entity2id.txt").read_text(encoding="utf-8").splitlines()
               if line.strip() for key, raw_id in [line.split()]}
    degree = {key: 0 for key in keys}
    for line in (dataset / "train.txt").read_text(encoding="utf-8").splitlines():
        for key in line.split()[:3:2]:
            if key in degree:
                degree[key] += 1
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    manifest = []
    for row in rows:
        key = row["entity_name"]
        if mapping.get(key) != int(row["entity_id"]):
            raise ValueError("Missing-image list and entity2id disagree: " + key)
        manifest.append({"entity_key": key, "entity_id": mapping[key], "label": row["label"],
                         "train_degree": degree[key], "reason": row["reason"]})
    return sorted(manifest, key=lambda row: row["entity_id"])


def completed_text_overrides(dataset, completed, rows):
    """Reuse only individually judged text completions with identical graph IDs/splits."""
    completed = Path(completed).resolve()
    for name in ("entity2id.txt", "relation2id.txt", "train.txt", "valid.txt", "test.txt"):
        if batch.sha256(dataset / name) != batch.sha256(completed / name):
            raise ValueError("Completed-text dataset changes graph or entity IDs: " + name)
    original = batch.load(dataset / "entity_info.json")
    info = batch.load(completed / "entity_info.json")
    manifest = completed / "completion_metadata/generated_text_manifest.jsonl"
    records = {row["entity_key"]: row for row in map(json.loads, manifest.read_text(encoding="utf-8").splitlines())}
    result = {}
    for item in rows:
        key = item["entity_key"]
        before = original[key].get("description", "")
        after = info[key].get("description", "")
        if before == after or not after.strip():
            continue
        if before.strip() and "disambiguation" not in before.casefold():
            raise ValueError("Refusing to replace usable original text: " + key)
        record = records[key]
        if (record["entity_id"] != item["entity_id"] or record["text"] != after
                or record["text_sha256"] != hashlib.sha256(after.encode("utf-8")).hexdigest()):
            raise ValueError("Completed text differs from its selected provenance: " + key)
        evidence = batch.load(completed / record["evidence_file"])["selected_judgment"]
        if evidence.get("gate", {}).get("decision") != "pass" or evidence.get("repair_eligible") is False:
            raise ValueError("Completed text has not passed judgment: " + key)
        result[key] = {"entity_id": item["entity_id"], "text": after,
                       "selected_text": record, "selected_judgment": evidence}
    return result


def prepare(args):
    dataset = Path(args.dataset_dir).resolve()
    rows = missing_manifest(dataset)
    selected_keys = None
    if getattr(args, "entity_keys", None):
        selected_keys = batch.load(Path(args.entity_keys).resolve())
        if (not isinstance(selected_keys, list) or not selected_keys
                or any(not isinstance(key, str) for key in selected_keys)
                or len(selected_keys) != len(set(selected_keys))
                or not set(selected_keys) <= {row["entity_key"] for row in rows}):
            raise ValueError("entity-keys must be a unique nonempty subset of originally missing entities")
        rows = [row for row in rows if row["entity_key"] in selected_keys]
    if len(rows) != args.expected_entities:
        raise ValueError(f"Expected {args.expected_entities} missing entities, found {len(rows)}")
    completed = getattr(args, "completed_text_dataset", None)
    overrides = completed_text_overrides(dataset, completed, rows) if completed else {}
    root = Path(args.job_dir).resolve()
    root.relative_to((PROJECT / "outputs").resolve())
    if root.exists():
        raise FileExistsError(f"Job directory exists; use --worker to resume: {root}")
    # The shared preparer validates coverage, key collisions and entity IDs
    # before creating the actual output directory.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="mkgy-image-manifest-") as temporary:
        manifest = Path(temporary) / "manifest.json"
        batch.save(manifest, rows)
        shared = argparse.Namespace(**vars(args))
        shared.entity_manifest = str(manifest)
        shared.target_entity_keys = selected_keys
        shared.image_scope = "all"
        shared.freeze_code = True
        shared.skip_stage4 = getattr(args, "skip_stage4", False)
        shared.require_full_initial_budget = True
        shared.wait_for_run = None
        root = batch.prepare(shared)
    snapshots = root / "config_snapshots"
    # Keep both the entry point and shared backend; the worker is independent
    # of subsequent edits to this repository's Python code.
    shutil.copy2(Path(batch.__file__), snapshots / "complete_mkgw_missing_images.py")
    shutil.copy2(__file__, snapshots / "completion_runner.py")
    config = batch.load(root / "job_config.json")
    if overrides:
        path = snapshots / "record_text_overrides.json"
        batch.save(path, overrides)
        config["record_text_overrides"] = str(path)
        config["completed_text_source_dataset"] = str(Path(completed).resolve())
        config["input_sha256"][str(path)] = batch.sha256(path)
    for path in (snapshots / "completion_runner.py", snapshots / "complete_mkgw_missing_images.py"):
        config["input_sha256"][str(path)] = batch.sha256(path)
    batch.save(root / "job_config.json", config)
    return root


def check(root, services=False, *, require_generation_only=False):
    job = batch.Job(root)
    batch.verify_inputs(job.config)
    skip_stage4 = job.config.get("skip_stage4", False)
    runtime_skip = job.config["runtime_kwargs"].get("skip_stage4", False)
    if type(skip_stage4) is not bool or type(runtime_skip) is not bool or skip_stage4 != runtime_skip:
        raise ValueError("Saved job and runtime disagree about skipping Stage 4")
    if require_generation_only and not skip_stage4:
        raise ValueError("This job includes Stage 4; create a new Stage 0-3 job with run_mkgy_image_generation.sh")
    if services:
        sys.path.insert(0, str(job.root / "code_snapshot"))
        from mmkgc.defaults import load_runtime_environment
        from mmkgc.adapters.qwen import load_qwen_config
        from urllib import request

        project = Path(job.config["source_project_root"])
        load_runtime_environment(project)
        models = [("Qwen", job.config["runtime_kwargs"]["model_config"])]
        if not skip_stage4:
            from mmkgc.ranking.profiles import load_stage4_profile, preflight_stage4_profile
            profile = load_stage4_profile(job.config["runtime_kwargs"]["stage4_config"], project_root=project)
            failures = preflight_stage4_profile(profile, project_root=project)
            if failures:
                raise RuntimeError("; ".join(failures))
            models.append(("Judge", profile.gpt4omini_judge.model_config))
        for label, path in models:
            model = load_qwen_config(path)
            body = json.dumps({"model": model.model_name, "messages": [{"role": "user", "content": "Reply OK."}],
                               "max_tokens": 8, "temperature": 0}).encode()
            req = request.Request(model.base_url.rstrip("/") + "/chat/completions", data=body,
                                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + model.api_key})
            try:
                with request.urlopen(req, timeout=30) as response:
                    payload = json.load(response)
                if not payload.get("choices", [{}])[0].get("message", {}).get("content"):
                    raise ValueError("empty response")
            except Exception as exc:
                raise RuntimeError(f"{label} service unavailable ({type(exc).__name__}); check Qwen service / .env, then --resume") from None
            print(f"{label} service ready: {model.model_name}", flush=True)
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(PROJECT / "datasets/MKG-Y"))
    parser.add_argument("--expected-entities", type=int, default=519)
    parser.add_argument("--entity-keys", type=Path, help="JSON array of originally missing entity keys to retry")
    parser.add_argument("--completed-text-dataset", type=Path, help="Reuse judged completed text with identical graph splits")
    parser.add_argument("--candidate-budget", type=int, default=3)
    parser.add_argument("--sdxl-seed", type=int, default=20261012)
    parser.add_argument("--job-dir")
    parser.add_argument("--worker", type=Path, help="Run/resume a prepared job")
    parser.add_argument("--launch", action="store_true", help="Start a detached worker")
    parser.add_argument("--check", type=Path, help="Check a prepared job without generating")
    parser.add_argument("--check-services", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--serial-entities", action="store_true")
    parser.add_argument("--skip-stage4", action="store_true", help="Only Stage 0-3: generate images without scoring, selecting or Reflect")
    args = parser.parse_args(argv)
    if args.check:
        job = check(args.check, args.check_services, require_generation_only=args.skip_stage4)
        print(json.dumps({"job_dir": str(job.root), "entities": len(job.manifest),
                          "candidate_budget": job.config["candidate_budget"],
                          "stage4_enabled": not job.config.get("skip_stage4", False)}, ensure_ascii=False))
        return 0
    if args.worker:
        check(args.worker, require_generation_only=args.skip_stage4)
        if args.launch:
            batch.launch(args.worker, args.retry_failed)
            return 0
        return batch.worker(args.worker, args.retry_failed)
    if not args.job_dir:
        parser.error("--job-dir is required for a new job")
    root = prepare(args)
    print(json.dumps({"prepared_job": str(root), "entities": args.expected_entities,
                      "candidate_budget": args.candidate_budget,
                      "expected_initial_images": args.expected_entities * args.candidate_budget}, ensure_ascii=False))
    if args.launch:
        check(root, services=True)
        batch.launch(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
