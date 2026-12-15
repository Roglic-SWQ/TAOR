"""Queue a fresh MKG-W image completion run and resume it from entity checkpoints.

The original missing-image list defines scope even when old synthetic images exist.
Only a best candidate that passed Stage 4 is exported; source data is read only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import csv
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import fcntl
import functools
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from urllib import request
from unittest.mock import patch
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
TERMINAL = {"completed", "generated", "partial", "generation_empty", "failed", "no_valid_image", "export_failed"}
STAGES = ("stage0", "stage1_knowledge", "stage1_reranker", "stage2", "stage3", "stage3_regeneration", "stage4")
_CURRENT_ENTITY = ContextVar("mmkgc_timed_entity", default=None)
STORAGE_POLICY = {
    "layout": "entity_stage_files_v1",
    "entity_directory": "entities/<entity_directory_name>",
    "save_stage_results": True,
    "save_generated_candidates": True,
    "save_model_calls": True,
    "copy_original_images": False,
}


class QwenServiceUnavailableError(RuntimeError):
    """The supervisor must recycle the local service before resuming (exit 75)."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def save(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def original_missing_image_scope(dataset, scope="test"):
    """Read an original all-entity list, or the historical MKG-W test scope."""
    if scope == "all":
        original = dataset / "image_alignment" / "missing_images.tsv"
        with original.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        # MKG-W stores the QID separately from its integer entity_id. MKG-Y
        # uses entity_name, while FB15k-237 uses its Freebase ID in entity_id.
        key_column = next((name for name in ("entity_name", "entity_qid", "entity_id")
                           if rows and name in rows[0]), "entity_id")
        keys = [row[key_column] for row in rows]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError("Original missing-image scope must be nonempty and unique")
        return keys, original
    if scope != "test":
        raise ValueError("image scope must be test or all")
    original = dataset / "test_missing_image_qids.json"
    if original.exists():
        keys = load(original)
        if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
            raise ValueError("Original missing-image scope must be a list of entity keys")
        return keys, original
    original = dataset / "image_alignment" / "qid2images.json"
    index = load(original)
    test_keys = {part.rstrip("/").rsplit("/", 1)[-1]
                 for line in (dataset / "test.txt").read_text().splitlines()
                 for part in line.split()[:3:2]}
    if not isinstance(index, dict) or not test_keys <= index.keys():
        raise ValueError("Original image alignment must cover every test entity")
    if any(not isinstance(index[key], list) for key in test_keys):
        raise ValueError("Original image alignment entries must be image lists")
    return sorted(key for key in test_keys if not index[key]), original


def process_identity(pid):
    """A PID plus its Linux start tick avoids waiting on a reused PID."""
    if not pid:
        return None
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] in {"Z", "X"} else fields[19]
    except (OSError, ValueError, IndexError):
        return None


def prerequisite_decision(progress, alive):
    if progress.get("status") in {"completed", "completed_with_failures"}:
        return "wait" if alive else "ready"
    if progress.get("status") in {"interrupted", "failed"}:
        return "blocked"
    return "wait" if alive else "blocked"


def fresh_missing_record(record):
    from mmkgc.data.contracts import build_modality_completion_policy

    existing = {**record.existing_modalities, "image": None, "image_summary": None}
    truth = {**record.ground_truth_modalities, "image": None}
    return replace(record, existing_modalities=existing, ground_truth_modalities=truth, image_paths=[],
                   modality_completion_policy=build_modality_completion_policy("image", existing, truth))


def export_best(entity_dir, destination):
    """Read persisted output, independently check the gate, and export atomically.

    Do not use top_5_candidate_ids: older compact writers populate it even when
    all candidates were rejected. No fallback to the first generated image.
    """
    from PIL import Image

    entity_dir, destination = Path(entity_dir), Path(destination)
    final = load(entity_dir / "final.json")
    ranking = load(entity_dir / "4_kg_aware_candidate_consistency_ranking.json")["data"]["image_ranking"]
    candidate_id = final.get("best_image_candidate_id")
    if not candidate_id:
        return None
    if not re.fullmatch(r"image_(?:safe_)?[0-9]+", candidate_id):
        raise ValueError("Unsafe best image candidate ID")
    if ranking.get("best_candidate_id") != candidate_id:
        raise ValueError("Final and Stage 4 best candidate IDs disagree")
    candidates = [item for item in ranking.get("ranked_candidates", []) if item.get("candidate_id") == candidate_id]
    if len(candidates) != 1 or candidates[0].get("gate", {}).get("decision") != "pass":
        raise ValueError("Best candidate did not pass Stage 4")
    image = entity_dir / "generated_images" / (candidate_id + ".png")
    with Image.open(image) as opened:
        if opened.format != "PNG":
            raise ValueError("Generated image must be a PNG")
        opened.verify()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(image, temp)
    temp.replace(destination)
    return {"best_candidate_id": candidate_id, "image_path": str(destination.resolve()),
            "image_sha256": sha256(destination), "source_image": str(image.resolve())}


def resumable_complete(row, job_dir):
    if row.get("status") != "completed":
        return False
    image = Path(row.get("image_path", "/nonexistent"))
    try:
        image.resolve().relative_to(Path(job_dir).resolve() / "completed_images")
        return image.is_file() and sha256(image) == row.get("image_sha256")
    except ValueError:
        return False


def resumable_generated(row, job_dir):
    if row.get("status") != "generated" or not row.get("generated_images"):
        return False
    try:
        for image in row["generated_images"]:
            path = Path(image["image_path"])
            path.resolve().relative_to(Path(job_dir).resolve())
            if not path.is_file() or sha256(path) != image["image_sha256"]:
                return False
        return True
    except (KeyError, OSError, ValueError):
        return False


def resumable_partial(row, job_dir):
    if row.get('status') != 'partial' or not row.get('generated_images'):
        return False
    if not 0 < row.get('generated_image_count', 0) < row.get('candidate_budget', 0):
        return False
    try:
        for image in row['generated_images']:
            path = Path(image['image_path'])
            path.resolve().relative_to(Path(job_dir).resolve())
            if not path.is_file() or sha256(path) != image['image_sha256']:
                return False
        return True
    except (KeyError, OSError, ValueError):
        return False


def initialize_stage_layout(job):
    """Expose the same entity/stage entry points as the reference 50-entity run."""
    from mmkgc.io.writer import _safe_output

    (job.root / "entities").mkdir(exist_ok=True)
    save(job.root / "config.json", _safe_output({
        **job.config.get("runtime_kwargs", {}),
        "dataset_dir": job.config.get("dataset_dir"),
        "graph_split": "train", "expected_entities": len(job.manifest),
        "entity_pipeline": job.config.get("entity_pipeline", False),
        "max_inflight_entities": 2 if job.config.get("entity_pipeline", False) else 1,
        "storage_policy": STORAGE_POLICY,
    }))


def publish_entity_directory(job, row, entity_dir):
    """Point the normalized entity directory to its current attempt without copying PNGs.

    Prior attempts stay intact when an interrupted or failed entity is retried.
    The link only targets generated artifacts within this same job directory.
    """
    from mmkgc.io.writer import _entity_dir_name

    key = _entity_dir_name(row["entity_key"])
    source = Path(entity_dir).resolve()
    source.relative_to(job.root)
    if not source.is_dir():
        raise FileNotFoundError(source)
    parent = job.root / "entities"
    parent.mkdir(exist_ok=True)
    parent.resolve().relative_to(job.root)
    destination = parent / key
    if destination.is_symlink():
        destination.resolve().relative_to(job.root)
    elif destination.exists():
        raise FileExistsError(f"Refusing to replace an existing entity directory: {destination}")
    temporary = parent / ("." + key + ".tmp")
    if temporary.is_symlink():
        temporary.unlink()
    elif temporary.exists():
        raise FileExistsError(temporary)
    temporary.symlink_to(os.path.relpath(source, parent), target_is_directory=True)
    temporary.replace(destination)
    row.update(artifact_dir=str(destination), attempt_artifact_dir=str(source))


class Job:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.config = load(self.root / "job_config.json")
        self.manifest = load(self.root / "entity_manifest.json")
        self.rows = {}
        for item in self.manifest:
            path = self.root / "checkpoints" / (item.get("checkpoint_key", item["entity_key"]) + ".json")
            self.rows[item["entity_key"]] = load(path) if path.exists() else {**item, "status": "pending", "stages": {}}
        self.state = load(self.root / "progress.json") if (self.root / "progress.json").exists() else {}
        self.state.update(expected_entities=len(self.manifest), run_dir=str(self.root),
                          candidate_budget=self.config.get("runtime_kwargs", {}).get("candidate_budget", 5),
                          entity_pipeline=bool(self.config.get("entity_pipeline", False)),
                          max_inflight_entities=2 if self.config.get("entity_pipeline", False) else 1)
        self.lock = threading.RLock()
        self.active = {}
        self.clock_started = None
        self.clock_base = self.state.get("active_wall_seconds", 0)

    def event(self, kind, **details):
        event = {"at": now(), "event": kind, **details}
        with self.lock:
            with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            print(json.dumps(event, ensure_ascii=False), flush=True)

    def checkpoint(self, row):
        with self.lock:
            self.rows[row["entity_key"]] = row
            save(self.root / "checkpoints" / (row.get("checkpoint_key", row["entity_key"]) + ".json"), row)

    def flush(self, reports=False):
        with self.lock:
            counts = Counter(row["status"] for row in self.rows.values())
            self.state.update(updated_at=now(), counts=dict(counts),
                              completed_entities=counts["completed"], failed_entities=counts["failed"],
                              no_valid_image_entities=counts["no_valid_image"], export_failed_entities=counts["export_failed"],
                              attempted_entities=sum(counts[key] for key in TERMINAL))
            self.state.update(generated_entities=counts["generated"], generation_empty_entities=counts["generation_empty"],
                              partial_entities=counts["partial"],
                              generated_image_count=sum(row.get("generated_image_count", 0) for row in self.rows.values()),
                              stage4_deferred=bool(self.config.get("skip_stage4", False)))
            if self.clock_started is not None:
                self.state["active_wall_seconds"] = round(self.clock_base + time.perf_counter() - self.clock_started, 3)
                attempts = self.state.get("timed_attempts_completed", 0)
                self.state["throughput_seconds_per_attempt"] = round(self.state["active_wall_seconds"] / attempts, 3) if attempts else None
            if self.config.get("entity_pipeline", False):
                active = [{"entity_key": row["entity_key"], "label": row.get("label"),
                           "stage": row.get("current_stage")} for row in self.active.values()]
                self.state.update(entity_pipeline=True, max_inflight_entities=2, active_entities=active)
                self.state["peak_inflight_entities"] = max(self.state.get("peak_inflight_entities", 0), len(active))
                if self.state.get("status") == "running":
                    live = [row for row in active if row["stage"] != "waiting_for_stage3"]
                    current = (live or active or [{}])[-1]
                    self.state.update(current_entity=current.get("entity_key"), current_stage=current.get("stage", "between_entities"))
            save(self.root / "progress.json", self.state)
            if not reports:
                return
            ordered = [self.rows[item["entity_key"]] for item in self.manifest]
            fields = ["entity_key", "label", "status", "candidate_budget", "seconds", "prepare_seconds", "queue_wait_seconds", "prefetch_seconds", *STAGES, "best_candidate_id", "image_path",
                      "artifact_dir", "failed_stage", "error_type", "error_message", "train_degree"]
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in ordered:
                flat = {key: row.get(key, "") for key in fields}
                flat.update({key: row.get("stages", {}).get(key, "") for key in STAGES})
                writer.writerow(flat)
            atomic_text(self.root / "entity_timing.csv", "\ufeff" + stream.getvalue())
            atomic_text(self.root / "completion_manifest.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered))
            save(self.root / "failures.json", [row for row in ordered if row["status"] in TERMINAL - {"completed", "generated", "partial"}])
            finals = [row["pipeline_final"] for row in ordered if isinstance(row.get("pipeline_final"), dict)]
            atomic_text(self.root / "results.jsonl", "".join(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n" for value in finals))
            save(self.root / "metrics_summary.json", {
                "processed_entities": len(finals), "failed_entities": counts["failed"],
                "avg_text_candidates": round(statistics.mean(value.get("counts", {}).get("text", 0) for value in finals), 6) if finals else 0.0,
                "avg_image_candidates": round(statistics.mean(value.get("counts", {}).get("image", 0) for value in finals), 6) if finals else 0.0,
                "completed_image_entities": counts["completed"], "no_valid_image_entities": counts["no_valid_image"],
                "generated_entities": counts["generated"], "generation_empty_entities": counts["generation_empty"],
                "partial_entities": counts["partial"],
                "generated_image_count": self.state["generated_image_count"], "stage4_deferred": self.state["stage4_deferred"],
                "export_failed_entities": counts["export_failed"],
                "stage_failure_counts": dict(Counter(row.get("failed_stage", "pipeline") for row in ordered if row["status"] == "failed")),
                "partial_image_shortfall": sum(row.get("initial_image_shortfall", 0) for row in ordered if row["status"] == "partial"),
                "failure_category_counts": dict(Counter(row.get("failure_category", "pipeline_failed")
                    for row in ordered if row["status"] == "failed")),
            })
            successful = [row["seconds"] for row in ordered if row["status"] == "completed" and "seconds" in row]
            mean = round(statistics.mean(successful), 3) if successful else None
            summary = [f"状态：{self.state.get('status')}；目标实体 {len(ordered)}。",
                       f"每实体候选图片预算：{self.state['candidate_budget']} 张；通过 Stage 4 后导出最佳图。",
                       f"有效图片已导出 {counts['completed']}；流程失败 {counts['failed']}；无入选图片 {counts['no_valid_image']}；导出失败 {counts['export_failed']}。",
                       f"当前：{self.state.get('current_entity')} / {self.state.get('current_stage')}。",
                       f"成功实体平均全流程耗时：{mean} 秒（含重试；首实体含本地模型加载）。",
                       "Stage 1 分别记录知识建模和 Reranker；Stage 3 重生成、Stage 4 多轮评分分别累计。",
                       "原始图片保持原样；旧合成图不作为本轮输入或真实参考图。仅使用 train.txt 的图谱邻居。",
                       "五阶段结果、候选图和调用日志在 entities/<实体目录名>/；各次尝试原件在 attempts/，通过实体入口查看无需复制图片。",
                       "不创建 original_images/ 或 original_images_manifest.json；历史生成图保留在源数据目录中。",
                       "每实体检查点在 checkpoints/；逐实体耗时 entity_timing.csv；最佳新图 completed_images/<实体目录名>/image.png。",
                       f"更新时间：{self.state['updated_at']}（UTC）。"]
            if self.config.get("entity_pipeline", False):
                summary.insert(5, "实体流水线：GPT 评分请求等待期间，主线程提前执行下一实体的 Stage 0–2；最多两个在途实体，本地 GPU 模型顺序执行。")
                summary.insert(6, "逐实体耗时可相互重叠，Stage 4 墙钟耗时包含预取下一实体；不能相加当作整批耗时。queue_wait_seconds 和 prefetch_seconds 分别记录排队与预取耗时。")
                summary.insert(7, f"实际运行墙钟：{self.state.get('active_wall_seconds', 0)} 秒；已计时处理次数：{self.state.get('timed_attempts_completed', 0)}；吞吐：{self.state.get('throughput_seconds_per_attempt')} 秒/处理次数（含失败，排除断点间停机）。")
            if self.config.get("skip_stage4", False):
                summary = [f"状态：{self.state.get('status')}；目标实体 {len(ordered)}。",
                    f"Stage 0–3 仅生成，每实体最多 {self.state['candidate_budget']} 次初始生成尝试；Stage 4 未执行。",
                    f"已生成实体 {counts['generated']}；候选图片 {self.state['generated_image_count']} 张；无候选实体 {counts['generation_empty']}；失败 {counts['failed']}。",
                    f"部分完成 {counts['partial']} 个实体，待补图片 {sum(row.get('initial_image_shortfall', 0) for row in self.rows.values() if row['status'] == 'partial')} 张。",
                    f"当前：{self.state.get('current_entity')} / {self.state.get('current_stage')}。",
                    "全部候选保存在 entities/<实体目录名>/generated_images/，对应的事实、提示词、种子和调用日志一并保留。",
                    "候选尚未评分，不指定最佳图；Stage 4 评分及基于评分的 Reflect 修复均留待后续执行。",
                    "图谱证据仅使用 train.txt；原始数据和历史任务保持原样。",
                    f"累计运行 {self.state.get('active_wall_seconds', 0)} 秒；更新时间：{self.state['updated_at']}（UTC）。"]
            if self.state.get("waiting_for"):
                summary.insert(1, "等待 50 实体测试结束：" + self.state["waiting_for"])
            if self.state.get("error_message"):
                summary.append("任务信息：" + self.state["error_message"])
            atomic_text(self.root / "timing_summary.zh.md", "\n\n".join(summary) + "\n")
            recent = [row for row in ordered if row["status"] != "pending"][-20:]
            cells = "".join("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in
                (row['entity_key'], row.get('label', ''), row['status'], row.get('seconds', ''), row.get('image_path', ''))) + "</tr>" for row in recent)
            page = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>{len(ordered)} 实体补全</title><body style="font:16px system-ui;margin:24px">'
            page += "".join("<p>" + html.escape(line) + "</p>" for line in summary)
            page += '<p><a href="entity_timing.csv">全部实体耗时 CSV</a> · <a href="completion_manifest.jsonl">完整结果索引</a></p><table border="1" cellpadding="6"><tr><th>实体</th><th>名称</th><th>状态</th><th>秒</th><th>新图</th></tr>' + cells + '</table></body></html>'
            atomic_text(self.root / "timing_report.html", page)


class StageTimer:
    def __init__(self, job, row=None):
        self.job, self.row = job, row
        self.stack = ExitStack()

    @contextmanager
    def entity(self, row):
        token = _CURRENT_ENTITY.set(row)
        try:
            yield
        finally:
            _CURRENT_ENTITY.reset(token)

    def observe(self, owner, method, stage):
        original = getattr(owner, method)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            row = self.row if self.row is not None else _CURRENT_ENTITY.get()
            if row is None:
                return original(*args, **kwargs)
            with self.job.lock:
                if self.row is None:
                    previous = row.get("current_stage")
                    row["current_stage"] = stage
                else:
                    previous = self.job.state.get("current_stage")
                    self.job.state["current_stage"] = stage
                self.job.flush()
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            except BaseException:
                row["failed_stage"] = stage
                raise
            finally:
                with self.job.lock:
                    row["stages"][stage] = round(row["stages"].get(stage, 0) + time.perf_counter() - started, 3)
                    if self.row is None:
                        row["current_stage"] = previous
                    else:
                        self.job.state["current_stage"] = previous
        self.stack.enter_context(patch.object(owner, method, measured))

    def __enter__(self):
        from mmkgc import pipeline as module
        from mmkgc.adapters.relation_planner import OpenAICompatibleRelationPlanner
        from mmkgc.ranking.engine import ModelFusionRankingEngine
        from mmkgc.stages.semantic import StrictJsonStagePlanner

        for owner, method, stage in (
            (module, "coarse_relation_filtering", "stage0"),
            (StrictJsonStagePlanner, "refine_coarse", "stage0"),
            (StrictJsonStagePlanner, "build_knowledge", "stage1_knowledge"),
            (module, "score_knowledge_evidence", "stage1_reranker"),
            (module, "rerank_knowledge_relevance", "stage1_reranker"),
            (OpenAICompatibleRelationPlanner, "plan", "stage2"),
            (module, "relation_alternation_generation", "stage3"),
            (module, "safer_relation_alternation_generation", "stage3_regeneration"),
            (ModelFusionRankingEngine, "rank", "stage4"),
        ):
            self.observe(owner, method, stage)
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


def clear_call_history(pipeline):
    # prepare() owns a copy of each entity's logs; retaining raw responses for
    # 4580 entities in planner.calls would cause unbounded RAM growth.
    for name in ("semantic_planner", "knowledge_planner", "evidence_reranker", "relation_planner"):
        calls = getattr(getattr(pipeline, name, None), "calls", None)
        if isinstance(calls, list):
            calls.clear()


def begin_entity(job, item, index):
    previous = job.rows[item["entity_key"]]
    row = {**item, "status": "running", "stages": {}, "started_at": now(),
           "candidate_budget": job.state["candidate_budget"], "attempt": int(previous.get("attempt", 0)) + 1,
           "current_stage": "preparing"}
    if previous.get("status") == "partial" and previous.get("generated_images"):
        row.update(initial_image_count=previous.get("initial_image_count", len(previous["generated_images"])),
                   generated_image_count=previous.get("generated_image_count", len(previous["generated_images"])),
                   initial_image_shortfall=previous.get("initial_image_shortfall"),
                   generated_images=deepcopy(previous["generated_images"]),
                   partial_source_artifact_dir=previous.get("partial_source_artifact_dir", previous.get("artifact_dir")))
    job.state.update(current_entity=row["entity_key"], current_stage="entity")
    if job.config.get("entity_pipeline", False):
        job.active[row["entity_key"]] = row
    job.checkpoint(row)
    job.flush()
    job.event("ENTITY_START", entity_key=row["entity_key"], index=index)
    return {"row": row, "item": item, "started": time.perf_counter(), "phase": "pipeline"}


def persist_entity_result(job, writer, entry, result):
    from mmkgc.io.writer import _entity_dir_name, _safe_output, _transport_ready

    row, record = entry["row"], entry["record"]
    key = row["entity_key"]
    entry["phase"] = "persist"
    writer.write_entity(result)
    directory_name = _entity_dir_name(key)
    entity_dir = writer.entities_dir / directory_name
    row["pipeline_final"] = _safe_output(result.get("final", {}))
    save(entity_dir / "entity_description.json", {"entity_key": key, "entity_id": record.entity_id,
         "label": record.label, "description": record.description})
    atomic_text(entity_dir / "entity_description.txt", record.label + "\n\n" + record.description + "\n")
    publish_entity_directory(job, row, entity_dir)
    artifacts = _transport_ready(result.get("generated_image_artifacts", []))
    initial_count = sum(bool(item.get("image_bytes")) and bool(re.fullmatch(r"image_[0-9]+", item["candidate_id"]))
                        for item in artifacts)
    row.update(initial_image_count=initial_count,
               generated_image_count=sum(bool(item.get("image_bytes")) for item in artifacts),
               initial_image_shortfall=max(0, row["candidate_budget"] - initial_count))
    if job.config.get("skip_stage4", False):
        if not result.get("final", {}).get("stage4_deferred"):
            raise ValueError("Generation-only task received a result without deferred Stage 4")
        candidates = []
        for artifact in _transport_ready(result.get("generated_image_artifacts", [])):
            if not artifact.get("image_bytes"):
                continue
            candidate_id = artifact["candidate_id"]
            path = entity_dir / "generated_images" / (candidate_id + ".png")
            if not path.is_file():
                raise ValueError("Generated candidate artifact is missing")
            candidates.append({"candidate_id": candidate_id, "image_path": str(path.resolve()),
                               "image_sha256": sha256(path)})
        row.update(status="generated" if initial_count == row["candidate_budget"] else
                       "partial" if candidates else "generation_empty", stage4_deferred=True,
                   generated_image_count=len(candidates), generated_images=candidates)
        row.pop("partial_source_artifact_dir", None)
        save(entity_dir / "generation_checkpoint.json", {"entity_key": key, "stage4_deferred": True,
             "generated_images": candidates, "generation_status": row["status"]})
        if row["status"] == "partial":
            save(entity_dir / "partial_checkpoint.json", {"entity_key": key,
                "candidate_budget": row["candidate_budget"], "generated_images": candidates,
                "shortfall": row["candidate_budget"] - len(candidates),
                "resume_policy": "accepted_reviewed_prompt_seed_variants_v1"})
        return
    if job.config.get("require_full_initial_budget", False) and initial_count != row["candidate_budget"]:
        row.update(status="failed", failed_stage="stage3", error_type="ImageGenerationShortfall",
                   error_message=f"Expected {row['candidate_budget']} initial images, got {initial_count}; artifacts preserved")
        save(entity_dir / "failure.json", {name: row.get(name) for name in
             ("entity_key", "status", "failed_stage", "error_type", "error_message")})
        return
    ranking = result.get("kg_aware_candidate_consistency_ranking", {})
    if ranking.get("ranking_status") == "evaluation_failed":
        row.update(status="failed", failed_stage="stage4", error_type="RankingEvaluationError",
                   error_message="Required image judgment could not be validated; generated candidates preserved")
        save(entity_dir / "failure.json", {key: row.get(key) for key in
             ("entity_key", "status", "failed_stage", "error_type", "error_message")})
        return
    entry["phase"] = "export"
    exported = export_best(entity_dir, job.root / "completed_images" / directory_name / "image.png")
    row.update(status="completed" if exported else "no_valid_image")
    if exported:
        row.update(exported)
        save(job.root / "completed_images" / directory_name / "metadata.json", {**exported, "entity_key": key,
             "label": entry["item"].get("label"), "artifact_dir": row["artifact_dir"],
             "candidate_budget": row["candidate_budget"], "ground_truth_used": False})


def resume_partial_entity(job, pipeline, writer, entry, previous):
    """Fill only absent PNG slots from a previously reviewed prompt and new SDXL seeds."""
    from copy import deepcopy
    from dataclasses import replace
    from mmkgc.adapters.image_generation_review import require_reviews
    from mmkgc.io.resume import load_saved_image_run

    row, record = entry["row"], entry["record"]
    row["current_stage"] = "stage3_partial_recovery"
    source_dir = Path(previous.get("partial_source_artifact_dir") or previous["artifact_dir"]).resolve(strict=True)
    prepared, saved = load_saved_image_run(source_dir, record, row["candidate_budget"])
    stage = deepcopy(saved["relation_alternation_generation"])
    artifacts = list(saved["generated_image_artifacts"])
    by_id = {artifact.candidate_id: artifact for artifact in artifacts}
    candidates = {item["candidate_id"]: item for item in stage.get("image_candidates", [])}
    desired = [f"image_{index:03d}" for index in range(1, row["candidate_budget"] + 1)]
    missing = [candidate_id for candidate_id in desired if candidate_id not in by_id]
    if not missing:
        raise ValueError("Partial checkpoint has no missing candidate slots")

    source = None
    for candidate_id in desired:
        artifact = by_id.get(candidate_id)
        if artifact is None:
            continue
        metadata = artifact.metadata
        try:
            require_reviews(metadata.get("semantic_reviews", []), metadata.get("focus_plan", {}),
                            metadata.get("image_description", ""), metadata["positive_prompt"])
        except Exception:
            continue
        source = artifact
        break
    if source is None:
        raise ValueError("No persisted candidate has a passing review bound to its saved prompt")
    image_generator = getattr(pipeline, "image_generator", None)
    if image_generator is None or not callable(getattr(image_generator, "generate", None)):
        raise ValueError("Current pipeline does not expose the SDXL image generator for partial recovery")

    source_meta = deepcopy(source.metadata)
    variants = []
    for offset, candidate_id in enumerate(missing, 1):
        candidate_artifact = image_generator.generate(record.entity_key, candidate_id,
            source_meta["positive_prompt"], source_meta.get("negative_prompt", ""))
        metadata = {**deepcopy(candidate_artifact.metadata), **deepcopy(source_meta),
            "candidate_id": candidate_id, "image_candidate_kind": "seed_variant",
            "prompt_source_candidate_id": source.candidate_id,
            "seed_variant_index": int(source_meta.get("seed_variant_index", 0)) + offset,
            "seed_variant_reason": "partial_checkpoint_recovery",
            "partial_recovery": {"source_job": str(job.root),
                "source_attempt_artifact_dir": str(source_dir),
                "source_candidate_id": source.candidate_id}}
        metadata["seed"] = candidate_artifact.metadata.get("seed")
        metadata["elapsed_ms"] = candidate_artifact.metadata.get("elapsed_ms")
        metadata["generator"] = candidate_artifact.metadata.get("generator", metadata.get("generator"))
        model_call = {**deepcopy(candidate_artifact.model_call),
            "image_candidate_kind": "seed_variant", "prompt_source_candidate_id": source.candidate_id,
            "seed_variant_index": metadata["seed_variant_index"],
            "seed_variant_reason": metadata["seed_variant_reason"]}
        artifact = replace(candidate_artifact, metadata=metadata, model_call=model_call)
        artifacts.append(artifact)
        template = deepcopy(candidates[source.candidate_id])
        template.update(candidate_id=candidate_id,
            image_candidate_kind="seed_variant", prompt_source_candidate_id=source.candidate_id,
            seed_variant_index=metadata["seed_variant_index"],
            generated_content={"type": "image", "value": source_meta["positive_prompt"],
                "status": "generated", "image_artifact_id": f"{record.entity_key}:{candidate_id}"},
            positive_prompt=source_meta["positive_prompt"], metadata=deepcopy(metadata))
        candidates[candidate_id] = template
        variants.append({"candidate_id": candidate_id, "source_candidate_id": source.candidate_id,
                         "seed": metadata["seed"], "image_sha256": hashlib.sha256(artifact.image_bytes).hexdigest()})

    stage["image_candidates"] = [candidates[key] for key in desired]
    search = stage.get("image_prompt_search", {})
    previous_failures = deepcopy(search.get("semantic_failures", []))
    search.update(status="generated", generated_image_count=len(artifacts), shortfall=0,
                  prompt_shortfall=max(0, row["candidate_budget"] - int(search.get("unique_prompt_count", 0))),
                  seed_variant_count=int(search.get("seed_variant_count", 0)) + len(variants),
                  partial_recovery={"source_attempt": previous.get("attempt"),
                                    "source_artifact_dir": str(source_dir), "variants": variants,
                                    "resolved_candidate_ids": [item["candidate_id"] for item in variants]})
    if previous_failures:
        search["resolved_semantic_failures"] = previous_failures
    stage["image_prompt_search"] = search
    result = pipeline.finish(prepared, generation_result={
        "relation_alternation_generation": stage,
        "generated_image_artifacts": artifacts,
        "model_calls": list(saved.get("model_calls", [])) + [artifact.model_call for artifact in artifacts[-len(variants):]],
    })
    persist_entity_result(job, writer, entry, result)


def record_entity_failure(job, writer, entry, exc):
    from mmkgc.io.writer import _entity_dir_name, _safe_output

    row = entry["row"]
    key = row["entity_key"]
    call = getattr(exc, "model_call", {})
    if not isinstance(call, dict):
        call = {}
    calls = getattr(exc, 'model_calls', [])
    if not isinstance(calls, list):
        calls = []
    preserve_partial = bool(row.get("partial_source_artifact_dir") and row.get("generated_images"))
    error_type = type(exc).__name__
    failure_category = call.get("failure_category")
    if not failure_category:
        if error_type in {"HTTPError", "TimeoutError", "ReadTimeout", "ConnectTimeout", "ConnectionError"}:
            failure_category = "runtime_failed"
        elif error_type == "ImageGenerationShortfall":
            failure_category = "generation_shortfall"
        else:
            failure_category = "pipeline_failed"
    row.update(status=("partial" if preserve_partial else
                       "export_failed" if entry["phase"] == "export" else "failed"),
               error_type=error_type, failure_category=failure_category, error_message=_safe_output(str(exc)),
               failed_stage=call.get("stage") or row.get("failed_stage") or entry["phase"])
    if call or calls or getattr(exc, "diagnostic_events", None):
        save(job.root / "failure_details" / f"{row.get('checkpoint_key', key)}_attempt{row['attempt']}.json",
             _safe_output({"model_call": call, 'model_calls': calls,
                           "diagnostic_events": getattr(exc, "diagnostic_events", [])}))
    entity_dir = writer.entities_dir / _entity_dir_name(key)
    entity_dir.mkdir(parents=True, exist_ok=True)
    if calls:
        atomic_text(entity_dir / 'model_calls.jsonl', ''.join(
            json.dumps(_safe_output(item), ensure_ascii=False) + '\n' for item in calls))
    save(entity_dir / "failure.json", {name: row.get(name) for name in
         ("entity_key", "label", "candidate_budget", "status", "failure_category", "failed_stage", "error_type", "error_message", "attempt")})
    publish_entity_directory(job, row, entity_dir)
    writer.record_failure(entity=entry["item"], error=exc, stage=row["failed_stage"])


def finish_entity(job, writer, entry):
    if entry.get("finalized"):
        return
    entry["finalized"] = True
    row = entry["row"]
    row.update(seconds=round(time.perf_counter() - entry["started"], 3), finished_at=now())
    if job.clock_started is not None and row["status"] in TERMINAL:
        job.state["timed_attempts_completed"] = job.state.get("timed_attempts_completed", 0) + 1
    job.active.pop(row["entity_key"], None)
    job.checkpoint(row)
    job.state.update(current_entity=None, current_stage="between_entities")
    job.flush(reports=True)
    writer.write_summary()
    job.event("ENTITY_DONE", entity_key=row["entity_key"], status=row["status"], seconds=row["seconds"])


def pending_entities(job, retry_failed):
    for index, item in enumerate(job.manifest, 1):
        previous = job.rows[item["entity_key"]]
        if job.config.get("skip_stage4", False) and resumable_generated(previous, job.root):
            continue
        if job.config.get("skip_stage4", False) and resumable_partial(previous, job.root) and not retry_failed:
            continue
        if resumable_complete(previous, job.root):
            continue
        if (previous["status"] in TERMINAL - {"completed", "generated"} and job.config.get("max_entity_attempts")
                and int(previous.get("attempt", 0)) >= job.config["max_entity_attempts"]):
            continue
        if previous["status"] in TERMINAL - {"completed", "generated"} and not retry_failed:
            continue
        yield index, item


def run_entities(job, pipeline, store, writer, retry_failed=False):
    if job.config.get("entity_pipeline", False) and not job.config.get("skip_stage4", False):
        return run_entities_pipelined(job, pipeline, store, writer, retry_failed)
    for index, item in pending_entities(job, retry_failed):
        previous = dict(job.rows[item["entity_key"]])
        entry = begin_entity(job, item, index)
        try:
            record = fresh_missing_record(store.build_record(item["entity_id"], "image"))
            if record.entity_key != item["entity_key"]:
                raise ValueError("Manifest entity ID and key disagree")
            entry["record"] = record
            with StageTimer(job, entry["row"]):
                if job.config.get("skip_stage4", False) and resumable_partial(previous, job.root):
                    resume_partial_entity(job, pipeline, writer, entry, previous)
                else:
                    result = pipeline.run(record, "image")
                    persist_entity_result(job, writer, entry, result)
                    result = None
        except Exception as exc:
            record_entity_failure(job, writer, entry, exc)
        except BaseException:
            entry["row"]["status"] = "interrupted"
            raise
        finally:
            finish_entity(job, writer, entry)
            clear_call_history(pipeline)
        if entry["row"]["status"] == "failed":
            if (job.config.get("restart_service_on_timeout", False)
                    and entry["row"].get("error_type") in {"TimeoutError", "ReadTimeout", "ConnectTimeout"}):
                job.event("SERVICE_RECOVERY_REQUESTED", entity_key=entry["row"]["entity_key"], reason="entity_request_timeout")
                raise QwenServiceUnavailableError("Entity request timed out; recycle Qwen to clear outstanding requests")
            try:
                qwen_health(job.config["qwen_endpoint"])
            except Exception as exc:
                job.event("SERVICE_RECOVERY_REQUESTED", entity_key=entry["row"]["entity_key"], reason="health_check_failed",
                          error_type=type(exc).__name__)
                raise QwenServiceUnavailableError("Qwen health check failed; resume after service restart") from exc


def run_entities_pipelined(job, pipeline, store, writer, retry_failed=False):
    """Prepare at most one next entity while only remote GPT calls run on workers.

    All planner, Reranker, SDXL, CLIP, BLIP, writer and checkpoint calls stay on
    this caller thread. Prepared model-call records are owned by their entity.
    """
    if not all(callable(getattr(pipeline, name, None)) for name in ("prepare", "finish")):
        raise TypeError("Entity pipelining requires separate prepare and finish methods")
    source = iter(pending_entities(job, retry_failed))
    pending = None
    current = None
    fatal_error = None
    exhausted = False
    engine = pipeline.ranking_engine
    original_callback = engine.judge_wait_callback
    job.state.update(entity_pipeline=True, max_inflight_entities=2)

    with StageTimer(job) as observer:
        def prepare_next():
            nonlocal fatal_error, exhausted
            try:
                index, item = next(source)
            except StopIteration:
                exhausted = True
                return None
            entry = begin_entity(job, item, index)
            try:
                record = fresh_missing_record(store.build_record(item["entity_id"], "image"))
                if record.entity_key != item["entity_key"]:
                    raise ValueError("Manifest entity ID and key disagree")
                entry["record"] = record
                with observer.entity(entry["row"]):
                    entry["prepared"] = pipeline.prepare(record, "image")
                entry["ready"] = time.perf_counter()
                entry["row"].update(prepare_seconds=round(entry["ready"] - entry["started"], 3),
                                    prepared_at=now(), current_stage="waiting_for_stage3")
                job.checkpoint(entry["row"])
                job.flush()
                return entry
            except Exception as exc:
                record_entity_failure(job, writer, entry, exc)
                finish_entity(job, writer, entry)
                try:
                    qwen_health(job.config["qwen_endpoint"])
                except Exception as health_error:
                    fatal_error = health_error
            except BaseException:
                entry["row"]["status"] = "interrupted"
                finish_entity(job, writer, entry)
                raise
            finally:
                clear_call_history(pipeline)
            return None

        def prefetch():
            nonlocal pending
            if pending is not None or fatal_error is not None or current is None:
                return
            started = time.perf_counter()
            pending = prepare_next()
            row = current["row"]
            row["prefetch_seconds"] = round(row.get("prefetch_seconds", 0) + time.perf_counter() - started, 3)
            job.event("ENTITY_PREFETCH", entity_key=row["entity_key"],
                      next_entity=pending["row"]["entity_key"] if pending else None,
                      seconds=row["prefetch_seconds"])

        engine.judge_wait_callback = prefetch
        try:
            while True:
                if fatal_error is not None:
                    raise fatal_error
                if pending is not None:
                    current, pending = pending, None
                else:
                    current = prepare_next()
                    if current is None:
                        if fatal_error is not None:
                            raise fatal_error
                        if exhausted:
                            break
                        continue
                row = current["row"]
                row.update(queue_wait_seconds=round(time.perf_counter() - current["ready"], 3),
                           current_stage="generating_and_ranking")
                try:
                    with observer.entity(row):
                        result = pipeline.finish(current["prepared"])
                    persist_entity_result(job, writer, current, result)
                    result = None
                except Exception as exc:
                    record_entity_failure(job, writer, current, exc)
                except BaseException:
                    row["status"] = "interrupted"
                    raise
                finally:
                    finish_entity(job, writer, current)
                    if current["row"]["status"] == "failed":
                        try:
                            qwen_health(job.config["qwen_endpoint"])
                        except Exception as exc:
                            fatal_error = exc
                    current = None
        finally:
            engine.judge_wait_callback = original_callback
            if pending is not None and not pending.get("finalized"):
                pending["row"]["status"] = "interrupted"
                finish_entity(job, writer, pending)


def verify_inputs(config):
    for name, expected in config["input_sha256"].items():
        if sha256(name) != expected:
            raise RuntimeError(f"Queued input changed: {name}")


def qwen_health(endpoint):
    body = {"model": "Qwen/Qwen2-VL-7B-Instruct", "messages": [{"role": "user", "content": "Reply OK."}],
            "temperature": 0, "max_tokens": 4}
    req = request.Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    with request.urlopen(req, timeout=30) as response:
        result = json.loads(response.read())
    if not result.get("choices") or not result["choices"][0].get("message", {}).get("content"):
        raise RuntimeError("Qwen health request returned no content")


def wait_for_test(job):
    prerequisite = job.config.get("prerequisite")
    if not prerequisite:
        return True
    job.state.update(status="queued", waiting_for=prerequisite["run_dir"], current_stage="waiting_for_test50")
    job.flush(reports=True)
    last_progress = None
    while True:
        progress = load(Path(prerequisite["run_dir"]) / "timing_progress.json")
        identity = process_identity(prerequisite["pid"])
        alive = identity is not None and identity == prerequisite["process_identity"]
        decision = prerequisite_decision(progress, alive)
        view = {key: progress.get(key) for key in ("status", "completed_entities", "failed_entities", "current_entity", "current_stage")}
        job.state["prerequisite_progress"] = view
        job.flush()
        if view != last_progress:
            job.event("PREREQUISITE_PROGRESS", **view)
            last_progress = view
        if decision == "ready":
            job.state.pop("waiting_for", None)
            job.event("PREREQUISITE_FINISHED", run_dir=prerequisite["run_dir"])
            return True
        if decision == "blocked":
            job.state.update(status="blocked", error_message="50-entity prerequisite stopped without a normal completion; full batch remains unstarted.")
            job.flush(reports=True)
            return False
        time.sleep(20)


def worker(root, retry_failed=False):
    job = Job(root)
    with (job.root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another worker owns this job", file=sys.stderr)
            return 2
        job.state.update(pid=os.getpid(), worker_started_at=now())
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        stop = threading.Event()
        def heartbeat():
            while not stop.wait(20):
                try:
                    job.flush()
                except Exception as exc:
                    print(f"Progress update failed: {type(exc).__name__}", flush=True)
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            if not wait_for_test(job):
                return 2
            verify_inputs(job.config)
            qwen_health(job.config["qwen_endpoint"])
            # All GPU/model imports and initialization happen AFTER test50 exits.
            project = Path(job.config["project_root"])
            sys.path.insert(0, str(project))
            os.chdir(project)
            from mmkgc.data import MKGWDataStore, build_dataset_store
            from mmkgc.defaults import build_default_mainline_runtime
            from mmkgc.io import RunWriter
            initialize_stage_layout(job)
            job.clock_started = time.perf_counter()
            job.state.update(status="initializing", current_stage="initialization", pipeline_started_at=now())
            job.state.pop("error_message", None)
            job.state.pop("error_type", None)
            job.flush(reports=True)
            store = (build_dataset_store(job.config["dataset_type"], job.config["dataset_dir"], graph_split="train")
                     if job.config.get("dataset_type") else MKGWDataStore(job.config["dataset_dir"], graph_split="train"))
            if job.config.get("record_text_overrides"):
                overrides = load(job.config["record_text_overrides"])
                for key, item in overrides.items():
                    if key not in job.rows or store.entity_key(item["entity_id"]) != key:
                        raise ValueError("Text override entity is outside the retry manifest")
                    store.entity_info[key] = {**store.entity_info[key], "description": item["text"]}
                    store.entity_texts.pop(key, None)
            # Frozen code lives below code_snapshot/, while resources and the
            # Stage 4 config live under the original project. Resolve the
            # ranker's contained paths against that resource root explicitly.
            if job.config.get("code_frozen", False):
                kwargs = dict(job.config["runtime_kwargs"])
                defer_ranking = kwargs.pop("skip_stage4", False)
                runtime = build_default_mainline_runtime(**kwargs, skip_stage4=True)
                if not defer_ranking:
                    from mmkgc.ranking.factory import build_model_fusion_engine
                    runtime.pipeline.ranking_engine = build_model_fusion_engine(
                        job.config["source_project_root"], kwargs["stage4_config"])
                    runtime.pipeline.skip_stage4 = False
            else:
                runtime = build_default_mainline_runtime(**job.config["runtime_kwargs"])
            attempts = job.root / "attempts"
            attempts.mkdir(exist_ok=True)
            number = max([int(path.name.split("_")[-1]) for path in attempts.glob("attempt_*") if path.is_dir()] or [0]) + 1
            writer = RunWriter(attempts, f"attempt_{number:04d}", {"job": str(job.root), **job.config["runtime_kwargs"]})
            job.state.update(status="running", current_stage="between_entities", attempt_dir=str(writer.run_dir))
            job.flush(reports=True)
            job.event("FULL_BATCH_START", expected_entities=len(job.manifest), attempt=number)
            run_entities(job, runtime.pipeline, store, writer, retry_failed)
            success = "generated" if job.config.get("skip_stage4", False) else "completed"
            statuses = {row["status"] for row in job.rows.values()}
            if statuses == {success}:
                final_status = success
            elif job.config.get("skip_stage4", False) and statuses <= {"generated", "partial"}:
                final_status = "generated_with_partials"
            else:
                final_status = success + "_with_failures"
            job.state.update(status=final_status, finished_at=now())
            return 0
        except BaseException as exc:
            recovering = isinstance(exc, QwenServiceUnavailableError)
            job.state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "recovering" if recovering else "failed",
                             error_type=type(exc).__name__, error_message=str(exc))
            job.event("WORKER_STOPPED", error_type=type(exc).__name__)
            if not isinstance(exc, KeyboardInterrupt):
                import traceback
                traceback.print_exc()
            return 75 if recovering else 1
        finally:
            stop.set()
            thread.join(timeout=1)
            job.flush(reports=True)


def prepare(args):
    import yaml
    sys.path.insert(0, str(PROJECT))
    from mmkgc.data import MKGWDataStore, build_dataset_store
    from mmkgc.io.writer import _entity_dir_name

    if type(args.candidate_budget) is not int or args.candidate_budget <= 0:
        raise ValueError("candidate_budget must be a positive integer")
    dataset, manifest = Path(args.dataset_dir).resolve(), Path(args.entity_manifest).resolve()
    rows = load(manifest)
    image_scope = getattr(args, "image_scope", "test")
    original, scope_source = original_missing_image_scope(dataset, image_scope)
    targets = getattr(args, "target_entity_keys", None)
    if targets is not None:
        if (image_scope != "all" or not isinstance(targets, list) or not targets
                or any(not isinstance(key, str) for key in targets)
                or len(targets) != len(set(targets)) or not set(targets) <= set(original)):
            raise ValueError("Explicit targets must be a unique subset of original all-entity missing scope")
    expected_keys = targets if targets is not None else original
    keys = [row["entity_key"] for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected_keys) or len(keys) != args.expected_entities:
        raise ValueError("Manifest must match the complete original missing-image list without duplicates")
    dataset_type = getattr(args, "dataset_type", None)
    if dataset_type == "fb15k237":
        if any(not isinstance(key, str) or not re.fullmatch(r"/m/[A-Za-z0-9_]+", key) for key in keys):
            raise ValueError("Invalid Freebase entity key in manifest")
        for row in rows:
            row["checkpoint_key"] = _entity_dir_name(row["entity_key"])
    elif any(not isinstance(key, str) or not key or key in {".", ".."}
             or "/" in key or "\\" in key for key in keys):
        raise ValueError("Invalid entity key in manifest")
    if image_scope == "test" and any(not re.fullmatch(r"Q[0-9]+", key) for key in keys):
        raise ValueError("Invalid entity key in manifest")
    if len({_entity_dir_name(key) for key in keys}) != len(keys):
        raise ValueError("Entity keys collide after output directory normalization")
    store = (build_dataset_store(dataset_type, dataset, graph_split="train") if dataset_type
             else MKGWDataStore(dataset, graph_split="train"))
    if image_scope == "test":
        test_keys = {part.rsplit("/", 1)[-1] for line in (dataset / "test.txt").read_text().splitlines()
                     for part in line.split()[:3:2]}
        if not set(keys) <= test_keys:
            raise ValueError("Target entities must all occur in test.txt")
    for row in rows:
        if store.entity_key(row["entity_id"]) != row["entity_key"]:
            raise ValueError("Entity mapping and manifest disagree")
    if image_scope == "all":
        missing_keys = {store.entity_key(entity_id) for entity_id in store.entity_id_to_uri
                        if not store.image_paths(entity_id)}
        if set(original) != missing_keys:
            raise ValueError("Original missing-image list and current dataset image coverage disagree")
    root = Path(args.job_dir).resolve()
    root.relative_to((PROJECT / "outputs").resolve())
    root.mkdir(parents=True, exist_ok=False)
    snapshots = root / "config_snapshots"
    snapshots.mkdir()
    save(root / "entity_manifest.json", rows)
    scope_filename = "original_missing_image_keys.json" if image_scope == "all" else "original_test_missing_image_qids.json"
    save(snapshots / scope_filename, original)
    model_configs = ["qwen7b-mainline.yaml", "qwen7b-stage1.yaml", "qwen7b-stage2.yaml"]
    if not getattr(args, "skip_stage4", False):
        model_configs.append("openai-gpt4o-mini-judge.yaml")
    for name in model_configs:
        shutil.copyfile(PROJECT / "configs" / name, snapshots / name)
    endpoint = getattr(args, "qwen_endpoint", "http://127.0.0.1:12345/v1")
    for name in ("qwen7b-mainline.yaml", "qwen7b-stage1.yaml", "qwen7b-stage2.yaml"):
        config = yaml.safe_load((snapshots / name).read_text())
        config["lmm"]["base_url"] = endpoint
        (snapshots / name).write_text(yaml.safe_dump(config, sort_keys=False))
    if not getattr(args, "skip_stage4", False):
        stage4 = yaml.safe_load((PROJECT / "configs/stage4-model-fusion-gpu1-visible.yaml").read_text())
        if image_scope == "all":
            for name in ("sentence_bert", "bertscore"):
                stage4[name].update(enabled=False, required=False)
        stage4["gpt4omini_judge"]["model_config"] = str(snapshots / "openai-gpt4o-mini-judge.yaml")
        (snapshots / "stage4-model-fusion-gpu1-visible.yaml").write_text(yaml.safe_dump(stage4, sort_keys=False))
    runner = snapshots / "completion_runner.py"
    shutil.copyfile(Path(__file__), runner)
    kwargs = dict(missing_mode="image", candidate_budget=args.candidate_budget, stage1_reranker_model_dir=str(PROJECT / "Qwen3-Reranker-4B"),
                  stage1_reranker_device=getattr(args, "reranker_device", "cuda:0"), stage1_reranker_max_length=8192,
                  stage1_model_config=str(snapshots / "qwen7b-stage1.yaml"), stage2_model_config=str(snapshots / "qwen7b-stage2.yaml"),
                  model_config=str(snapshots / "qwen7b-mainline.yaml"), model_call_timeout_seconds=120,
                  dataset_root=str(dataset),
                  sdxl_model_dir=str(PROJECT / "SDXL/stable-diffusion-xl-base-1.0"), sdxl_width=1024, sdxl_height=1024,
                  sdxl_steps=20, sdxl_seed=getattr(args, "sdxl_seed", 20261012), sdxl_guidance_scale=7.5, sdxl_device="cuda:0")
    if getattr(args, "skip_stage4", False):
        kwargs["skip_stage4"] = True
    else:
        kwargs["stage4_config"] = str(snapshots / "stage4-model-fusion-gpu1-visible.yaml")
    prerequisite = None
    if args.wait_for_run:
        progress = load(Path(args.wait_for_run) / "timing_progress.json")
        prerequisite = {"run_dir": str(Path(args.wait_for_run).resolve()), "pid": progress.get("pid"),
                        "process_identity": process_identity(progress.get("pid"))}
    # Judge templates are runtime package resources, not Python modules.
    sources = sorted(path for path in (PROJECT / "mmkgc").rglob("*")
                     if path.is_file() and path.suffix in {".py", ".txt"}
                     and "__pycache__" not in path.parts)
    with zipfile.ZipFile(root / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(source, source.relative_to(PROJECT))
    runtime_project = PROJECT
    if getattr(args, "freeze_code", False):
        runtime_project = root / "code_snapshot"
        runtime_project.mkdir()
        with zipfile.ZipFile(root / "source_snapshot.zip") as archive:
            archive.extractall(runtime_project)
        for name in ("Qwen", "Qwen3-Reranker-4B", "SDXL", "CLIP", "blip-itm-large-coco", "Sentence-BERT", "models", ".env"):
            source = PROJECT / name
            if source.exists():
                (runtime_project / name).symlink_to(source, target_is_directory=source.is_dir())
        (runtime_project / "configs").symlink_to(snapshots, target_is_directory=True)
        sources = [runtime_project / source.relative_to(PROJECT) for source in sources]
    inputs = sources + [scope_source, root / "entity_manifest.json", root / "source_snapshot.zip"] + list(snapshots.iterdir()) + [dataset / name for name in
        ("entity2id.txt", "relation2id.txt", "train.txt", "valid.txt", "test.txt", "entity_info.json", "entity_texts.tsv", "test_missing_image_qids.json", "relation_info.json") if (dataset / name).exists()]
    inputs.extend(path for path in (dataset / "image_alignment" / name for name in
                  ("qid2images.json", "entity2images.json", "entity_id2images.json")) if path.exists())
    if dataset_type == "fb15k237":
        inputs.extend(dataset / name for name in ("entities.txt", "relations.txt", "train.tsv", "dev.tsv", "test.tsv",
                      "entity2text.txt", "entity2textlong.txt", "relation2text.txt"))
    config = {"created_at": now(), "project_root": str(runtime_project), "source_project_root": str(PROJECT),
              "code_frozen": runtime_project != PROJECT, "missing_image_scope_source": str(scope_source),
              "dataset_dir": str(dataset), "prerequisite": prerequisite,
              "scope": "all_original_missing_images" if image_scope == "all" else "regenerate_original_missing_image_list",
              "expected_entities": len(rows), "expected_initial_images": len(rows) * args.candidate_budget,
              "candidate_budget": args.candidate_budget,
              "require_full_initial_budget": getattr(args, "require_full_initial_budget", False),
              "entity_pipeline": not getattr(args, "serial_entities", False) and not getattr(args, "skip_stage4", False),
              "skip_stage4": getattr(args, "skip_stage4", False),
              "storage_policy": STORAGE_POLICY,
              "source_images_untouched": True, "old_synthetic_images_used_as_ground_truth": False,
              "graph_split": "train", "zero_train_degree_entities": sum(row.get("train_degree") == 0 for row in rows),
              "runtime_kwargs": kwargs, "qwen_endpoint": endpoint,
              "input_sha256": {str(path): sha256(path) for path in inputs}}
    if dataset_type:
        config["dataset_type"] = dataset_type
    if targets is not None:
        config.update(scope="selected_original_missing_images", target_entity_keys=keys,
                      original_missing_entity_count=len(original))
    save(root / "job_config.json", config)
    job = Job(root)
    initialize_stage_layout(job)
    job.state.update(status="prepared", current_entity=None, current_stage="prepared")
    job.flush(reports=True)
    return root


def launch(root, retry_failed=False):
    job = Job(root)
    with (job.root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This job already has a running worker") from None
    log = Path(job.config.get("source_project_root", job.config["project_root"])) / "outputs" / "_logs" / (job.root.name + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("PIPELINE_GPU", "1"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false"}
    command = [sys.executable, "-u", str(job.root / "config_snapshots/completion_runner.py"), "--worker", str(job.root)]
    if retry_failed:
        command.append("--retry-failed")
    with log.open("a") as stream:
        process = subprocess.Popen(command,
                                   cwd=job.config["project_root"], env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {"pid": process.pid, "run_dir": str(job.root), "log": str(log), "queued_after": job.config["prerequisite"],
               "progress": str(job.root / "progress.json"), "report": str(job.root / "timing_report.html")}
    save(job.root / "launch.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(PROJECT / "datasets/MKG-W bak"))
    parser.add_argument("--entity-manifest", default=str(PROJECT / "configs/mkgw-test-original-missing-images-4580.json"))
    parser.add_argument("--expected-entities", type=int, default=4580)
    parser.add_argument("--candidate-budget", type=int, default=3, help="Candidate images per entity (default: 3)")
    parser.add_argument("--serial-entities", action="store_true", help="For a new job, disable next-entity preparation during GPT waits")
    parser.add_argument("--freeze-code", action="store_true", help="Execute this job from a frozen copy of the current Python source")
    parser.add_argument("--skip-stage4", action="store_true", help="Generate and checkpoint all candidates without scoring or Reflect")
    parser.add_argument("--job-dir")
    parser.add_argument("--wait-for-run")
    parser.add_argument("--launch", action="store_true", help="Start a detached worker for a new job, or resume with --worker")
    parser.add_argument("--worker", type=Path, help="Run/resume a prepared job in the foreground")
    parser.add_argument("--retry-failed", action="store_true", help="With --worker, also retry terminal failures and rejected entities")
    args = parser.parse_args()
    if args.worker:
        if args.launch:
            launch(args.worker, retry_failed=args.retry_failed)
            return 0
        return worker(args.worker, args.retry_failed)
    if not args.job_dir:
        parser.error("--job-dir is required when preparing a new job")
    root = prepare(args)
    if args.launch:
        launch(root)
    else:
        print(json.dumps({"prepared_job": str(root)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
