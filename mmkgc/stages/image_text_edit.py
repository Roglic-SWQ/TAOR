"""Route text reflection through sourced layout, rendering, and recognition."""
from __future__ import annotations

from copy import deepcopy
import time

from mmkgc.image_text_edit import text_verification_failure
from mmkgc.ranking.image_text_edit import text_edit_requested


def add_text_edit_feedback(feedback, planner):
    result, calls, tasks = deepcopy(feedback), [], []
    skipped = result.setdefault("skipped_repairs", [])
    for task in result.get("candidate_feedback", []):
        if task.get("modality") != "image" or task.get("image_text_edit") or not text_edit_requested(task):
            tasks.append(task)
            continue
        started = time.perf_counter()
        call = {"scorer": "gpt4omini_judge", "kind": "image_text_layout", "candidate_id": task["candidate_id"],
                "raw_score": None, "normalized_score": None}
        try:
            if not callable(planner):
                raise RuntimeError("text edit planner unavailable")
            review = planner(task)
            call.update(status="observed", model_name=review.get("model_name"), details=review)
            if review.get("plan"):
                from mmkgc.image_text_edit import validate_text_plan
                plan = validate_text_plan(review["plan"])
                if plan["source_candidate_id"] != task["candidate_id"]:
                    raise ValueError("text layout candidate mismatch")
                task.update(image_text_edit=plan, repair_route="render_text")
                tasks.append(task)
            else:
                task.update(skip_reason=review.get("skip_reason") or "text_layout_uncertain")
                skipped.append(task)
        except Exception as exc:
            task.update(skip_reason="text_layout_failed", error_type=type(exc).__name__, error=str(exc))
            skipped.append(task)
            call.update(status="failed", details={"error_type": type(exc).__name__, "error": str(exc),
                                                 **getattr(exc, "details", {})})
        call["latency_ms"] = round((time.perf_counter() - started) * 1000)
        calls.append(call)
    result.update(candidate_feedback=tasks, repair_needed=bool(tasks))
    return result, calls


def verify_text_edit_candidates(payload, verifier):
    """Mutate generated candidates with recognition results BEFORE Stage 4 scoring."""
    calls = []
    for candidate in payload.get("image_candidates", []):
        if not candidate.get("image_text_edit"):
            continue
        started = time.perf_counter()
        call = {"scorer": "gpt4omini_judge", "kind": "image_text_transcription",
                "candidate_id": candidate["candidate_id"], "raw_score": None, "normalized_score": None}
        try:
            if not callable(verifier):
                raise RuntimeError("text recognition unavailable")
            audit = verifier(candidate)
            candidate["image_text_verification"] = deepcopy(audit)
            call.update(status="observed", model_name=audit.get("model_name"), details=audit)
        except Exception as exc:
            candidate["image_text_verification"] = {"status": "failed", "error_type": type(exc).__name__,
                "error": str(exc), **getattr(exc, "details", {})}
            call.update(status="failed", details=candidate["image_text_verification"])
        failure = text_verification_failure(candidate)
        if failure:
            candidate.setdefault("metadata", {})["text_edit_skip_reason"] = failure
        call["latency_ms"] = round((time.perf_counter() - started) * 1000)
        calls.append(call)
    return calls


def text_verified_scoring_payload(generation):
    """Keep failed candidates in generation records; score only verified text edits."""
    payload = deepcopy(generation)
    payload["image_candidates"] = [row for row in payload.get("image_candidates", [])
                                    if not text_verification_failure(row)]
    return payload
