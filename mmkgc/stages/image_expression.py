"""One source-grounded image expression proposal, separate from factual repair."""
from __future__ import annotations

from copy import deepcopy
import math
import time

from mmkgc.observation import REPAIR_CONFIDENCE, repair_operations


EXPRESSION_POLICY = "grounded_expression_once_v2"


def expression_gaps(candidate):
    checks = {row["check_id"]: row for row in (candidate.get("observation") or {}).get("fact_checks", [])}
    return [row for row in candidate.get("judge_rubrics", {}).get("fact_expression_checks", [])
            if row.get("status") in {"not_expressed", "partially_expressed"}
            and checks.get(row["check_id"], {}).get("fact_id")
            and checks[row["check_id"]].get("evidence_refs")]


def add_expression_feedback(ranking, generation, feedback, planner):
    result = deepcopy(feedback)
    diagnostic = {"policy": EXPRESSION_POLICY, "status": "skipped", "max_candidates": 1, "max_targets": 1}
    result["expression_enhancement"] = diagnostic
    calls = []

    def skip(reason):
        diagnostic["skip_reason"] = reason
        return result, calls

    if result.get("candidate_feedback") or result.get("skipped_repairs"):
        return skip("strict_repair_precedence")
    if result.get("attempt", 1) != 1:
        return skip("expression_budget_exhausted")
    if any(row.get("source_candidate_id") or row.get("reflection_kind") == "expression"
           for row in generation.get("image_candidates", [])):
        return skip("expression_budget_exhausted")
    section = ranking.get("image_ranking", {})
    candidate = next((row for row in section.get("ranked_candidates", [])
                      if row["candidate_id"] == section.get("best_candidate_id")), None)
    if not candidate or candidate.get("hard_gate", {}).get("decision") != "pass":
        return skip("no_valid_selected_image")
    if candidate.get("source_candidate_id"):
        return skip("expression_budget_exhausted")
    if repair_operations(candidate.get("observation") or {}):
        return skip("strict_repair_precedence")
    if not expression_gaps(candidate):
        return skip("no_source_backed_expression_gap")
    original = next((row for row in generation.get("image_candidates", [])
                     if row["candidate_id"] == candidate["candidate_id"]), None)
    if not original or not original.get("positive_prompt"):
        return skip("original_prompt_unavailable")
    started = time.perf_counter()
    call = {"scorer": "gpt4omini_judge", "kind": "image_expression_plan",
            "candidate_id": candidate["candidate_id"], "raw_score": None, "normalized_score": None}
    try:
        if not callable(planner):
            raise RuntimeError("expression planner unavailable")
        review = planner({**deepcopy(original), **deepcopy(candidate)})
        call.update(status="observed", details=review, model_name=review.get("model_name"))
        plan = review.get("plan")
        if not plan:
            diagnostic["skip_reason"] = review.get("skip_reason") or "no_actionable_visual_detail"
        elif not _confident(plan):
            diagnostic["skip_reason"] = "uncertain_plan"
        else:
            gaps = {row["check_id"] for row in expression_gaps(candidate)}
            target = next((row for row in candidate["observation"]["fact_checks"]
                           if row["check_id"] == plan.get("check_id")), {})
            if (plan.get("check_id") not in gaps or plan.get("fact_id") != target.get("fact_id")
                    or plan.get("expected") != target.get("expected")
                    or not plan.get("evidence_refs")
                    or not set(plan["evidence_refs"]) <= set(target.get("evidence_refs", []))
                    or plan.get("before_status") not in {"missing", "partial"}
                    or not _confident(plan) or not plan.get("source_quote") or not plan.get("visual_detail")
                    or not plan.get("visual_edit")):
                raise ValueError("expression plan must bind one source-backed visual gap")
            diagnostic.update(status="planned", target=deepcopy(plan))
            task = {"candidate_id": candidate["candidate_id"], "source_candidate_id": candidate["candidate_id"],
                    "modality": "image", "reflection_kind": "expression", "expression_target": deepcopy(plan),
                    "previous_candidate": deepcopy(original), "previous_prompt": original["positive_prompt"],
                    "observation": deepcopy(candidate["observation"]), "repair_route": "edit_prompt",
                    "operations": [{"action": "improve_expression", **deepcopy(plan)}],
                    "repair_actions": [plan["visual_edit"]],
                    "preserve": ["target entity and source scope", "all already supported or expressed content"],
                    "hard_violations": [], "soft_violations": []}
            result.update(candidate_feedback=[task], repair_needed=True, reflection_kind="expression")
    except Exception as exc:
        diagnostic.update(skip_reason="expression_plan_failed", error_type=type(exc).__name__, error=str(exc))
        call.update(status="failed", details={"error_type": type(exc).__name__, "error": str(exc),
                                               **getattr(exc, "details", {})})
    call["latency_ms"] = round((time.perf_counter() - started) * 1000)
    calls.append(call)
    return result, calls


def review_expression_candidates(ranking, reviewer):
    calls, seen = [], set()
    section = ranking.get("image_ranking", {})
    for candidate in section.get("ranked_candidates", []) + section.get("rejected_candidates", []):
        if candidate.get("reflection_kind") != "expression" or candidate["candidate_id"] in seen:
            continue
        seen.add(candidate["candidate_id"])
        if candidate.get("hard_gate", {}).get("decision") != "pass":
            candidate["expression_review"] = {"skip_reason": "candidate_evaluation_failed"}
            continue
        started = time.perf_counter()
        call = {"scorer": "gpt4omini_judge", "kind": "image_expression_result",
                "candidate_id": candidate["candidate_id"], "raw_score": None, "normalized_score": None}
        try:
            if not callable(reviewer):
                raise RuntimeError("expression result reviewer unavailable")
            review = reviewer(candidate)
            candidate["expression_review"] = review
            call.update(status="observed", details=review, model_name=review.get("model_name"))
        except Exception as exc:
            candidate["expression_review"] = {"skip_reason": "expression_review_failed", "error": str(exc)}
            call.update(status="failed", details={"error_type": type(exc).__name__, "error": str(exc),
                                                   **getattr(exc, "details", {})})
        call["latency_ms"] = round((time.perf_counter() - started) * 1000)
        calls.append(call)
    return calls


def _confident(check):
    confidence = check.get("confidence")
    return type(confidence) in {int, float} and math.isfinite(confidence) and REPAIR_CONFIDENCE <= confidence <= 1


def review_image_reflection_candidates(original_ranking, revised_ranking, reviewer):
    """One paired review per generated image; missing/failed reviews never approve it."""
    originals = {r["candidate_id"]: r for r in original_ranking.get("image_ranking", {}).get("ranked_candidates", [])}
    calls, seen = [], set()
    for candidate in revised_ranking.get("image_ranking", {}).get("ranked_candidates", []):
        if not candidate.get("source_candidate_id") or candidate["candidate_id"] in seen:
            continue
        seen.add(candidate["candidate_id"])
        candidate["image_reflection_comparison_required"] = True
        original = originals.get(candidate["source_candidate_id"])
        if original is None or candidate.get("hard_gate", {}).get("decision") != "pass":
            candidate["image_reflection_review"] = {"skip_reason": "candidate_evaluation_failed"}
            continue
        started = time.perf_counter()
        call = {"scorer": "gpt4omini_judge", "kind": "image_reflection_comparison",
                "candidate_id": candidate["candidate_id"], "raw_score": None, "normalized_score": None}
        try:
            review = reviewer(original, candidate)
            candidate["image_reflection_review"] = review
            from mmkgc.ranking.image_reflection_review import comparison_for
            comparison = comparison_for(original, candidate)
            if comparison is None:
                raise ValueError("paired reflection review did not match the original and revised images")
            if candidate.get("reflection_kind") == "expression":
                goal = comparison["goals"][0]
                candidate["expression_review"] = {"check": {
                    "check_id": goal["issue_id"], "status": goal["after_status"] if goal["after_status"] in {"expressed", "missing"} else "uncertain",
                    "observed": goal["reason"], "evidence": goal["evidence_after"], "confidence": goal["confidence"],
                    "reason": goal["reason"]}, "model_name": review.get("model_name"), "review_scope": "paired_pixels"}
            call.update(status="observed", model_name=review.get("model_name"), details=review)
        except Exception as exc:
            candidate["image_reflection_review"] = {"skip_reason": "paired_review_failed", "error_type": type(exc).__name__, "error": str(exc),
                **getattr(exc, "details", {})}
            call.update(status="failed", details=candidate["image_reflection_review"])
        call["latency_ms"] = round((time.perf_counter() - started) * 1000)
        calls.append(call)
    return calls


def expression_acceptance(original, revised):
    """Require pixel-level target improvement without certifying the whole fact."""
    plan = revised.get("expression_target") or {}
    check = revised.get("expression_review", {}).get("check") or {}
    outcome = {"check_id": plan.get("check_id"), "before_status": plan.get("before_status"),
               "after_status": check.get("status", "uncertain"), "evidence": check.get("evidence", []),
               "status": "not_improved"}

    def reject(reason):
        outcome["reason"] = reason
        return {"eligible": False, "outcomes": [outcome], "skip_reason": reason}

    from mmkgc.image_text_edit import text_verification_failure
    if reason := text_verification_failure(revised):
        return reject(reason)

    from mmkgc.ranking.image_reflection_review import comparison_for, comparison_acceptance
    paired = comparison_for(original, revised)
    if revised.get("image_reflection_comparison_required") and paired is None:
        return reject("paired_review_unavailable")

    if revised.get("hard_gate", {}).get("decision") != "pass":
        return reject("candidate_evaluation_failed")
    before = {row["check_id"]: row for row in (original.get("observation") or {}).get("fact_checks", [])}
    after = {row["check_id"]: row for row in (revised.get("observation") or {}).get("fact_checks", [])}
    target = before.get(plan.get("check_id"), {})
    if not before or set(before) != set(after):
        return reject("fact_targets_changed")
    if (not target.get("fact_id") or target.get("fact_id") != plan.get("fact_id")
            or target.get("expected") != plan.get("expected")
            or not plan.get("evidence_refs")
            or not set(plan["evidence_refs"]) <= set(target.get("evidence_refs", []))):
        return reject("expression_target_changed")
    for cid, old in before.items():
        new = after[cid]
        if any(old.get(k) != new.get(k) for k in
               ("expected", "fact_id", "subject", "relation", "object", "direction", "requirement",
                "assertion_scope", "observation_scope", "image_observation")):
            return reject("fact_targets_changed")
        if set(old.get("evidence_refs", [])) != set(new.get("evidence_refs", [])):
            return reject("fact_sources_changed")
        if paired is None and old.get("status") == "supported" and _confident(old):
            if new.get("status") != "supported" or new.get("verification_mode") != "direct" or not _confident(new):
                return reject("verified_fact_lost")
    if any(row.get("status") == "contradicted" for row in after.values()) or repair_operations(revised.get("observation") or {}):
        return reject("confirmed_conflict")
    if paired is not None:
        eligible, reason = comparison_acceptance(original, revised)
        if not eligible:
            return reject(reason)
        goal = paired["goals"][0]
        outcome.update(status="improved", before_status=goal["before_status"], after_status=goal["after_status"],
                       evidence=goal["evidence_after"], reason=goal["reason"], acceptance_scope="visual_expression_only")
        return {"eligible": True, "outcomes": [outcome]}
    levels = {"not_expressed": 0, "partially_expressed": 1, "expressed": 2}
    prior = {row["check_id"]: row for row in original.get("judge_rubrics", {}).get("fact_expression_checks", [])}
    current = {row["check_id"]: row for row in revised.get("judge_rubrics", {}).get("fact_expression_checks", [])}
    if set(prior) != set(before) or set(current) != set(before):
        return reject("expression_checks_incomplete")
    for cid, old in prior.items():
        if old["status"] in {"expressed", "partially_expressed"}:
            if levels.get(current[cid]["status"], -1) < levels[old["status"]]:
                return reject("expressed_fact_lost")
    for dim in ("entity_semantics", "fact_expression_consistency", "visual_semantic_coverage", "visual_usability"):
        old = original.get("judge_rubrics", {}).get("rubric_scores", {}).get(dim, {}).get("score")
        new = revised.get("judge_rubrics", {}).get("rubric_scores", {}).get(dim, {}).get("score")
        if type(old) not in {int, float} or type(new) not in {int, float} or not math.isfinite(old) or not math.isfinite(new):
            return reject("dimension_scores_unavailable")
        if new < old:
            return reject("dimension_score_regressed")
    if (plan.get("check_id") not in {row["check_id"] for row in expression_gaps(original)}
            or plan.get("before_status") not in {"missing", "partial"}
            or check.get("check_id") != plan.get("check_id")
            or check.get("status") != "expressed" or not _confident(check)
            or not any(isinstance(e, str) and e.startswith("pixel:") and e[6:].strip() for e in check.get("evidence", []))):
        return reject("visual_target_improvement_unconfirmed")
    expressed = current.get(plan["check_id"], {})
    observations = {row["id"] for row in revised.get("judge_rubrics", {}).get("visual_observations", [])}
    if (expressed.get("status") not in {"expressed", "partially_expressed"}
            or not expressed.get("evidence_refs") or not set(expressed["evidence_refs"]) <= observations):
        return reject("visual_expression_evidence_missing")
    outcome.update(status="improved", reason=check.get("reason", "Source-backed visual goal is expressed."))
    return {"eligible": True, "outcomes": [outcome]}
