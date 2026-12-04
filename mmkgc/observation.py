"""Candidate-local factual observations and evidence-bound repair operations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
import re
from typing import Any


OBSERVATION_VERSION = "fact_observation_v1"
REPAIR_CONFIDENCE = 0.8
REFLECTION_POLICY = "targeted_reflection_v2"
TEXT_REFLECTION_POLICY = "targeted_text_reflection_v5"
CHECK_STATUSES = ("supported", "contradicted", "missing", "unverifiable", "uncertain")
VERIFICATION_MODES = ("direct", "appearance_only", "unverifiable")


def validate_repair_targets(value: Any) -> list[dict[str, Any]]:
    """Carry original rejected assertions into a repaired candidate's review."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("repair_targets must be an array")
    result, seen = [], set()
    for item in value:
        if not isinstance(item, Mapping) or set(item) != {"issue_id", "claim", "evidence_refs"}:
            raise ValueError("repair target requires issue_id, claim, evidence_refs")
        issue_id = _text(item["issue_id"], "issue_id")
        if issue_id in seen:
            raise ValueError("duplicate repair issue_id")
        seen.add(issue_id)
        result.append({"issue_id": issue_id, "claim": _text(item["claim"], "claim"),
                       "evidence_refs": _strings(item["evidence_refs"], "evidence_refs")})
    return result


def removal_targets(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return validate_repair_targets([{"issue_id": ("scope:" + item["check_id"] if item["action"] == "correct_scope" else item["claim_id"]),
        "claim": item.get("quote") or item["observed"],
        "evidence_refs": item.get("evidence_refs") or [entry[len("context:"):].strip() for entry in item["evidence"]
                          if entry.startswith("context:")]} for item in operations if item["action"] in {"remove", "correct_scope"}])


def bind_repair_checks(raw: Any, targets: Any, modality: str) -> list[dict[str, Any]]:
    targets = validate_repair_targets(targets)
    if not isinstance(raw, list):
        raise ValueError("repair_checks must be an array")
    by_id = {item["issue_id"]: item for item in targets}
    result, seen = [], set()
    prefix = "pixel:" if modality == "image" else "text:"
    for item in raw:
        if not isinstance(item, Mapping) or set(item) != {"issue_id", "status", "observed", "evidence", "confidence", "reason"}:
            raise ValueError("invalid repair check fields")
        issue_id = item["issue_id"]
        if not isinstance(issue_id, str) or issue_id not in by_id or issue_id in seen:
            raise ValueError("unknown or duplicate repair issue_id")
        seen.add(issue_id)
        if item["status"] not in {"resolved", "unresolved", "uncertain"}:
            raise ValueError("invalid repair check status")
        evidence = _strings(item["evidence"], "evidence")
        if not any(text.startswith(prefix) and text[len(prefix):].strip() for text in evidence):
            raise ValueError("repair check requires actual candidate evidence")
        result.append({**deepcopy(by_id[issue_id]), "status": item["status"],
            "observed": _text(item["observed"], "observed"), "evidence": evidence,
            "confidence": _confidence(item["confidence"]), "reason": _text(item["reason"], "reason")})
    if seen != set(by_id):
        raise ValueError("repair checks must cover every supplied issue_id exactly once")
    return result


def compile_verification_targets(context: Mapping[str, Any], knowledge: Mapping[str, Any], modality: str) -> list[dict[str, Any]]:
    """Compile only this candidate's requirements; never infer new graph facts."""
    facts = {fact["fact_id"]: fact for fact in knowledge.get("relation_facts", [])}
    non_visual = knowledge.get("text_visual_profile", {}).get("non_visual_facts", [])
    targets = []
    for bucket in ("must_include", "should_include"):
        for constraint in context.get(bucket, []):
            claim = constraint.get("constraint")
            if not claim:
                continue
            refs = list(constraint.get("source_fact_refs", []))
            fact = facts.get(refs[0], {}) if refs else {}
            target = {
                "check_id": constraint["constraint_id"],
                "fact_id": refs[0] if refs else None,
                "claim": claim, "requirement": bucket,
                "subject": fact.get("subject", ""), "relation": fact.get("relation", ""),
                "object": fact.get("object", ""), "direction": fact.get("direction", ""),
                "verification_mode": ("direct" if modality == "text" else
                                      "unverifiable" if claim in non_visual else "assess"),
                "evidence_refs": list(constraint.get("evidence_refs", [])),
            }
            for key in ("observation_scope", "image_observation"):
                if key in fact:
                    target[key] = deepcopy(fact[key])
            if modality == "text":
                target["assertion_scope"] = ("supplied_image" if fact.get("observation_scope", {}).get("kind") == "supplied_image"
                                             or fact.get("image_observation") else "entity")
            targets.append(target)
    return validate_verification_targets(targets)


def validate_verification_targets(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("verification_targets must be an array")
    result, seen = [], set()
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("verification target must be an object")
        check_id = _text(item.get("check_id"), "check_id")
        if check_id in seen:
            raise ValueError("duplicate verification check_id")
        seen.add(check_id)
        fact_id = item.get("fact_id")
        if fact_id is not None:
            fact_id = _text(fact_id, "fact_id")
        requirement = item.get("requirement")
        mode = item.get("verification_mode")
        if requirement not in {"must_include", "should_include"}:
            raise ValueError("invalid verification requirement")
        if mode not in {*VERIFICATION_MODES, "assess"}:
            raise ValueError("invalid verification mode")
        target = {
            "check_id": check_id, "fact_id": fact_id,
            "claim": _text(item.get("claim"), "claim"), "requirement": requirement,
            "verification_mode": mode, "evidence_refs": _strings(item.get("evidence_refs"), "evidence_refs"),
        }
        for key in ("subject", "relation", "object", "direction"):
            target[key] = _text(item.get(key, ""), key, allow_empty=True)
        if "assertion_scope" in item:
            scope = item["assertion_scope"]
            if scope not in {"entity", "supplied_image"}:
                raise ValueError("invalid verification assertion scope")
            target["assertion_scope"] = scope
        if "observation_scope" in item:
            scope = item["observation_scope"]
            if not isinstance(scope, Mapping) or scope.get("kind") != "supplied_image":
                raise ValueError("invalid verification image scope")
            normalized_scope = {"kind": "supplied_image", "original_image_refs":
                                _strings(scope.get("original_image_refs", []), "original_image_refs")}
            if "target_match" in scope:
                if scope["target_match"] not in {"matched", "mismatched", "uncertain"}:
                    raise ValueError("invalid verification image identity status")
                normalized_scope["target_match"] = scope["target_match"]
            target["observation_scope"] = normalized_scope
        if "image_observation" in item:
            observation = item["image_observation"]
            if not isinstance(observation, Mapping):
                raise ValueError("invalid verification image observation")
            target["image_observation"] = {key: _text(observation.get(key), "image_observation." + key)
                                           for key in ("observed_subject", "relation", "object")}
            target["image_observation"]["evidence_refs"] = _strings(observation.get("evidence_refs", []), "evidence_refs")
        result.append(target)
    return result


def observation_response_schema() -> dict[str, Any]:
    return {
        "fact_checks": [{
            "check_id": "one supplied check_id; return each exactly once",
            "status": "|".join(CHECK_STATUSES),
            "verification_mode": "|".join(VERIFICATION_MODES),
            "observed": "actual candidate content, not the expected fact",
            "evidence": ["text: exact span or absence explanation; pixel: visible observation"],
            "confidence": "number from 0 to 1", "reason": "concise explanation",
        }],
        "unsupported_claims": [{
            "claim": "specific candidate assertion unsupported by ALL supplied evidence",
            "evidence": ["text: actual span; pixel: actual visible detail"],
            "confidence": "number from 0 to 1", "reason": "why evidence does not support it",
        }],
    }


def bind_observation(raw: Any, targets: Any, modality: str, candidate_id: str, *, repair_targets=None) -> dict[str, Any]:
    """Validate model observations and attach trusted requirements and provenance."""
    targets = validate_verification_targets(targets)
    by_id = {item["check_id"]: item for item in targets}
    repair_targets = validate_repair_targets(repair_targets or [])
    fields = {"fact_checks", "unsupported_claims"} | ({"repair_checks"} if repair_targets else set())
    if not isinstance(raw, Mapping) or set(raw) != fields:
        raise ValueError("observation requires exactly " + ", ".join(sorted(fields)))
    if not isinstance(raw["fact_checks"], list) or not isinstance(raw["unsupported_claims"], list):
        raise ValueError("observation entries must be arrays")
    checks, seen = [], set()
    for item in raw["fact_checks"]:
        fields = {"check_id", "status", "verification_mode", "observed", "evidence", "confidence", "reason"}
        if not isinstance(item, Mapping) or set(item) not in (fields, fields | {"assertion"}):
            raise ValueError("invalid fact check fields")
        check_id = item["check_id"]
        if not isinstance(check_id, str) or check_id not in by_id or check_id in seen:
            raise ValueError("unknown or duplicate observation check_id")
        seen.add(check_id)
        target = by_id[check_id]
        status, mode = item["status"], item["verification_mode"]
        if status not in CHECK_STATUSES or mode not in VERIFICATION_MODES:
            raise ValueError("invalid observation status or verification mode")
        if target["verification_mode"] == "unverifiable" and mode != "unverifiable":
            raise ValueError("unverifiable target cannot be verified from candidate content")
        if (mode == "unverifiable" and status != "unverifiable") or (
            status == "unverifiable" and mode == "direct"
        ) or (mode == "appearance_only" and status not in {"unverifiable", "uncertain"}):
            raise ValueError("appearance or invisible evidence cannot verify a full fact")
        evidence = _strings(item["evidence"], "evidence")
        if status in {"supported", "contradicted", "missing"}:
            prefix = "pixel:" if modality == "image" else "text:"
            if not any(text.startswith(prefix) and text[len(prefix):].strip() for text in evidence):
                raise ValueError(f"fact check requires {prefix} content evidence")
        checks.append({
            **deepcopy(target), "expected": target["claim"], "status": status,
            "verification_mode": mode, "observed": _text(item["observed"], "observed", allow_empty=True),
            "evidence": evidence, "confidence": _confidence(item["confidence"]),
            "reason": _text(item["reason"], "reason"),
        })
        if "assertion" in item:
            # The rubric text protocol validates the candidate quote and
            # semantic bindings before this compatibility binder is called.
            checks[-1]["assertion"] = deepcopy(item["assertion"])
    if seen != set(by_id):
        raise ValueError("observation must check every supplied check_id exactly once")
    unsupported = []
    for index, item in enumerate(raw["unsupported_claims"], 1):
        if not isinstance(item, Mapping) or set(item) != {"claim", "evidence", "confidence", "reason"}:
            raise ValueError("invalid unsupported claim fields")
        evidence = _strings(item["evidence"], "evidence")
        prefix = "pixel:" if modality == "image" else "text:"
        if not any(text.startswith(prefix) and text[len(prefix):].strip() for text in evidence):
            raise ValueError("unsupported claim requires actual candidate evidence")
        unsupported.append({
            "claim_id": f"claim:{index:04d}", "claim": _text(item["claim"], "claim"),
            "evidence": evidence, "confidence": _confidence(item["confidence"]),
            "reason": _text(item["reason"], "reason"),
        })
    observation = {
        "schema_version": OBSERVATION_VERSION, "candidate_id": candidate_id, "modality": modality,
        "fact_checks": checks, "unsupported_claims": unsupported,
        "violated_facts": [item for item in checks if item["status"] == "contradicted"],
        "missing_facts": [item for item in checks if item["status"] == "missing"],
        "unverifiable_facts": [item for item in checks if item["status"] == "unverifiable"],
    }
    if repair_targets:
        observation["repair_checks"] = bind_repair_checks(raw["repair_checks"], repair_targets, modality)
    observation["repair_needed"] = bool(repair_operations(observation))
    return observation


def repair_operations(observation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Only actionable observations with supplied evidence become edits."""
    operations = []
    for item in observation.get("fact_checks", []):
        if item["confidence"] < REPAIR_CONFIDENCE or item["verification_mode"] != "direct" or not item["evidence_refs"]:
            continue
        status = item["status"]
        assertion = item.get("assertion") or {}
        scope_error = (observation.get("modality") == "text" and status in {"missing", "uncertain"}
                       and assertion.get("scope_match") is False and bool(assertion.get("quote")))
        if not scope_error and status != "contradicted" and not (status == "missing" and item["requirement"] == "must_include"
                                            and observation.get("modality") == "text"):
            continue
        operations.append({
            "action": "correct_scope" if scope_error else "replace" if status == "contradicted" else "add",
            "check_id": item["check_id"], "fact_id": item["fact_id"],
            "expected": item["expected"], "observed": item["observed"],
            "evidence_refs": list(item["evidence_refs"]), "evidence": list(item["evidence"]),
        })
        if observation.get("modality") == "text":
            operations[-1].update({key: deepcopy(item[key]) for key in (
                "subject", "relation", "object", "direction", "assertion_scope", "observation_scope", "image_observation") if key in item})
            if scope_error:
                operations[-1]["quote"] = assertion["quote"]
            elif status == "contradicted" and assertion.get("quote"):
                operations[-1]["quote"] = assertion["quote"]
    for item in observation.get("unsupported_claims", []):
        if item["confidence"] >= REPAIR_CONFIDENCE:
            operations.append({"action": "remove", "claim_id": item["claim_id"],
                               "observed": item["claim"], "evidence": list(item["evidence"])})
    reported = {item["observed"].casefold() for item in operations if item["action"] == "remove"}
    for item in observation.get("repair_checks", []):
        if (not item["issue_id"].startswith("scope:") and item["status"] == "unresolved"
                and item["confidence"] >= REPAIR_CONFIDENCE and item["claim"].casefold() not in reported):
            operations.append({"action": "remove", "claim_id": item["issue_id"], "observed": item["claim"],
                               "evidence": list(item["evidence"]), "evidence_refs": list(item["evidence_refs"])})
            reported.add(item["claim"].casefold())
    return operations


def observation_priority(candidate: Mapping[str, Any]) -> tuple[int, int, int]:
    """Prefer accepted candidates and fewer actionable defects before quality scores."""
    operations = repair_operations(candidate.get("observation") or {})
    return (
        int(candidate.get("hard_gate", {}).get("decision") != "pass"),
        sum(item["action"] in {"replace", "remove", "correct_scope"} for item in operations),
        sum(item["action"] == "add" for item in operations),
    )


def repair_is_eligible(original: Mapping[str, Any], repaired: Mapping[str, Any]) -> bool:
    """A repair must resolve an observed defect without sacrificing verified facts."""
    from mmkgc.image_text_edit import text_verification_failure
    if text_verification_failure(repaired):
        return False
    if repaired.get("hard_gate", {}).get("decision") != "pass":
        return False
    if repaired.get("repair_review_status") == "incomplete":
        return False
    if text_repair_adds_unverified_content(original, repaired):
        return False
    before = original.get("observation") or {}
    operations = repair_operations(before)
    if not operations:
        return False
    after = repaired.get("observation") or {}
    checked = {item["check_id"]: item for item in after.get("fact_checks", [])}
    if set(checked) != {item["check_id"] for item in before.get("fact_checks", [])}:
        return False
    for item in before.get("fact_checks", []):
        current = checked[item["check_id"]]
        if any(item.get(key) != current.get(key) for key in
               ("expected", "fact_id", "subject", "relation", "object", "direction", "requirement",
                "assertion_scope", "observation_scope", "image_observation")):
            return False
        if set(item.get("evidence_refs", [])) != set(current.get("evidence_refs", [])):
            return False

    if after.get("modality") == "image" and repaired.get("image_reflection_comparison_required"):
        # Accept only the observed visual correction; historical fact statuses remain unchanged.
        from mmkgc.ranking.image_reflection_review import comparison_acceptance
        if repair_operations(after):
            return False
        return comparison_acceptance(original, repaired)[0]

    def verified(item):
        return item.get("status") == "supported" and item.get("verification_mode") == "direct" and item.get("confidence", 0) >= REPAIR_CONFIDENCE

    for item in before.get("fact_checks", []):
        if verified(item) and not verified(checked.get(item["check_id"], {})):
            return False
    old_conflicts = {item["check_id"] for item in operations if item["action"] in {"replace", "correct_scope"}}
    old_unsupported = {item["observed"] for item in operations if item["action"] == "remove"}
    for item in repair_operations(after):
        if item["action"] in {"replace", "correct_scope"} and item["check_id"] not in old_conflicts:
            return False
        if item["action"] == "remove" and item["observed"] not in old_unsupported:
            return False
    # A vanished warning is not proof that its original assertion was removed.
    completion = repair_outcomes(original, repaired)
    if any(item["status"] == "uncertain" for item in completion):
        return False
    before_scores = original.get("judge_rubrics", {}).get("rubric_scores", {})
    after_scores = repaired.get("judge_rubrics", {}).get("rubric_scores", {})
    for key in ("textual_usability", "visual_usability"):
        old, new = before_scores.get(key, {}).get("score"), after_scores.get(key, {}).get("score")
        if old is not None and new is not None and old >= 2 and new <= 1:
            return False
    return any(item["status"] == "resolved" for item in completion) if after else False


def text_repair_adds_unverified_content(original, repaired):
    """Only newly flagged new wording counts; existing unknowns are not deleted."""
    if (original.get("observation") or {}).get("modality") != "text":
        return False
    def normalize(value):
        return " ".join(re.findall(r"\w+", value.casefold()))
    before = normalize(original.get("generated_content", {}).get("value", ""))
    after = normalize(repaired.get("generated_content", {}).get("value", ""))
    before_words = set(before.split())
    grammatical = {"a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
                   "it", "its", "he", "his", "she", "her", "they", "their", "this", "that", "these", "those",
                   "and", "or", "of", "by", "in", "on", "at", "to", "for", "with", "as", "from", "which", "who"}
    for item in repaired.get("judge_rubrics", {}).get("unverified_additions", []):
        for evidence in item.get("evidence", []):
            if evidence.startswith("text:"):
                span = normalize(evidence[5:])
                if span and span in after and span not in before and set(span.split()) - before_words - grammatical:
                    return True
    return False


def repair_outcomes(original: Mapping[str, Any], repaired: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve the same original issues; uncertainty never counts as success."""
    after = repaired.get("observation") or {}
    facts = {item["check_id"]: item for item in after.get("fact_checks", [])}
    removals = {item["issue_id"]: item for item in after.get("repair_checks", [])}
    outcomes = []
    for operation in repair_operations(original.get("observation") or {}):
        remove = operation["action"] == "remove"
        issue_id = operation["claim_id"] if remove else operation["check_id"]
        check = (removals if remove else facts).get(issue_id, {})
        state = "uncertain"
        if check.get("confidence", 0) >= REPAIR_CONFIDENCE:
            if remove and check.get("claim") == operation["observed"]:
                state = check.get("status", "uncertain")
            elif not remove and check.get("verification_mode") == "direct":
                state = ("resolved" if check.get("status") == "supported" else
                         "unresolved" if check.get("status") in {"contradicted", "missing"} else "uncertain")
        if operation["action"] == "correct_scope":
            correction = removals.get("scope:" + issue_id, {})
            reviewed = correction.get("confidence", 0) >= REPAIR_CONFIDENCE
            if state == "resolved" and (not reviewed or correction.get("status") != "resolved"):
                state = "unresolved" if reviewed and correction.get("status") == "unresolved" else "uncertain"
        outcomes.append({"issue_id": issue_id, "action": operation["action"], "status": state})
    return outcomes


def _text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{name} must be a {'non-empty ' if not allow_empty else ''}string")
    return value.strip()


def _strings(value: Any, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be an array")
    return [_text(item, name) for item in value]


def _confidence(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("confidence must be a finite number from 0 to 1")
    return float(value)
