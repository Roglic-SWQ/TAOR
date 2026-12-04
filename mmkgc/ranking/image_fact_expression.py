"""Four image scores, with fact expression as the sole factual score."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from mmkgc.ranking import image_judge_contract as observations_contract, judge_rubrics


PROTOCOL_VERSION = "image_observation_judge_v5"
SCORE_SEMANTICS = "image_fact_expression_rubrics_v2"
AGGREGATION_VERSION = "semantic_mean_with_entity_expression_caps_v3"
EXPRESSION_KEY = "fact_expression_consistency"
DIMENSIONS = ("entity_semantics", EXPRESSION_KEY, "visual_semantic_coverage", "visual_usability")
MEAN_DIMENSIONS = ("entity_semantics", "visual_semantic_coverage", "visual_usability")
STATUSES = ("expressed", "partially_expressed", "not_expressed", "conflicting", "background_only")


def instructions():
    return Path(__file__).with_name("prompts").joinpath("image_judge_observations_v5.txt").read_text(encoding="utf-8")


def response_schema(targets, repair_targets=()):
    schema = observations_contract.response_schema(targets, repair_targets)
    schema["properties"]["protocol_version"]["enum"] = [PROTOCOL_VERSION]
    score_schema = schema["properties"]["scores"]
    score_schema["properties"].pop("verified_fact_consistency")
    score_schema["required"].remove("verified_fact_consistency")
    text = {"type": "string", "minLength": 1, "pattern": r"\S"}
    refs = {"type": "array", "uniqueItems": True, "items": text}
    schema["properties"]["scores"]["properties"][EXPRESSION_KEY] = observations_contract._object({
        "score": {"type": ["integer", "null"], "enum": [0, 1, 2, 3, 4, None]},
        "reason": text, "evidence_refs": refs})
    schema["properties"]["scores"]["required"].append(EXPRESSION_KEY)
    variants = []
    for target in targets:
        for statuses, visible in ((["expressed", "partially_expressed", "conflicting"], True),
                                  (["not_expressed", "background_only"], False)):
            context_refs = {"type": "array", "uniqueItems": True,
                "items": {"type": "string", "enum": list(target["evidence_refs"])} if target["evidence_refs"] else text}
            if not target["evidence_refs"]:
                context_refs["maxItems"] = 0
            if visible:
                context_refs["minItems"] = 1
            variants.append(observations_contract._object({
                "check_id": {"type": "string", "enum": [target["check_id"]]},
                "status": {"type": "string", "enum": statuses},
                "evidence_refs": {**refs, **({"minItems": 1} if visible else {})},
                "context_refs": context_refs,
                "reason": text}))
    schema["properties"]["fact_expression_checks"] = {
        "type": "array", "minItems": len(targets), "maxItems": len(targets),
        "items": {"anyOf": variants} if variants else observations_contract._object({})}
    schema["required"].append("fact_expression_checks")
    return schema


def normalize(payload, targets, repair_targets=()):
    """Validate observations and expression without requesting or deriving V."""
    normalized, trace, binding_targets, bound = observations_contract.normalize_observations(
        payload, targets, repair_targets, schema=response_schema(targets, repair_targets),
        dimensions=DIMENSIONS, protocol_version=PROTOCOL_VERSION)
    errors = []
    expression = payload["scores"][EXPRESSION_KEY]
    observations = {row["id"]: row["description"] for row in payload["visual_observations"]}
    expected = {row["check_id"]: row for row in targets}
    seen, expression_refs = set(), set()
    positive, conflicting = [], []
    for index, row in enumerate(payload["fact_expression_checks"]):
        path = f"/fact_expression_checks/{index}"
        cid = row["check_id"]
        if cid not in expected or cid in seen:
            errors.append(path + "/check_id: check every supplied ID exactly once")
        seen.add(cid)
        if any(ref not in observations for ref in row["evidence_refs"]):
            errors.append(path + "/evidence_refs: cite actual visual observation IDs")
        if not set(row["context_refs"]) <= set(expected.get(cid, {}).get("evidence_refs", [])):
            errors.append(path + "/context_refs: use only this supplied fact's source IDs")
        if row["status"] in {"expressed", "partially_expressed"}:
            positive.append(row)
            expression_refs.update(row["evidence_refs"])
        if row["status"] == "conflicting":
            conflicting.append(row)
            expression_refs.update(row["evidence_refs"])
            strict_check = next((c for c in normalized["observation"]["fact_checks"] if c["check_id"] == cid), None)
            if not strict_check or strict_check["status"] != "contradicted":
                errors.append(path + "/status: conflicting requires a confirmed contradiction in the SAME strict check; partial/uncertain expression is not a factual conflict")
        strict_check = next((c for c in normalized["observation"]["fact_checks"] if c["check_id"] == cid), None)
        if strict_check and strict_check["status"] == "supported" and row["status"] not in {"expressed", "partially_expressed"}:
            errors.append(path + "/status: a directly supported strict assertion must have visible expression; do not hide support as background")
        if strict_check and strict_check["status"] == "contradicted" and row["status"] != "conflicting":
            errors.append(path + "/status: retain the confirmed strict contradiction as conflicting")
    if seen != set(expected):
        errors.append("/fact_expression_checks: include every supplied check_id exactly once")
    refs = expression["evidence_refs"]
    if not refs or any(ref not in observations for ref in refs):
        errors.append(f"/scores/{EXPRESSION_KEY}/evidence_refs: every numeric score, including zero, requires actual observations")
    if expression["score"] > 0:
        if not (positive or conflicting):
            errors.append(f"/scores/{EXPRESSION_KEY}/score: a positive expression score needs expressed/partially_expressed/conflicting factual content; no expression is 0, not fabricated support")
        if not set(refs) <= expression_refs:
            errors.append(f"/scores/{EXPRESSION_KEY}/evidence_refs: cite observations used by the fact expression checks, not unrelated image polish")
    if expression["score"] >= 2 and not any(expected[r["check_id"]].get("fact_id") for r in positive + conflicting):
        errors.append(f"/scores/{EXPRESSION_KEY}/score: 2-4 requires expression of a supplied factual attribute/relation beyond identity alone; identity is scored separately in E")
    conflict = (any(c["status"] == "contradicted" for c in bound["fact_checks"])
                or bool(bound["unsupported_claims"])
                or any(c["status"] == "unresolved" for c in bound.get("repair_checks", [])))
    if expression["score"] == 4 and (conflict or not any(r["status"] == "expressed" for r in positive)):
        errors.append(f"/scores/{EXPRESSION_KEY}/score: 4 requires concrete fully expressed factual content and no confirmed conflict; generic partial resemblance is insufficient")
    if errors:
        raise observations_contract.ImageJudgmentValidationError(errors)
    trace.update({
        "image_score_semantics": SCORE_SEMANTICS,
        "fact_expression_checks": deepcopy(payload["fact_expression_checks"]),
        "fact_expression_resolution": {
            "owner": "model_expression_score", "model_score": expression["score"],
            "final_score": expression["score"], "model_reason": expression["reason"],
            "model_evidence_refs": deepcopy(refs),
            "evidence": ["pixel: " + observations[ref] for ref in refs],
            "validation_status": "passed", "confirmed_conflict": conflict},
    })
    return normalized, trace, binding_targets


def parse_payload(payload):
    """Keep the original E/C/U mean and let X replace F as the factual cap."""
    details = judge_rubrics.parse_payload(payload, "image", dimensions=DIMENSIONS)
    scores = details["rubric_scores"]
    mean = sum(scores[key]["score"] for key in MEAN_DIMENSIONS) / 12
    caps = {key: scores[key]["score"] / 4 for key in ("entity_semantics", EXPRESSION_KEY)}
    details["rubric_aggregation"].update(
        version=AGGREGATION_VERSION, semantic_mean=mean, dimensions=list(MEAN_DIMENSIONS),
        scored_dimensions=list(DIMENSIONS), caps=caps, normalized_score=min(mean, *caps.values()),
        fact_assessment="expression_scored")
    return details
