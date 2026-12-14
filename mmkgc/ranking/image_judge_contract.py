"""Model-owned visual judgments and F applicability with checked references."""
from __future__ import annotations

from copy import deepcopy
import re

from mmkgc.observation import bind_observation, validate_verification_targets


PROTOCOL_VERSION = "image_observation_judge_v3"
FACT_CONTEXT_VERSION = "prompt_assisted_facts_v1"
METHODS = ("visual_content", "visible_text", "appearance_only", "unverifiable")
DIMENSIONS = ("entity_semantics", "verified_fact_consistency", "visual_semantic_coverage", "visual_usability")


class ImageJudgmentValidationError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(errors))


class ImageAssessmentUnavailable(ValueError):
    """The model explicitly cannot assess the attached image."""


def _object(properties):
    return {"type": "object", "additionalProperties": False,
            "properties": properties, "required": list(properties)}


def response_schema(targets, repair_targets=()):
    text = {"type": "string", "minLength": 1, "pattern": r"\S"}
    refs = {"type": "array", "items": text}
    check = {"anyOf": []}
    for target in targets:
        context = {"type": "array", "items": {"type": "string", "enum": list(target["evidence_refs"])}
                   if target["evidence_refs"] else text}
        if not target["evidence_refs"]:
            context["maxItems"] = 0
        variants = [
            (["visual_content", "visible_text"], ["supported", "missing"], True, True),
            (["visual_content", "visible_text"], ["contradicted"], True, True),
            (["visual_content", "visible_text"], ["uncertain"], False, False),
            (["appearance_only"], ["uncertain", "unverifiable"], False, False),
            (["unverifiable"], ["unverifiable"], False, False)]
        for methods, statuses, sufficient, decisive in variants:
            if statuses == ["contradicted"] and not target["evidence_refs"]:
                continue
            context_schema = deepcopy(context)
            if statuses == ["contradicted"]:
                context_schema["minItems"] = 1
            check["anyOf"].append(_object({
                "check_id": {"type": "string", "enum": [target["check_id"]]},
                "verification": _object({
                    "method": {"type": "string", "enum": methods}, "required_evidence": text,
                    "view_sufficient": {"type": "boolean", "enum": [sufficient]}, "visibility_reason": text}),
                "status": {"type": "string", "enum": statuses}, "observed": text,
                "evidence_refs": {**refs, **({"minItems": 1} if decisive else {})},
                "context_refs": context_schema,
                "confidence": {"type": "number", "minimum": .01 if decisive else 0, "maximum": 1},
                "reason": text}))
    if not targets:
        check = _object({})
    known_refs = list(dict.fromkeys(ref for t in [*targets, *repair_targets] for ref in t["evidence_refs"]))
    source_refs = {"type": "array", "items": {"type": "string", "enum": known_refs} if known_refs else text}
    if not known_refs:
        source_refs["maxItems"] = 0
    observation = _object({
        "fact_checks": {"type": "array", "minItems": len(targets), "maxItems": len(targets), "items": check},
        "unsupported_claims": {"type": "array", "items": _object({
            "claim": text, "evidence_refs": {**refs, "minItems": 1},
            "context_refs": {**source_refs, "minItems": 1},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": text})}})
    if repair_targets:
        observation["properties"]["repair_checks"] = {"type": "array", "minItems": len(repair_targets),
            "maxItems": len(repair_targets), "items": _object({
                "issue_id": {"type": "string", "enum": [t["issue_id"] for t in repair_targets]},
                "status": {"type": "string", "enum": ["resolved", "unresolved", "uncertain"]},
                "observed": text, "evidence_refs": {**refs, "minItems": 1},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": text})}
        observation["required"].append("repair_checks")
    dimensions = {}
    for name in DIMENSIONS:
        if name == "verified_fact_consistency":
            check_ids = {"type": "array", "uniqueItems": True,
                         "items": {"type": "string", "enum": [t["check_id"] for t in targets]} if targets else text}
            if not targets:
                check_ids["maxItems"] = 0
            dimensions[name] = {"anyOf": [
                _object({"applicability": {"type": "string", "enum": ["assessable"]},
                         "score": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
                         "assessed_check_ids": check_ids, "reason": text,
                         "evidence_refs": {**refs, "minItems": 1}}),
                _object({"applicability": {"type": "string", "enum": ["unassessable"]},
                         "score": {"type": "null"},
                         "assessed_check_ids": {**check_ids, "maxItems": 0},
                         "reason": text, "evidence_refs": {**refs, "maxItems": 0}})]}
        else:
            dimensions[name] = {"anyOf": [
                _object({"score": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
                         "reason": text, "evidence_refs": {**refs, "minItems": 1}}),
                _object({"score": {"type": "null"}, "reason": text,
                         "evidence_refs": {**refs, "maxItems": 0}})]}
    return _object({
        "protocol_version": {"type": "string", "enum": [PROTOCOL_VERSION]},
        "assessment_status": {"type": "string", "enum": ["assessed", "unavailable"]},
        "assessment_reason": text,
        "visual_observations": {"type": "array", "items": _object({"id": text, "description": text})},
        "observation": observation, "scores": _object(dimensions),
        "unverified_additions": {"type": "array", "items": _object({
            "claim": text, "evidence_refs": {**refs, "minItems": 1}, "reason": text})},
        "repair_suggestions": {"type": "array", "items": _object({
            "issue": text, "evidence_refs": source_refs, "suggestion": text})}})


def normalize_observations(payload, targets, repair_targets=(), *, schema, dimensions, protocol_version):
    """Validate image observations independently of any aggregate fact score."""
    from jsonschema import Draft202012Validator

    errors = []
    if not isinstance(payload, dict):
        raise ImageJudgmentValidationError(["$: expected one judgment object"])
    def schema_errors(schema, value, path=()):
        for error in Draft202012Validator(schema).iter_errors(value):
            error_path = (*path, *error.path)
            if error.validator == "anyOf" and isinstance(error.instance, dict):
                actual = error.instance
                def distance(branch):
                    properties = branch.get("properties", {})
                    result = 0
                    for key, weight in (("check_id", 100), ("status", 20), ("applicability", 20)):
                        choices = properties.get(key, {}).get("enum")
                        if choices and actual.get(key) not in choices:
                            result += weight
                    choices = properties.get("verification", {}).get("properties", {}).get("method", {}).get("enum")
                    if choices and actual.get("verification", {}).get("method") not in choices:
                        result += 5
                    if "score" in actual:
                        nullable = properties.get("score", {}).get("type") == "null"
                        result += 10 * (nullable != (actual["score"] is None))
                    return result
                branch = min(error.validator_value, key=distance)
                yield from schema_errors(branch, actual, error_path)
            else:
                message = error.message
                if error_path[-1:] == ("view_sufficient",):
                    message = "decisive checks require sufficient visibility; use uncertain/unverifiable when the view is insufficient"
                elif error_path[-1:] == ("confidence",) and error.validator == "minimum":
                    message = "zero confidence cannot establish a decisive factual judgment"
                elif error_path[-1:] == ("context_refs",) and error.validator == "minItems":
                    message = "cite supplied evidence establishing the conflicting fact"
                elif error_path[-1:] == ("method",) and error.validator == "enum":
                    message = "appearance or unverifiable methods cannot confirm a full fact; choose uncertain/unverifiable"
                yield "/" + "/".join(str(x) for x in error_path) + ": " + message
    errors.extend(schema_errors(schema, payload))
    if errors:
        raise ImageJudgmentValidationError(errors)
    observations = {}
    for index, item in enumerate(payload["visual_observations"]):
        oid, description = item["id"], item["description"].strip()
        if not re.fullmatch(r"v[1-9][0-9]*", oid) or oid in observations:
            errors.append(f"/visual_observations/{index}/id: require a unique v1, v2, ... ID")
        if not description or description.casefold().startswith((
                "context:", "text:", "pixel:", "prompt:", "positive_prompt:",
                "negative_prompt:", "generation_prompt:", "generation_context:")):
            errors.append(f"/visual_observations/{index}/description: describe actual visible content without source prefixes")
        observations[oid] = description

    def evidence(refs, path, required=False):
        if required and not refs:
            errors.append(path + ": cite at least one actual visual observation; reassess the image rather than invent evidence")
        if len(refs) != len(set(refs)):
            errors.append(path + ": observation references must be distinct")
        unknown = [ref for ref in refs if ref not in observations]
        if unknown:
            errors.append(path + ": unknown observation IDs " + ", ".join(unknown))
        return ["pixel: " + observations[ref] for ref in refs if ref in observations]

    trusted = {t["check_id"]: t for t in validate_verification_targets(targets)}
    known_context = {ref for t in targets for ref in t["evidence_refs"]}
    known_context.update(ref for t in repair_targets for ref in t["evidence_refs"])

    def context_refs(refs, path, permitted=None, required=False):
        if required and not refs:
            errors.append(path + ": cite supplied evidence establishing the conflicting fact")
        allowed = known_context if permitted is None else set(permitted)
        if len(refs) != len(set(refs)) or any(ref not in allowed for ref in refs):
            errors.append(path + ": reference only distinct supplied context IDs for this check")
        return ["context: " + ref for ref in refs]

    raw_observation = {"fact_checks": [], "unsupported_claims": []}
    seen = set()
    for index, check in enumerate(payload["observation"]["fact_checks"]):
        path = f"/observation/fact_checks/{index}"
        cid, status, verification = check["check_id"], check["status"], check["verification"]
        if cid in seen or cid not in trusted:
            errors.append(path + "/check_id: unknown or duplicate check ID")
        seen.add(cid)
        method = verification["method"]
        mode = "unverifiable" if method == "unverifiable" else "appearance_only" if method == "appearance_only" else "direct"
        decisive = status in {"supported", "contradicted", "missing"}
        ev = evidence(check["evidence_refs"], path + "/evidence_refs", decisive)
        context_refs(check["context_refs"], path + "/context_refs",
                     trusted.get(cid, {}).get("evidence_refs", []), status == "contradicted")
        if decisive and (mode != "direct" or not verification["view_sufficient"]):
            errors.append(path + "/status: decisive checks require direct evidence and sufficient visibility; use uncertain/unverifiable otherwise")
        if decisive and check["confidence"] <= 0:
            errors.append(path + "/confidence: zero confidence cannot establish a supported, contradicted or missing fact")
        if (mode == "unverifiable" and status != "unverifiable") or (status == "unverifiable" and mode == "direct"):
            errors.append(path + "/verification: status and verification method conflict")
        if mode == "appearance_only" and status not in {"uncertain", "unverifiable"}:
            errors.append(path + "/status: appearance alone cannot verify exact identity or a full relation")
        raw_observation["fact_checks"].append({"check_id": cid, "status": status,
            "verification_mode": mode, "observed": check["observed"], "evidence": ev,
            "confidence": check["confidence"], "reason": check["reason"]})
    if seen != set(trusted):
        errors.append("/observation/fact_checks: check each supplied check_id exactly once")
    for index, claim in enumerate(payload["observation"]["unsupported_claims"]):
        path = f"/observation/unsupported_claims/{index}"
        ev = evidence(claim["evidence_refs"], path + "/evidence_refs", True)
        ev += context_refs(claim["context_refs"], path + "/context_refs", required=True)
        if claim["confidence"] <= 0:
            errors.append(path + "/confidence: zero confidence cannot establish a confirmed conflicting assertion")
        raw_observation["unsupported_claims"].append({"claim": claim["claim"], "evidence": ev,
            "confidence": claim["confidence"], "reason": claim["reason"]})
    if repair_targets:
        raw_observation["repair_checks"] = []
        for index, check in enumerate(payload["observation"]["repair_checks"]):
            ev = evidence(check["evidence_refs"], f"/observation/repair_checks/{index}/evidence_refs", True)
            if check["status"] in {"resolved", "unresolved"} and check["confidence"] <= 0:
                errors.append(f"/observation/repair_checks/{index}/confidence: zero confidence cannot establish resolution or a remaining conflict")
            raw_observation["repair_checks"].append({k: check[k] for k in ("issue_id", "status", "observed", "confidence", "reason")} | {"evidence": ev})

    scores = {}
    for name, item in payload["scores"].items():
        ev = evidence(item["evidence_refs"], f"/scores/{name}/evidence_refs",
                      payload["assessment_status"] == "assessed" and name != "verified_fact_consistency")
        if payload["assessment_status"] == "assessed" and name != "verified_fact_consistency" and item["score"] is None:
            errors.append(f"/scores/{name}/score: assessed dimensions require a model 0-4 score")
        scores[name] = {"score": item["score"], "reason": item["reason"], "evidence": ev}
    unverified = [{"claim": c["claim"], "reason": c["reason"],
                   "evidence": evidence(c["evidence_refs"], f"/unverified_additions/{i}/evidence_refs", True)}
                  for i, c in enumerate(payload["unverified_additions"])]
    for index, suggestion in enumerate(payload["repair_suggestions"]):
        context_refs(suggestion["evidence_refs"], f"/repair_suggestions/{index}/evidence_refs")
    if errors:
        raise ImageJudgmentValidationError(errors)
    if payload["assessment_status"] == "unavailable":
        if any(scores[name]["score"] is not None or scores[name]["evidence"] for name in dimensions):
            raise ImageJudgmentValidationError(["/assessment_status: unavailable requires null visual scores and empty references rather than invented scores"])
        raise ImageAssessmentUnavailable(payload["assessment_reason"])
    # The model owns each fact's method. Stage 1 non-visual hints do not become
    # hard-coded method decisions; fact identities/sources remain fixed.
    binding_targets = [{**t, "verification_mode": "assess"} for t in targets]
    bound = bind_observation(raw_observation, binding_targets, "image", "", repair_targets=repair_targets)
    normalized = {"scores": scores, "observation": raw_observation,
                  "unverified_additions": unverified, "repair_suggestions": deepcopy(payload["repair_suggestions"])}
    trace = {"protocol_version": protocol_version, "visual_observations": deepcopy(payload["visual_observations"]),
             "fact_verification": deepcopy(payload["observation"]["fact_checks"])}
    return normalized, trace, binding_targets, bound


def normalize(payload, targets, repair_targets=()):
    """Historical strict-score protocol, retained for explicit legacy use."""
    normalized, trace, binding_targets, bound = normalize_observations(
        payload, targets, repair_targets, schema=response_schema(targets, repair_targets),
        dimensions=DIMENSIONS, protocol_version=PROTOCOL_VERSION)
    scores = normalized["scores"]
    direct = [c for c in bound["fact_checks"] if c["verification_mode"] == "direct" and c["status"] in {"supported", "contradicted"}]
    unresolved_repairs = [c for c in bound.get("repair_checks", []) if c["status"] == "unresolved"]
    model_fact = payload["scores"]["verified_fact_consistency"]
    applicable = model_fact["applicability"] == "assessable"
    check_ids = {c["check_id"] for c in direct}
    consistency_errors = []
    if set(model_fact["assessed_check_ids"]) != check_ids:
        consistency_errors.append("/scores/verified_fact_consistency/assessed_check_ids: list exactly the supplied checks judged directly supported or contradicted, including identity; exclude missing/uncertain/unverifiable checks")
    if applicable != bool(direct or bound["unsupported_claims"] or unresolved_repairs):
        consistency_errors.append("/scores/verified_fact_consistency/applicability: the model's applicability must agree with its own checks, confirmed extra conflicts and unresolved repairs; reassess the image and return null only when none is assessable")
    if consistency_errors:
        raise ImageJudgmentValidationError(consistency_errors)
    proposed = scores["verified_fact_consistency"]["score"]
    fact = scores["verified_fact_consistency"]
    if applicable:
        if not fact["evidence"]:
            raise ImageJudgmentValidationError(["/scores/verified_fact_consistency/evidence_refs: an applicable model score requires actual image observations"])
        factual_refs = {ref for check in payload["observation"]["fact_checks"]
                        if check["status"] in {"supported", "contradicted"}
                        for ref in check["evidence_refs"]}
        factual_refs.update(ref for claim in payload["observation"]["unsupported_claims"]
                            for ref in claim["evidence_refs"])
        factual_refs.update(ref for check in payload["observation"].get("repair_checks", [])
                            if check["status"] == "unresolved" for ref in check["evidence_refs"])
        if not set(payload["scores"]["verified_fact_consistency"]["evidence_refs"]) <= factual_refs:
            raise ImageJudgmentValidationError(["/scores/verified_fact_consistency/evidence_refs: cite the observations used by assessable fact checks/conflicts, not unrelated visual quality"])
        conflict = any(c["status"] == "contradicted" for c in direct) or bool(bound["unsupported_claims"] or unresolved_repairs)
        if proposed == 4 and conflict:
            raise ImageJudgmentValidationError(["/scores/verified_fact_consistency/score: confirmed conflict cannot receive 4; reassess severity, do not change checks merely to fit the score"])
        if proposed < 4 and not conflict:
            raise ImageJudgmentValidationError(["/scores/verified_fact_consistency/score: supported assertions without confirmed conflicts require the MODEL to give 4; uncertainty/missing content must not reduce F"])
    trace["fact_score_resolution"] = {"owner": "model_applicability_and_numeric_score", "assessable": applicable,
                "applicability": model_fact["applicability"],
                "assessed_check_ids": deepcopy(model_fact["assessed_check_ids"]),
                "validation_status": "passed",
                "model_score": proposed, "model_reason": model_fact["reason"],
                "model_evidence_refs": deepcopy(model_fact["evidence_refs"]),
                "final_score": fact["score"]}
    return normalized, trace, binding_targets
