"""Compact text-only Judge transport; expand into the existing validated contract."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from jsonschema import Draft202012Validator

from mmkgc.ranking import judge_rubrics, text_judge_contract


WIRE_VERSION = "compact_text_judge_v2"
REASON_LIMIT = 180


def provenance(request):
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"wire_version": WIRE_VERSION,
        "body_sha256": digest(request["CANDIDATE_TEXT"]),
        "source_sha256": digest({k: request[k] for k in ("TARGET_ENTITY", "EVIDENCE_BUNDLE", "CHECK_TARGETS")})}


def _object(properties):
    return {"type": "object", "additionalProperties": False,
            "properties": deepcopy(properties), "required": list(properties)}


def _string():
    return {"type": "string", "minLength": 1}


def _array(items):
    return {"type": "array", "items": deepcopy(items)}


def observation_schema(targets):
    """One shared item shape; trusted local binding enforces per-check legality."""
    text = _string()
    check = _object({
        "check_id": {"type": "string", "enum": [t["check_id"] for t in targets]},
        "status": {"type": "string", "enum": ["supported", "contradicted", "missing", "uncertain", "unverifiable"]},
        "verification_mode": {"type": "string", "enum": ["direct", "appearance_only", "unverifiable"]},
        "observed": {"type": "string"}, "evidence": _array(text),
        "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": text,
        "assertion": text_judge_contract.assertion_schema(),
    }) if targets else _object({})
    return _object({
        "fact_checks": {"type": "array", "minItems": len(targets), "maxItems": len(targets), "items": check},
        "unsupported_claims": _array(_object({"claim": text, "evidence": _array(text),
            "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": text})),
    })


def response_schema(targets, repair_targets=(), *, recheck_ids=None):
    text = _string()
    reason = {**text, "maxLength": REASON_LIMIT}
    refs = _array(text)
    assertion = text_judge_contract.assertion_schema()
    fields = assertion["anyOf"][1]["properties"]
    fields["quote_ref"] = fields.pop("quote")
    assertion["anyOf"][1]["required"] = list(fields)
    check = _object({
        "check_id": {"type": "string", "enum": [t["check_id"] for t in targets]},
        "status": {"type": "string", "enum": ["supported", "contradicted", "missing", "uncertain", "unverifiable"]},
        "assertion": assertion, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": reason,
    }) if targets else _object({})
    result = _object({
        "quotes": _array(_object({"id": text, "text": text})),
        "scores": _object({name: _object({
            "score": {"type": ["integer", "null"], "enum": [0, 1, 2, 3, 4, None]},
            "reason": reason, "evidence": refs}) for name in judge_rubrics.DIMENSIONS["text"]}),
        "fact_checks": {"type": "array", "minItems": len(targets) if recheck_ids is None else len(recheck_ids),
                        "maxItems": len(targets), "items": check},
        "unsupported_claims": _array(_object({"quote_ref": text, "context_refs": refs,
            "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": reason})),
        "unverified_additions": _array(_object({"quote_ref": text, "reason": reason})),
        "repair_suggestions": _array(_object({"check_ids": _array({"type": "string", "enum": [t["check_id"] for t in targets]}),
                                               "suggestion": reason})),
    })
    if repair_targets:
        result["properties"]["repair_checks"] = {
            "type": "array", "minItems": len(repair_targets), "maxItems": len(repair_targets),
            "items": _object({"issue_id": {"type": "string", "enum": [t["issue_id"] for t in repair_targets]},
                "status": {"type": "string", "enum": ["resolved", "unresolved", "uncertain"]},
                "evidence": refs, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "reason": reason})}
        result["required"].append("repair_checks")
    suggestions = result["properties"]["repair_suggestions"]
    if targets:
        suggestions["items"]["properties"]["check_ids"]["minItems"] = 1
        suggestions["items"]["properties"]["check_ids"]["uniqueItems"] = True
    else:
        suggestions["maxItems"] = 0
        suggestions["items"]["properties"]["check_ids"]["items"] = _string()
    if recheck_ids is not None:
        result["properties"]["reuse_confirmed"] = _array(text)
        result["required"].append("reuse_confirmed")
    return result


def compact_check(check, quote_ref):
    """Encode validated observations, preserving every participant and scope decision."""
    assertion = deepcopy(check.get("assertion"))
    if assertion is not None:
        assertion.pop("quote", None)
        assertion["quote_ref"] = quote_ref
    return {key: deepcopy(check[key]) for key in ("check_id", "status", "confidence", "reason")} | {
        "assertion": assertion}


def normalize_legacy_wire(payload, targets):
    """Lossless compatibility for saved v1 judgments; never fix a semantic value."""
    result = deepcopy(payload)
    by_id = {t["check_id"]: t for t in targets}
    for check in result.get("fact_checks", []):
        if "verification_mode" in check:
            target = by_id.get(check.get("check_id"), {})
            if check["verification_mode"] != target.get("verification_mode"):
                _error(["/fact_checks/verification_mode: must preserve the supplied verification mode"])
            check.pop("verification_mode")
    return result


def compact_evidence(bundle, targets):
    """Keep each selected fact once, including qualifiers and source passages."""
    sources = {}
    for key in ("relation_facts", "supported_facts"):
        for fact in bundle.get(key, []):
            if isinstance(fact, dict) and fact.get("fact_id"):
                merged = sources.setdefault(fact["fact_id"], {})
                for key, value in fact.items():
                    if key in merged and merged[key] != value and not (
                            isinstance(value, list) and isinstance(merged[key], list)):
                        variants = merged.setdefault("source_variants", [])
                        variant = {key: deepcopy(merged[key])}
                        if variant not in variants:
                            variants.append(variant)
                    if isinstance(value, list) and isinstance(merged.get(key), list):
                        merged[key] += [deepcopy(v) for v in value if v not in merged[key]]
                    elif isinstance(value, dict) and isinstance(merged.get(key), dict):
                        merged[key].update(deepcopy(value))
                    else:
                        merged[key] = deepcopy(value)
    # Administrative fields and verbatim serializations of S/R/O are redundant.
    administrative = {"fact_id", "source_fact_refs", "selection_source", "source_plan_id", "neighbor_entities",
        "selected_role", "generation_use", "fact_type", "source_relations"}
    facts, checks = {}, []
    for target in targets:
        fid = target.get("fact_id") or "check:" + target["check_id"]
        fact = {k: v for k, v in sources.get(fid, {}).items() if k not in administrative}
        for key in ("subject", "relation", "object", "direction", "assertion_scope", "observation_scope", "image_observation"):
            if key in target:
                fact[key] = deepcopy(target[key])
        fact["evidence_refs"] = list(dict.fromkeys([*fact.get("evidence_refs", []), *target["evidence_refs"]]))
        triple = "(" + ", ".join(str(target.get(k, "")) for k in ("subject", "relation", "object")) + ")"
        for key in ("fact", "claim", "evidence_triples"):
            if fact.get(key) == triple or fact.get(key) == [triple]:
                fact.pop(key)
        fact.setdefault("claim", target["claim"])
        facts.setdefault(fid, fact)
        check = {k: target[k] for k in ("check_id", "requirement", "verification_mode")} | {"fact_id": fid}
        if target.get("fact_id") is None:
            check["source_fact_id"] = None
        # Shared facts retain their complete source; check-local requirements
        # must still round-trip exactly, including narrowed source references.
        for key in ("claim", "subject", "relation", "object", "direction", "evidence_refs",
                    "assertion_scope", "observation_scope", "image_observation"):
            if key in target and target[key] != facts[fid].get(key):
                check[key] = deepcopy(target[key])
        checks.append(check)
    # Older callers can supply additional context-only facts. They remain
    # evidence for new assertions, never become new coverage requirements.
    for fid, source in sources.items():
        if fid not in facts:
            facts[fid] = {k: deepcopy(v) for k, v in source.items() if k not in administrative}
            facts[fid]["coverage_requirement"] = False
    result = {"facts": facts}
    profile = bundle.get("entity_profile")
    if profile:
        result["entity_profile"] = deepcopy(profile)
    for key in ("safe_inferences", "forbidden_content"):
        if bundle.get(key):
            result[key] = deepcopy(bundle[key])
    return result, checks


def expand_targets(request):
    facts = request["EVIDENCE_BUNDLE"]["facts"]
    return [{**deepcopy(facts[t["fact_id"]]), **t, "fact_id": t.get("source_fact_id", t["fact_id"])}
            for t in request["CHECK_TARGETS"]]


def build_prompt(context, candidate, bundle, targets, repair_targets):
    evidence, checks = compact_evidence(bundle, targets)
    request = {"task": "stage4_text_ranking_judge", "wire_version": WIRE_VERSION,
        "rubric_version": judge_rubrics.RUBRIC_VERSION, "assertion_protocol": text_judge_contract.PROTOCOL_VERSION,
        "TARGET_ENTITY": {"entity_key": context.entity_key, "label": context.entity_label},
        "EVIDENCE_BUNDLE": evidence, "CHECK_TARGETS": checks,
        "CANDIDATE_TEXT": candidate.get("generated_content", {}).get("value", ""),
        "response_schema": response_schema(targets, repair_targets)}
    if repair_targets:
        request["REPAIR_TARGETS"] = repair_targets
    from mmkgc.ranking import text_judge_delta
    delta = text_judge_delta.prepare(request, candidate.get("_text_judge_base"))
    if delta is not None:
        request["DELTA_REVIEW"] = delta
        request["response_schema"] = response_schema(targets, repair_targets, recheck_ids=delta["recheck_ids"])
    instructions = Path(__file__).with_name("prompts").joinpath("text_judge_compact_v1.txt").read_text(encoding="utf-8")
    return instructions + "\nINPUT_JSON:\n" + json.dumps(request, ensure_ascii=False, separators=(",", ":"))


def _error(errors):
    raise text_judge_contract.TextJudgmentValidationError(errors)


def _quote_table(payload, body):
    quotes, seen = payload.get("quotes", []), set()
    for index, quote in enumerate(quotes):
        if quote["id"] in seen:
            _error([f"/quotes/{index}/id: duplicate quote ID"])
        seen.add(quote["id"])
    synthetic = {"observation": {"fact_checks": [
        {"check_id": q["id"], "assertion": {"quote": q["text"]}} for q in quotes]}}
    normalized, audit = text_judge_contract.normalize_assertion_quotes(synthetic, body)
    table = {}
    for q, c in zip(quotes, normalized["observation"]["fact_checks"], strict=True):
        text = c["assertion"]["quote"]
        if text not in body:
            _error(["/quotes: every text must be a literal contiguous candidate span"])
        table[q["id"]] = text
    return table, audit


def expand_response(payload, body, targets, repair_targets=(), *, request=None):
    """No scores, semantic decisions or participant roles are supplied by code."""
    if not isinstance(payload, dict) or "observation" in payload:
        # Historical canonical responses remain accepted by the public adapter.
        return normalize_evidence_prefixes(payload), {}
    payload = normalize_legacy_wire(payload, targets)
    delta = (request or {}).get("DELTA_REVIEW")
    schema = response_schema(targets, repair_targets, recheck_ids=delta["recheck_ids"] if delta else None)
    errors = ["/" + "/".join(map(str, e.absolute_path)) + ": " + e.message
              for e in Draft202012Validator(schema).iter_errors(payload)]
    if errors:
        _error(errors[:20])
    delta_trace = {}
    if delta:
        from mmkgc.ranking import text_judge_delta
        payload, delta_trace = text_judge_delta.merge(payload, delta)
    ids = [c["check_id"] for c in payload["fact_checks"]]
    if len(set(ids)) != len(ids) or set(ids) != {t["check_id"] for t in targets}:
        _error(["/fact_checks: return every supplied check_id exactly once, with no duplicates or omissions"])
    quotes, audit = _quote_table(payload, body)
    errors = []

    def evidence(refs, path):
        for ref in refs:
            if ref not in quotes:
                errors.append(path + ": unknown quote ID " + ref)
        return ["text: " + quotes[r] for r in refs if r in quotes]

    scores = deepcopy(payload["scores"])
    for name, entry in scores.items():
        entry["evidence"] = evidence(entry["evidence"], f"/scores/{name}/evidence")
        if entry["score"] is not None and not entry["evidence"]:
            errors.append(f"/scores/{name}/evidence: a scored dimension requires at least one valid quote ID")
    checks = []
    by_id = {t["check_id"]: t for t in targets}
    for index, entry in enumerate(payload["fact_checks"]):
        item = deepcopy(entry)
        item["verification_mode"] = by_id[item["check_id"]]["verification_mode"]
        assertion = item["assertion"]
        if assertion is None:
            observed = item["reason"]
        else:
            ref = assertion.pop("quote_ref")
            evidence([ref], f"/fact_checks/{index}/assertion/quote_ref")
            observed = quotes.get(ref, "")
            assertion["quote"] = observed
            item["assertion"] = assertion
        item.update(observed=observed, evidence=["text: " + observed])
        checks.append(item)
    conflicts, additions = [], []
    known_refs = {r for t in targets for r in t["evidence_refs"]}
    for index, item in enumerate(payload["unsupported_claims"]):
        refs = item["context_refs"]
        if not refs or not set(refs) <= known_refs:
            errors.append(f"/unsupported_claims/{index}/context_refs: use supplied evidence IDs for the confirmed conflict")
        ev = evidence([item["quote_ref"]], f"/unsupported_claims/{index}/quote_ref")
        conflicts.append({"claim": quotes.get(item["quote_ref"], ""), "evidence": ev + ["context:" + r for r in refs],
                          "confidence": item["confidence"], "reason": item["reason"]})
    for index, item in enumerate(payload["unverified_additions"]):
        ev = evidence([item["quote_ref"]], f"/unverified_additions/{index}/quote_ref")
        additions.append({"claim": quotes.get(item["quote_ref"], ""), "evidence": ev, "reason": item["reason"]})
    observation = {"fact_checks": checks, "unsupported_claims": conflicts}
    if repair_targets:
        observation["repair_checks"] = [{"issue_id": t["issue_id"], "status": t["status"],
            "observed": t["reason"], "evidence": evidence(t["evidence"], f"/repair_checks/{index}/evidence"),
            "confidence": t["confidence"], "reason": t["reason"]} for index, t in enumerate(payload["repair_checks"])]
    if errors:
        _error(errors)
    by_id = {t["check_id"]: t for t in targets}
    reasons = {c["check_id"]: c["reason"] for c in checks}
    suggestions = [{"issue": "; ".join(reasons[cid] for cid in item["check_ids"]),
                    "evidence_refs": list(dict.fromkeys(r for cid in item["check_ids"] for r in by_id[cid]["evidence_refs"])),
                    "suggestion": item["suggestion"]} for item in payload["repair_suggestions"]]
    return {"scores": scores, "observation": observation, "unverified_additions": additions,
            "repair_suggestions": suggestions}, {
                "text_judge_wire_version": WIRE_VERSION, "assertion_quote_normalizations": audit,
                **({"text_judge_provenance": provenance(request)} if request else {}), **delta_trace}


def semantic_correction_request(prompt, payload, errors, request):
    """Ask for affected check rows and short global scores, not all old checks."""
    if not isinstance(payload, dict) or "observation" in payload:
        return None
    targets = expand_targets(request)
    try:
        payload = normalize_legacy_wire(payload, targets)
    except (ValueError, TypeError):
        return None
    if not Draft202012Validator(request["response_schema"]).is_valid(payload):
        return None
    ids = [c["check_id"] for c in payload["fact_checks"]]
    if request.get("DELTA_REVIEW"):
        # Merged validation indexes include explicitly confirmed reused checks.
        ids += list(payload["reuse_confirmed"])
    required = []
    for error in errors:
        match = re.match(r"^/observation/fact_checks/(\d+)(?:/|:)", error)
        if match and int(match[1]) < len(ids):
            required.append(ids[int(match[1])])
    required = list(dict.fromkeys(required))
    schema = deepcopy(request["response_schema"])
    schema["properties"]["fact_checks"]["minItems"] = len(required)
    message = ("\nRUBRIC_VALIDATION_ERROR:\n" + json.dumps(errors, ensure_ascii=False)
        + "\nTARGETED_JUDGMENT_CORRECTION: Read the same complete body and facts. Return fresh short four-dimension "
        "scores, complete current conflict/addition/repair lists and new quotes only as needed. In fact_checks return "
        "only REQUIRED_CORRECTION_IDS and any other checks whose dependent participant/scope/semantic decisions "
        "must change. Unreturned check rows and quote IDs are retained locally, then the ENTIRE combined judgment "
        "is validated. Never fix an inconsistency by merely changing a match flag or score; reassess the actual "
        "predicate, participants, scope, qualifications and dependent decisions. A correction may update an old quote "
        "ID only with an actual current-body span; all its dependent assertions must remain valid. "
        "If reuse_confirmed is required return the COMPLETE updated confirmation list. This CORRECTION_SCHEMA "
        "replaces response_schema for this call.\nREQUIRED_CORRECTION_IDS:\n" + json.dumps(required)
        + "\nPREVIOUS_JUDGMENT:\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + "\nCORRECTION_SCHEMA:\n" + json.dumps(schema, ensure_ascii=False, separators=(",", ":")))
    return prompt + message, schema, {"previous": payload, "required_ids": required}


def apply_semantic_correction(response, correction, schema):
    if not Draft202012Validator(schema).is_valid(response):
        _error(["/correction: invalid targeted judgment correction"])
    fresh = [c["check_id"] for c in response["fact_checks"]]
    if len(set(fresh)) != len(fresh) or not set(correction["required_ids"]) <= set(fresh):
        _error(["/correction/fact_checks: return each required correction exactly once"])
    result = deepcopy(correction["previous"])
    known = set(schema["properties"]["fact_checks"]["items"].get("properties", {}).get("check_id", {}).get("enum", []))
    if not set(fresh) <= known:
        _error(["/correction/fact_checks: unknown check ID"])
    rows = {c["check_id"]: c for c in result["fact_checks"]}
    rows.update({c["check_id"]: deepcopy(c) for c in response["fact_checks"]})
    if "reuse_confirmed" in response:
        result["reuse_confirmed"] = deepcopy(response["reuse_confirmed"])
        for cid in result["reuse_confirmed"]:
            rows.pop(cid, None)
    result["fact_checks"] = list(rows.values())
    quotes = {q["id"]: q for q in result["quotes"]}
    if len({q["id"] for q in response["quotes"]}) != len(response["quotes"]):
        _error(["/correction/quotes: duplicate quote ID"])
    quotes.update({q["id"]: deepcopy(q) for q in response["quotes"]})
    result.update({k: deepcopy(v) for k, v in response.items() if k not in {"quotes", "fact_checks", "reuse_confirmed"}})
    result["quotes"] = list(quotes.values())
    return result


def normalize_evidence_prefixes(payload):
    """Presentation only: normalize text: prefix spacing/case, never its content."""
    result = deepcopy(payload)
    def visit(value):
        if isinstance(value, dict):
            for key, entry in value.items():
                if key == "evidence" and isinstance(entry, list):
                    value[key] = [re.sub(r"^\s*text\s*:\s*", "text: ", x, flags=re.I)
                                  if isinstance(x, str) else x for x in entry]
                else:
                    visit(entry)
        elif isinstance(value, list):
            for entry in value:
                visit(entry)
    visit(result)
    return result


def evidence_correction_request(prompt, payload, errors, body):
    """Only score-evidence IDs can be patched; all semantic failures rejudge."""
    dimensions = []
    for error in errors:
        match = re.match(r"^/scores/([^/]+)/evidence(?::|/)", error)
        if not match or match[1] not in judge_rubrics.DIMENSIONS["text"]:
            return None
        dimensions.append(match[1])
    if not dimensions or not isinstance(payload, dict) or "observation" in payload:
        return None
    try:
        _quote_table(payload, body)
    except (ValueError, KeyError, TypeError):
        return None
    dimensions = sorted(set(dimensions))
    schema = _object({"action": {"type": "string", "enum": ["patch", "rejudge"]},
        "evidence_updates": _object({name: _array(_string()) for name in dimensions})})
    message = ("\nFIELD_CORRECTION:\nOnly correct the listed score evidence quote IDs. Read the same candidate "
        "and facts. All scores, fact decisions, participants, scopes and quote texts remain frozen. "
        "Return action=patch only if those judgments remain valid and existing literal quotes support the scores; "
        "otherwise return action=rejudge. Do not repair semantic errors by swapping evidence. "
        "For rejudge use empty arrays. For THIS corrective call the following FIELD_CORRECTION_SCHEMA "
        "replaces INPUT_JSON.response_schema. Return only action and evidence_updates.\nFIELD_CORRECTION_SCHEMA:\n"
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":")) + "\nERRORS:\n"
        + json.dumps(errors, ensure_ascii=False) + "\nPREVIOUS_JUDGMENT:\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return prompt + message, schema, dimensions


def apply_evidence_correction(payload, response, dimensions, schema):
    if not Draft202012Validator(schema).is_valid(response):
        _error(["/evidence_updates: invalid field correction; return a full reassessed judgment"])
    if response["action"] == "rejudge":
        _error(["/evidence_updates: the Judge requested semantic reassessment; return a full judgment"])
    result = deepcopy(payload)
    for name in dimensions:
        result["scores"][name]["evidence"] = response["evidence_updates"][name]
    return result
