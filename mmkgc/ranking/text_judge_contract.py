"""Text assertions bind their actual participants and image/entity scope before scoring."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import re
import unicodedata

from mmkgc.observation import validate_verification_targets


PROTOCOL_VERSION = "text_assertion_scope_judge_v3"
REFERENTS = ("target_entity", "supplied_image", "depicted_subject", "other", "unknown")


class TextJudgmentValidationError(ValueError):
    def __init__(self, errors):
        self.errors = errors
        super().__init__("; ".join(errors))


def _object(properties):
    return {"type": "object", "additionalProperties": False,
            "properties": properties, "required": list(properties)}


def assertion_schema():
    text = {"type": "string", "minLength": 1}
    participant = _object({"text": text, "referent": {"type": "string", "enum": list(REFERENTS)}})
    return {"anyOf": [{"type": "null"}, _object({
        "quote": text, "subject": participant, "relation": text, "object": participant,
        "scope": {"type": "string", "enum": ["entity", "supplied_image", "unresolved"]},
        "original_image_refs": {"type": "array", "uniqueItems": True, "items": text},
        "participants_match": {"type": ["boolean", "null"]},
        "scope_match": {"type": ["boolean", "null"]},
    })]}


def extend_observation_schema(schema):
    schema = deepcopy(schema)
    for branch in schema["properties"]["fact_checks"]["items"].get("anyOf", []):
        branch["properties"]["assertion"] = assertion_schema()
        branch["required"].append("assertion")
    return schema


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _participant_in_quote(text, quote):
    # Participant names may omit surrounding quotes/punctuation or differ in
    # case. Preserve every word and its order; the full assertion quote remains
    # an exact literal span of the candidate body.
    def words(value):
        return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())
    needle, haystack = words(text), words(quote)
    return bool(needle) and any(haystack[index:index + len(needle)] == needle
                                for index in range(len(haystack) - len(needle) + 1))


def _quote_format(value):
    """Normalize presentation only, keeping offsets into the untouched source.

    Do not strip punctuation or apply NFKC: those operations can change numbers,
    identifiers and meaning. Each normalized character retains its source span.
    """
    quotes = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'",
                           "“": '"', "”": '"', "„": '"', "‟": '"'})
    chars, spans = [], []
    for index, char in enumerate(value):
        if char.isspace():
            if chars and chars[-1] == " ":
                spans[-1] = (spans[-1][0], index + 1)
            else:
                chars.append(" ")
                spans.append((index, index + 1))
        else:
            # Fullwidth ASCII has a direct presentation equivalent; broader
            # compatibility folding would also change superscripts and units.
            if "\uff01" <= char <= "\uff5e":
                char = chr(ord(char) - 0xfee0)
            normalized = char.translate(quotes).casefold()
            chars.extend(normalized)
            spans.extend([(index, index + 1)] * len(normalized))
    return "".join(chars), spans


def normalize_assertion_quotes(payload, candidate_text):
    """Bind format-only differences to a unique original span without changing scores."""
    normalized = deepcopy(payload)
    observation = normalized.get("observation") if isinstance(normalized, Mapping) else None
    checks = observation.get("fact_checks") if isinstance(observation, Mapping) else None
    if not isinstance(checks, list):
        return normalized, []  # Leave structural errors to the existing parser.
    body, offsets = _quote_format(candidate_text)
    audit, errors = [], []
    for index, check in enumerate(checks):
        assertion = check.get("assertion") if isinstance(check, Mapping) else None
        quote = assertion.get("quote") if isinstance(assertion, Mapping) else None
        if not isinstance(quote, str) or not quote or quote in candidate_text:
            continue
        needle, _ = _quote_format(quote)
        needle = needle.strip()
        matches, position = [], 0
        while needle:
            start = body.find(needle, position)
            if start < 0:
                break
            end = start + len(needle)
            # Never match inside a casefold expansion or part of a larger word.
            if ((start == 0 or offsets[start - 1] != offsets[start])
                    and (end == len(body) or offsets[end - 1] != offsets[end])
                    and not (needle[0].isalnum() and start and (body[start - 1].isalnum() or body[start - 1] == "_"))
                    and not (needle[-1].isalnum() and end < len(body) and (body[end].isalnum() or body[end] == "_"))):
                matches.append((offsets[start][0], offsets[end - 1][1]))
            position = start + 1
        path = f"/observation/fact_checks/{index}/assertion/quote"
        if len(matches) != 1:
            reason = ("ambiguous format-normalized quotation; quote a longer unique original span"
                      if matches else "copy a literal contiguous span from CANDIDATE_TEXT; only case, whitespace, fullwidth ASCII and quote style may differ")
            errors.append(path + ": " + reason)
            continue
        start, end = matches[0]
        assertion["quote"] = candidate_text[start:end]
        audit.append({"check_id": check.get("check_id"), "method": "unique_format_normalized_span",
                      "original_quote": quote, "canonical_quote": assertion["quote"],
                      "start": start, "end": end})
    if errors:
        raise TextJudgmentValidationError(errors)
    return normalized, audit


def enrich_targets(targets, evidence_bundle):
    """Recover scope for historical candidates from their own selected source facts."""
    facts = {fact.get("fact_id"): fact for key in ("relation_facts", "supported_facts")
             for fact in evidence_bundle.get(key, []) if isinstance(fact, Mapping) and fact.get("fact_id")}
    result = []
    for target in validate_verification_targets(targets):
        fact = facts.get(target["fact_id"], {})
        for key in ("observation_scope", "image_observation"):
            if key in fact:
                target[key] = _plain(fact[key])
        target["assertion_scope"] = ("supplied_image" if target.get("observation_scope", {}).get("kind") == "supplied_image"
                                     or target.get("image_observation") else "entity")
        result.append(target)
    return validate_verification_targets(result)


def validate_assertions(payload, targets, candidate_text, entity_label):
    """Validate the model's bindings, never infer a contradiction or replace its scores."""
    from jsonschema import Draft202012Validator

    if not isinstance(payload, Mapping) or not isinstance(payload.get("observation"), Mapping):
        raise TextJudgmentValidationError(["/observation: expected an object with fact_checks"])
    if not isinstance(payload.get("scores"), Mapping):
        raise TextJudgmentValidationError(["/scores: expected rubric score objects"])
    errors, trace = [], []
    expected = {target["check_id"]: target for target in targets}
    known_images = {ref for target in targets
                    for ref in target.get("observation_scope", {}).get("original_image_refs", [])}
    checks = payload.get("observation", {}).get("fact_checks", [])
    if not isinstance(checks, list):
        raise TextJudgmentValidationError(["/observation/fact_checks: expected an array"])
    entity_scope_problem = False
    for index, check in enumerate(checks):
        path = f"/observation/fact_checks/{index}/assertion"
        if not isinstance(check, Mapping):
            errors.append(path + ": expected a fact check object")
            continue
        if "assertion" not in check:
            errors.append(path + ": required; quote and bind the actual candidate assertion first")
            continue
        assertion = check["assertion"]
        if not Draft202012Validator(assertion_schema()).is_valid(assertion):
            errors.append(path + ": invalid assertion fields, participant roles or scope")
            continue
        target = expected.get(check.get("check_id"))
        if target is None:
            continue
        if assertion is None:
            if check.get("status") in {"supported", "contradicted"}:
                errors.append(path + ": a decisive check requires an actual quoted assertion")
            continue
        if check.get("status") == "contradicted" and assertion["scope_match"] is False:
            errors.append(path + ": a different scope alone does not contradict the expected fact; "
                          "use missing/uncertain and record an unresolved new attribution separately")
        if assertion["quote"] not in candidate_text:
            errors.append(path + "/quote: copy a literal contiguous span from CANDIDATE_TEXT")
        for key in ("subject", "object"):
            if not _participant_in_quote(assertion[key]["text"], assertion["quote"]):
                errors.append(path + "/" + key + ": quote this participant inside the assertion span; resolve pronouns through referent")
        refs = assertion["original_image_refs"]
        if not set(refs) <= known_images:
            errors.append(path + "/original_image_refs: use only supplied original image IDs")
        supported = check.get("status") == "supported"
        expected_scope = target.get("assertion_scope", "entity")
        scope_problem = assertion["scope_match"] is False
        if supported and (assertion["participants_match"] is not True or assertion["scope_match"] is not True):
            errors.append(path + ": supported requires both participant and scope matches")
        if supported and assertion["scope"] != expected_scope:
            errors.append(path + "/scope: a supplied image and the entity it depicts are distinct referents")
        if supported and expected_scope == "supplied_image":
            source_refs = set(target.get("observation_scope", {}).get("original_image_refs", []))
            if not refs or not set(refs) <= source_refs:
                errors.append(path + "/original_image_refs: bind this observation to its own supplied view")
            if (target.get("observation_scope", {}).get("target_match") != "matched"
                    and assertion["subject"]["referent"] == "target_entity"):
                errors.append(path + "/subject: uncertain depicted identity cannot establish the named target")
        if supported and expected_scope == "entity":
            if (entity_label in (target.get("subject"), target.get("object"))
                    and not any(assertion[key]["referent"] == "target_entity" for key in ("subject", "object"))):
                errors.append(path + ": the expected target cannot bind to its supplied picture; allow passive role order")
        if (expected_scope == "entity" and entity_label in (target.get("subject"), target.get("object"))
                and not any(assertion[key]["referent"] == "target_entity" for key in ("subject", "object"))
                and any(assertion[key]["referent"] in {"supplied_image", "depicted_subject"} for key in ("subject", "object"))):
            scope_problem = True
        if scope_problem:
            entity_scope_problem = True
        trace.append({"check_id": target["check_id"], "expected_scope": expected_scope,
                      "assertion": deepcopy(assertion), "status": check.get("status")})
    semantics = payload["scores"].get("entity_semantics")
    if entity_scope_problem and isinstance(semantics, Mapping) and semantics.get("score") == 4:
        errors.append("/scores/entity_semantics: reassess attribution; an acknowledged participant/scope mismatch cannot receive 4")
    if errors:
        raise TextJudgmentValidationError(errors)
    return {"text_assertion_protocol": PROTOCOL_VERSION, "assertion_bindings": trace,
            "assertion_validation": "passed"}
