"""Small factual writing plans; actual bodies decide expression diversity."""
from __future__ import annotations

import re
from mmkgc.stages.text_duplicates import analyze_text_duplicates, normalized_words

TEXT_PRESENTATION_POLICY = "grounded_text_presentation_v5"
MAX_TEXT_REWRITES = 2
TEXT_REQUESTS_PER_CANDIDATE = 6
MIN_TEXT_CANDIDATE_REQUESTS = 2
TEXT_BODY_FAILURES_BEFORE_REPLAN = 2
SENTENCE_PATTERNS = ("active", "passive", "relative_clause", "coordination", "apposition", "mixed")


class TextPresentationValidationError(ValueError):
    """A plan changes the evidence scope or cannot be interpreted safely."""


def text_words(text):
    return normalized_words(text)


def duplicate_text(text, previous, *, source_facts=(), entity_label=""):
    result = analyze_text_duplicates(text, previous, source_facts=source_facts, entity_label=entity_label)
    return (result["duplicate_index"], result["reason"]) if result["status"] == "duplicate" else None


def _subject_words(text):
    value = re.sub(r"\s*\([^()]*\)\s*$", "", str(text)).strip()
    words = text_words(value)
    return words[1:] if words and words[0] in {"a", "an", "the"} else words


def text_plan_catalog(facts, previous=()):
    """Only supplied subject/object phrases become possible opening anchors."""
    anchors, by_label, fact_map = [], {}, {}
    for i, fact in enumerate(facts, 1):
        ref = fact.get("fact_id")
        if not ref:
            continue
        fact_map[f"F{i}"] = ref
        for field in ("subject", "object"):
            label = str(fact.get(field, "")).strip()
            if not label or len(label) > 160 or len(text_words(label)) > 20:
                continue
            if label not in by_label:
                anchor = {"anchor_id": f"A{len(anchors) + 1}", "label": label, "fact_ids": []}
                anchors.append(anchor); by_label[label] = anchor
            if ref not in by_label[label]["fact_ids"]:
                by_label[label]["fact_ids"].append(ref)
    suggestions = []
    used_anchors = [plan.get("opening_anchor_id") for plan in previous]
    used_patterns = [plan.get("sentence_pattern") for plan in previous]
    choices = sorted(anchors, key=lambda item: (used_anchors.count(item["anchor_id"]), anchors.index(item)))
    patterns = sorted(SENTENCE_PATTERNS, key=lambda pattern: (used_patterns.count(pattern), SENTENCE_PATTERNS.index(pattern)))
    for anchor, pattern in zip(choices[:3], patterns):
        suggestions.append({"opening_anchor_id": anchor["anchor_id"], "opening_subject": anchor["label"],
                            "sentence_pattern": pattern, "leading_fact_ids": anchor["fact_ids"]})
    return {"opening_anchors": anchors, "fact_id_map": fact_map, "sentence_patterns": list(SENTENCE_PATTERNS),
            "suggested_choices": suggestions}


def normalize_sentence_pattern(value):
    if not isinstance(value, str) or len(value) > 240:
        raise TextPresentationValidationError("sentence_pattern must name a concise grammatical construction")
    key = re.sub(r"[^a-z]+", " ", value.casefold()).strip()
    if key in {"svo", "subject verb object", "subject has object", "subject has attribute"}:
        return "active"
    for pattern, terms in (
        ("passive", r"\bpassive\b"), ("relative_clause", r"\brelative\b"),
        ("apposition", r"\bapposit\w*\b"), ("coordination", r"\b(?:coordinat\w*|compound|parallel)\b"),
        ("mixed", r"\b(?:mixed|complex|subordinat\w*)\b"),
        ("active", r"\b(?:active|simple|copular|declarative)\b"),
    ):
        if re.search(terms, key):
            return pattern
    raise TextPresentationValidationError("Choose sentence_pattern from " + ", ".join(SENTENCE_PATTERNS)
                                         + "; Subject-Verb-Object is also accepted as active")


def normalize_text_plan(plan, facts):
    if not isinstance(plan, dict):
        raise TextPresentationValidationError("Writing plan must be a JSON object")
    catalog = text_plan_catalog(facts)
    new_fields = {"opening_anchor_id", "fact_groups", "sentence_pattern"}
    if new_fields <= set(plan):
        unknown = set(plan) - new_fields - {"difference_from_previous", "validation_error", "opening_subject"}
        if unknown:
            raise TextPresentationValidationError("Unexpected plan fields: " + ", ".join(sorted(unknown)))
        anchor_id, pattern = plan["opening_anchor_id"], plan["sentence_pattern"]
        if anchor_id is None and catalog["opening_anchors"]:
            raise TextPresentationValidationError("opening_anchor_id must be a supplied A ID")
    elif {"opening_subject", "fact_groups", "sentence_structure"} <= set(plan):
        subject = plan["opening_subject"]
        options = [item for item in catalog["opening_anchors"] if _subject_words(item["label"]) == _subject_words(subject)]
        if options:
            anchor_id = options[0]["anchor_id"]
        elif not catalog["opening_anchors"] and isinstance(subject, str) and subject.strip():
            anchor_id = None  # Older direct callers without triple terms.
        else:
            raise TextPresentationValidationError("opening_subject must be one supplied subject/object phrase, not a full sentence")
        pattern = plan["sentence_structure"]
    else:
        raise TextPresentationValidationError("Missing plan fields: " + ", ".join(sorted(new_fields - set(plan))))
    if anchor_id is not None:
        if not isinstance(anchor_id, str):
            raise TextPresentationValidationError("opening_anchor_id must be a supplied A ID")
        anchor_id = anchor_id.strip().strip("`").upper()
        if anchor_id not in {item["anchor_id"] for item in catalog["opening_anchors"]}:
            raise TextPresentationValidationError("Unknown opening_anchor_id: " + anchor_id)
    groups = plan["fact_groups"]
    allowed = {fact["fact_id"] for fact in facts if fact.get("fact_id")}
    if not isinstance(groups, list) or not groups or any(not isinstance(group, list) or not group for group in groups):
        raise TextPresentationValidationError("fact_groups must be nonempty lists of supplied fact IDs")
    normalized = []
    for group in groups:
        if any(not isinstance(ref, str) for ref in group):
            raise TextPresentationValidationError("fact_groups must contain string fact IDs")
        normalized.append([catalog["fact_id_map"].get(ref.strip().upper(), ref.strip()) for ref in group])
    order = [ref for group in normalized for ref in group]
    if not allowed or len(order) != len(set(order)) or set(order) != allowed:
        raise TextPresentationValidationError("fact_groups must contain EVERY shared fact ID exactly once; allowed: "
                                             + ", ".join(sorted(allowed)))
    if "fact_order" in plan and plan["fact_order"] != order:
        raise TextPresentationValidationError("Legacy fact_order must match fact_groups; omit redundant fact_order")
    if anchor_id is not None:
        anchor = next(item for item in catalog["opening_anchors"] if item["anchor_id"] == anchor_id)
        if not set(normalized[0]) & set(anchor["fact_ids"]):
            raise TextPresentationValidationError("The opening anchor must occur in the first fact group")
    result = {"opening_anchor_id": anchor_id, "fact_groups": normalized,
              "sentence_pattern": normalize_sentence_pattern(pattern)}
    if anchor_id is None:
        result["opening_subject"] = plan["opening_subject"]
    return result


def compact_text_plan(plan):
    keys = (("opening_anchor_id", "fact_groups", "sentence_pattern") if "opening_anchor_id" in plan else
            ("opening_subject", "fact_groups", "sentence_structure"))
    return {key: plan[key] for key in keys if key in plan}


def validate_text_plan(plan, facts, previous):
    normalized = normalize_text_plan(plan, facts)
    repeated = []
    for index, old in enumerate(previous):
        try:
            if normalize_text_plan(old, facts) == normalized:
                repeated.append(index)
        except TextPresentationValidationError:
            continue
    return {"normalized_plan": normalized, "fact_ids_checked": [ref for group in normalized["fact_groups"] for ref in group],
            "previous_plans_checked": len(previous), "repeated_plan_indices": repeated,
            "advisory": "Similar plan: realize a different body; actual expression checks decide acceptance" if repeated else None}


def plan_opening_subject(plan, facts=()):
    if plan.get("opening_subject"):
        return plan["opening_subject"]
    return next((item["label"] for item in text_plan_catalog(facts)["opening_anchors"]
                 if item["anchor_id"] == plan.get("opening_anchor_id")), "")


def validate_text_realization(text, plan, facts=()):
    """Allow explicit name formatting; report genuine deviations for the body checks."""
    subject = plan_opening_subject(plan, facts)
    expected, actual = _subject_words(subject), _subject_words(text)
    realized = bool(expected) and actual[:len(expected)] == expected
    return {"opening_subject_checked": subject, "opening_subject_realized": realized,
            "advisory": None if realized else "Opening differs from plan; inspect actual body diversity and factual scope",
            "method": "surface anchor match; not a semantic or grammatical proof"}
