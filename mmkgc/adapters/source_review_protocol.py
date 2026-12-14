"""Small source review responses with program-owned, exact sentence spans."""
from copy import deepcopy
import re

DECISIONS = {"supported", "not_supported", "contradicted", "insufficient_evidence"}


def sentence_catalog(text):
    from mmkgc.adapters.source_text_triples import _sentence_ends
    ends = set(_sentence_ends(text))
    ends.update(m.end() for m in re.finditer(r"\n|\\n", text))
    ends.add(len(text))
    result, start = [], 0
    for end in sorted(ends):
        raw = text[start:end]
        left = start + len(raw) - len(raw.lstrip())
        right = end - (len(raw) - len(raw.rstrip()))
        if left < right:
            result.append({"sentence_id": f"s{len(result) + 1}", "text": text[left:right],
                           "char_start": left, "char_end": right})
        start = end
    return result


def compact_review(value, text):
    """Validate decisions without synthesizing boolean checks or source quotes."""
    if not isinstance(value, dict) or set(value) != {"decision", "evidence_sentence_ids", "reason"}:
        raise ValueError("Return exactly decision, evidence_sentence_ids (array of sentence IDs), reason")
    result = deepcopy(value)
    decision, refs = result["decision"], result["evidence_sentence_ids"]
    if not isinstance(decision, str) or decision not in DECISIONS:
        raise ValueError("decision must be supported, not_supported, contradicted or insufficient_evidence")
    if not isinstance(result["reason"], str) or not result["reason"].strip():
        raise ValueError("reason must be a nonempty explanation grounded in the original source")
    catalog = {item["sentence_id"]: item for item in sentence_catalog(text)}
    if (not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs)
            or len(refs) != len(set(refs)) or not set(refs) <= catalog.keys()):
        raise ValueError("evidence_sentence_ids must be distinct supplied sentence IDs: " + ", ".join(catalog))
    if decision in {"supported", "contradicted"} and not refs:
        raise ValueError("supported/contradicted requires at least one original source sentence ID")
    return result, [deepcopy(catalog[ref]) for ref in refs]


def normalize_legacy_checks(value, names):
    """Accept only lossless legacy list forms; never infer missing booleans."""
    if isinstance(value, dict):
        return deepcopy(value)
    if not isinstance(value, list):
        raise ValueError("checks must be a boolean object")
    checks = {}
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Each legacy check must be an object")
        if set(item) <= {"check", "result", "quote", "reason"} and {"check", "result"} <= item.keys():
            key, result = item["check"], item["result"]
        else:
            keys = set(item) & set(names)
            if len(keys) != 1 or set(item) - keys - {"reason", "quote"}:
                raise ValueError("Legacy check has unknown or ambiguous fields")
            key = next(iter(keys))
            result = item[key]
        if not isinstance(key, str) or key not in names or key in checks or type(result) is not bool:
            raise ValueError("Legacy checks need unique known names and explicit boolean results")
        checks[key] = result
    if set(checks) != set(names):
        raise ValueError("Missing checks: " + ", ".join(sorted(set(names) - checks.keys())))
    return checks
