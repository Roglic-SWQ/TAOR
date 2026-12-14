"""Normalize identity transport while retaining exact original-source spans."""
from copy import deepcopy
import re


PROTOCOL = "compact_identity_json_v3"
IDENTITY_FIELDS = {"status", "identity_quote", "type_phrase"}
IDENTITY_OPTIONAL_FIELDS = {"related_mentions", "reason"}


def _span_text(text):
    chars, offsets = [], []
    for match in re.finditer(r"\s+|\S", text):
        value = match.group()
        if value.isspace():
            before = text[match.start() - 1] if match.start() else ""
            after = text[match.end()] if match.end() < len(text) else ""
            # Preserve word boundaries; ignore formatting around punctuation.
            if not (before and after and (before.isalnum() or before == "_")
                    and (after.isalnum() or after == "_")):
                continue
            value = " "
        for char in value.casefold():
            chars.append(char)
            offsets.append((match.start(), match.end()))
    return "".join(chars), offsets


def source_span(text, quote):
    """Match case/whitespace variants and return the original text and offsets.

    Words, punctuation and word boundaries must still match. This does not
    accept synonyms or paraphrases of a source quotation.
    """
    if not isinstance(quote, str) or not quote.strip():
        return None
    start = text.find(quote)
    if start >= 0:
        return quote, start, start + len(quote)
    normalized, offsets = _span_text(text)
    needle, _ = _span_text(quote)
    if not needle:
        return None
    start = normalized.find(needle)
    while start >= 0:
        first, last = offsets[start][0], offsets[start + len(needle) - 1][1]
        # A casefold expansion (such as ß -> ss) must match in full.
        if _span_text(text[first:last])[0] == needle:
            return text[first:last], first, last
        start = normalized.find(needle, start + 1)
    return None


def unwrap_response(response, required, optional=()):
    """Accept one clear response container, including echoed input templates."""
    if not isinstance(response, dict):
        raise ValueError("Return one identity result JSON object")
    required, allowed = set(required), set(required) | set(optional)
    wrappers = [(name, response[name]) for name in ("response", "result", "response_template")
                if isinstance(response.get(name), dict) and required <= set(response[name])]
    direct = required <= set(response)
    if len(wrappers) + int(direct) != 1:
        raise ValueError("Return one unambiguous identity result with fields: " + ", ".join(sorted(required)))
    if direct:
        result, audit = response, []
    else:
        name, result = wrappers[0]
        audit = [name + "_unwrapped"]
    if set(result) - allowed:
        raise ValueError("Identity result contains unexpected fields: " + ", ".join(sorted(set(result) - allowed)))
    return deepcopy(result), audit


def normalize_identity_response(text, label, response):
    result, audit = unwrap_response(response, IDENTITY_FIELDS, IDENTITY_OPTIONAL_FIELDS)
    if isinstance(result.get("status"), str):
        status = result["status"].strip().casefold()
        if status != result["status"]:
            audit.append("status_normalized")
        result["status"] = status
    if (not isinstance(result.get("status"), str)
            or result["status"] not in {"resolved", "insufficient_evidence", "conflict"}
            or any(not isinstance(result.get(key), str) for key in ("identity_quote", "type_phrase"))):
        raise ValueError("Identity result needs status, identity_quote and type_phrase strings")
    if not isinstance(result.get("reason"), str):
        result["reason"] = ""
    if result["status"] != "resolved" and not result["reason"].strip():
        raise ValueError("An unresolved identity requires a concrete reason")
    if result["status"] == "resolved":
        if not result["type_phrase"].strip():
            raise ValueError("A resolved identity requires a nonempty type_phrase")
        span = source_span(text, result["identity_quote"])
        if span is None:
            raise ValueError("identity_quote must match a contiguous original-source span; copy the source words")
        if result["identity_quote"] != span[0]:
            audit.append("identity_quote_source_normalized")
        result["identity_quote"] = span[0]
        phrase = source_span(span[0], result["type_phrase"])
        # A type may summarize the source semantically. Literal matching only
        # preserves provenance when available; absence is not a validation gate.
        if phrase is not None:
            if result["type_phrase"] != phrase[0]:
                audit.append("type_phrase_source_normalized")
            result["type_phrase"] = phrase[0]
    mentions = result.get("related_mentions", [])
    related = []
    for mention in mentions if isinstance(mentions, list) else []:
        if not isinstance(mention, dict) or not isinstance(mention.get("name"), str):
            continue
        name = mention["name"]
        if _span_text(name)[0] == _span_text(label)[0]:
            continue
        span = source_span(text, mention.get("quote"))
        matched_name = source_span(span[0], name) if span else None
        if matched_name:
            related.append({"name": matched_name[0], "quote": span[0]})
    if related != mentions:
        audit.append("related_mentions_filtered")
    result["related_mentions"] = related
    return result, audit
