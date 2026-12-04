"""Carry a source-bound expression goal through prompt rewriting and compression."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache


@lru_cache(maxsize=8)
def _image_tokenizer(path):
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained(path, local_files_only=True)


def validate_image_token_budget(prompt, tokenizer_dirs):
    """Prevent silent SDXL truncation after a goal survived the JSON contract."""
    audits = []
    for directory in tokenizer_dirs or ():
        tokenizer = _image_tokenizer(str(directory))
        count = len(tokenizer.encode(prompt, truncation=False, verbose=False))
        limit = tokenizer.model_max_length
        if count > limit:
            raise ValueError(f"positive_prompt exceeds SDXL tokenizer limit {limit}: {count} tokens; shorten style/biography, put the exact expression goal FIRST, and retain it verbatim")
        audits.append({"tokenizer": str(directory), "token_count": count, "max_tokens": limit})
    return audits


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def expression_prompt_contract(feedback):
    if not feedback or feedback.get("reflection_kind") != "expression":
        return None
    target = feedback.get("expression_target") or {}
    detail = target.get("visual_detail", "").strip()
    edit = target.get("visual_edit", "").strip()
    quote = target.get("source_quote", "").strip()
    if not detail or not edit or _normalized(detail) not in _normalized(quote):
        raise ValueError("expression prompt requires a source-bound visual detail and edit")
    text_edit = bool(re.search(r"\b(label|lettering|text|credit|title|year|name|surname|date|typography|legible|readable)\b", edit, re.I))
    required = [detail]
    # A quoted instruction cannot authorize text absent from the bound source.
    for value in re.findall(r'["“]([^"”]+)["”]', edit):
        if _normalized(value) in _normalized(quote) and value not in required:
            required.append(value)
    return {"version": "expression_prompt_contract_v1", "check_id": target["check_id"],
            "kind": "text" if text_edit else "visual_detail", "required_details": required,
            "visual_edit": edit, "preserve": list(feedback.get("preserve") or [])}


def validate_expression_prompt(prompt, feedback):
    """Fail before image generation if a rewrite drops the concrete goal."""
    contract = expression_prompt_contract(feedback)
    if contract is None:
        return None
    normalized = _normalized(prompt)
    for detail in contract["required_details"]:
        value = _normalized(detail)
        if not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", normalized):
            raise ValueError(f"expression goal omitted from positive_prompt: {detail!r}; retain the exact goal while shortening")
    if contract["kind"] == "text" and not re.search(
            r"\b(readable|legible|lettering|printed|label|text|typeset|typography)\b", normalized):
        raise ValueError("expression text goal requires an explicit readable text/label instruction, not only a name or relation")
    if contract["kind"] == "text":
        for detail in contract["required_details"]:
            quoted = re.search(r'''["'“‘]\s*''' + re.escape(_normalized(detail)) + r'''\s*["'”’]''', normalized)
            if quoted is None:
                raise ValueError(f"expression text goal must be quoted as exact printed wording: {detail!r}")
    return {**contract, "status": "passed"}


def expression_prompt_rules(feedback):
    contract = expression_prompt_contract(feedback)
    if contract is None:
        return ""
    return (
        "This is a bounded expression edit. Put the concrete edit goal FIRST in positive_prompt. "
        "Keep EVERY required_details value verbatim in positive_prompt; "
        "shorten rendering/style filler first, never the visual goal. Apply visual_edit and preserve the "
        "original subject and existing supported content. "
        + ("Explicitly request readable printed text and enclose EACH required_details value in quotes as exact wording. This approved "
           "source-bound annotation overrides the general no-readable-label rule ONLY for this goal. "
           "A generated annotation illustrates source knowledge; it is not independent historical evidence. "
           if contract["kind"] == "text" else "")
        + "Do not substitute a portrait, a related scene, or a vague association for the specified edit.\n"
    )
