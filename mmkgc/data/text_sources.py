"""Conservative checks before an exported abstract replaces source metadata."""
from __future__ import annotations

import re
import unicodedata


def _words(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold().replace("_", " ")))


def _work_kind(text):
    # A narrow source-selection signal, not the downstream entity type schema.
    # Biography role phrases must never be mistaken for creative works.
    head = re.split(r"\b(?:by|directed|written|starring|featuring)\b", text, maxsplit=1, flags=re.I)[0]
    if re.search(r"\b(?:actor|actress|director|producer|writer|singer|rapper|musician)\b", head, re.I):
        return None
    match = re.search(r"\b(song|single|album|novel|film|movie)\b", head, re.I)
    if not match:
        return None
    return {"single": "song", "movie": "film"}.get(match.group(1).casefold(), match.group(1).casefold())


def text_source_issue(text, label, aliases=(), *, short_description=""):
    """Reject explicit disambiguation and clearly different opening subjects.

    A different name alone is insufficient: full names and aliases routinely
    differ from labels. Require an additional explicit work-category conflict
    with the short source. Other cases keep their semantic identity review.
    """
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if re.search(r"\bmay\s+(?:also\s+)?refer\s+to\s*:|\bdisambiguation\s+page\b", text[:500], re.I):
        return "disambiguation"
    names = [label, *(aliases if isinstance(aliases, (list, tuple)) else [])]
    names = [_words(name) for name in names if isinstance(name, str) and name.strip()]
    normalized = " " + _words(text) + " "
    if any(" " + name + " " in normalized for name in names):
        return None
    # Only a named leading definition can establish a mismatch. Never infer a
    # type or reject a nameless short definition from keyword overlap alone.
    match = re.match(r"^[\s\"'“‘]*(.{1,160}?)\s+(?:is|was|are|were)\s+", text)
    if match:
        subject = match.group(1).strip(" \"'“”‘’")
        expected = _work_kind(short_description)
        observed = _work_kind(text[match.end():])
        if (subject[:1].isupper() and _words(subject) not in {"it", "this", "he", "she", "they"}
                and not re.match(r"^(?:a|an|the|these|those)\b", subject, re.I)
                and expected is not None and observed is not None and expected != observed):
            return "different_opening_subject"
    return None
