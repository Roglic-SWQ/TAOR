"""Expression-copy checks for alternatives that deliberately share their facts.

Similarity and structure signals are diagnostics. Shared facts, short clauses,
synonyms and reordered sentences do not by themselves justify rejection.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import re
import unicodedata

TEXT_DUPLICATE_POLICY = "grounded_text_duplicates_v2"
_TOKEN = re.compile(r"\w+", re.UNICODE)
_VERBS = set(("is are was were be been being has have had features feature includes include "
              "consists comprises contains forms defines marks serves plays play stars star "
              "directed directs produced produces wrote writes portrays leads lead belongs "
              "joined joins affiliated located known released born made built written held helmed "
              "portrayed starring featuring").split())
_PARTICIPLES = {"made", "built", "born", "known", "written", "held", "seen", "shown", "shot"}
_ARTICLES = {"a", "an", "the"}


def normalized_words(text):
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    value = re.sub(r"^\s*(?:candidate|text|version)\s*[_:#-]?\s*\d+\s*[:.)-]?", "", value)
    return _TOKEN.findall(value)


def _names(facts, label):
    values = [label] if label else []
    for fact in facts:
        if fact.get("subject"):
            values.append(str(fact["subject"]))
        obj = str(fact.get("object", ""))
        # Do not classify ordinary lower-case attribute phrases as names.
        if obj and any(word[:1].isupper() for word in obj.split() if word.casefold() not in _ARTICLES):
            values.append(obj)
    phrases = {tuple(normalized_words(value.replace("_", " "))) for value in values}
    phrases = {phrase for phrase in phrases if phrase and len(phrase) <= 16}
    return sorted(phrases, key=lambda phrase: (-len(phrase), phrase))


def _expression(text, names):
    """Collapse supplied names, downweight anchors; never edit the saved body."""
    words = normalized_words(text)
    output, index = [], 0
    while index < len(words):
        name = next((name for name in names if tuple(words[index:index + len(name)]) == name), None)
        if name is not None:
            output.append("@" + "_".join(name))
            index += len(name)
        else:
            word = words[index]
            output.append("#" + word if any(ch.isdigit() for ch in word) else word)
            index += 1
    return output


def _weight(word):
    return .15 if word.startswith(("@", "#")) else 1.0


def _canonical_lists(words):
    result, index = [], 0
    while index < len(words):
        if not words[index].startswith("@"):
            result.append(words[index]); index += 1
            continue
        end, names = index + 1, [words[index]]
        while end < len(words):
            if words[end].startswith("@"):
                names.append(words[end]); end += 1
            elif words[end] in {"and", "or"} and end + 1 < len(words) and words[end + 1].startswith("@"):
                names.append(words[end + 1]); end += 2
            else:
                break
        result.extend(sorted(names))
        index = end
    return result


def _sentences(text):
    return [part for part in re.split(r"[.!?;]+(?:\s+|$)", text) if normalized_words(part)]


def _structure(text, names):
    expressions = [_expression(sentence, names) for sentence in _sentences(text)]
    subjects, voices, groups = [], [], []
    relative = []
    for words in expressions:
        predicate = next((i for i, word in enumerate(words)
                          if word in _VERBS or (not word.startswith(("@", "#")) and word.endswith("ed"))), None)
        before = words[:predicate] if predicate is not None else []
        anchors = sorted(set(word for word in before if word.startswith("@")))
        # A long unparsed prefix is not evidence of a changed grammatical subject.
        subject = anchors or ([word for word in before if word not in _ARTICLES]
                              if 0 < len(before) <= 5 else [])
        subjects.append(subject)
        passive = any(word in {"is", "are", "was", "were", "be", "been"}
                      and any(tail.endswith("ed") or tail in _PARTICIPLES for tail in words[i + 1:i + 4])
                      for i, word in enumerate(words))
        voices.append("passive" if passive else "active_or_other")
        groups.append(sorted(set(word for word in words if word.startswith("@"))))
        relative.append(any(word in {"who", "whose", "which", "whom"} for word in words))
    return {"subjects": subjects, "voices": voices, "anchor_groups": groups, "relative_clauses": relative}


def _structure_changes(current, previous):
    changes = []
    if current["subjects"] and previous["subjects"] and current["subjects"][0] and previous["subjects"][0]:
        if current["subjects"][0] != previous["subjects"][0]:
            changes.append("opening_subject")
    if set(current["voices"]) != set(previous["voices"]):
        changes.append("voice")
    if any(current["relative_clauses"]) != any(previous["relative_clauses"]):
        changes.append("relative_clause")
    # Splitting or joining supported anchors is only a weak grouping signal.
    old = sorted(group for group in previous["anchor_groups"] if group)
    new = sorted(group for group in current["anchor_groups"] if group)
    if old and new and old != new:
        changes.append("anchor_grouping")
    return changes


def _predicate_skeleton(words):
    return ["<predicate>" if word in _VERBS - {"is", "are", "was", "were", "be", "been", "being"}
            or (not word.startswith(("@", "#")) and word.endswith("ed")) else word for word in words]


def _reused_spans(text, previous):
    current = list(_TOKEN.finditer(text))
    earlier = list(_TOKEN.finditer(previous))
    matcher = SequenceMatcher(None, [m.group().casefold() for m in current],
                              [m.group().casefold() for m in earlier], autojunk=False)
    spans = []
    for block in sorted(matcher.get_matching_blocks(), key=lambda block: -block.size):
        if block.size < 3:
            continue
        spans.append({"current": text[current[block.a].start():current[block.a + block.size - 1].end()],
                      "previous": previous[earlier[block.b].start():earlier[block.b + block.size - 1].end()],
                      "word_count": block.size})
        if len(spans) == 5:
            break
    return spans


def _only_generic_padding(shorter, longer):
    """Recognize a whole copied body surrounded only by a small, explicit filler vocabulary.

    Unknown additions may express a missing selected fact, so leave those to
    factual scoring rather than interpreting containment as copying.
    """
    if not shorter or len(longer) <= len(shorter):
        return False
    filler = re.compile(r"(?:(?:it|this|the entity) is (?:a|an) "
                        r"(?:film|movie|building|person|entity|football club)|"
                        r"this is (?:a|an) (?:film|movie|building|person|entity)|"
                        r"in summary|in conclusion|overall|these are the known facts)")
    for index in range(len(longer) - len(shorter) + 1):
        if longer[index:index + len(shorter)] != shorter:
            continue
        padding = " ".join(longer[:index] + longer[index + len(shorter):])
        if filler.fullmatch(padding):
            return True
    return False


def analyze_text_duplicates(text, previous, *, source_facts=(), entity_label=""):
    names = _names(source_facts, entity_label)
    words, expression = normalized_words(text), _expression(text, names)
    structure = _structure(text, names)
    comparisons = []
    for index, old in enumerate(previous):
        other, other_expression = normalized_words(old), _expression(old, names)
        matcher = SequenceMatcher(None, expression, other_expression, autojunk=False)
        blocks = matcher.get_matching_blocks()
        matched = sum(_weight(word) for block in blocks for word in expression[block.a:block.a + block.size])
        size, old_size = sum(map(_weight, expression)), sum(map(_weight, other_expression))
        sequence = 2 * matched / (size + old_size) if size + old_size else 1.0
        common, union = set(expression) & set(other_expression), set(expression) | set(other_expression)
        overlap = sum(map(_weight, common)) / sum(map(_weight, union)) if union else 1.0
        containment = matched / min(size, old_size) if min(size, old_size) else 0.0
        # Coverage of copied four-token phrases; name-only spans carry little weight.
        def coverage(left, right):
            ngrams = {tuple(right[i:i + 4]) for i in range(max(0, len(right) - 3))}
            positions = set()
            for i in range(max(0, len(left) - 3)):
                if tuple(left[i:i + 4]) in ngrams and any(_weight(w) == 1 for w in left[i:i + 4]):
                    positions.update(range(i, i + 4))
            total = sum(map(_weight, left))
            return sum(_weight(left[i]) for i in positions) / total if total else 0.0
        phrase_copy = max(coverage(expression, other_expression), coverage(other_expression, expression))
        old_structure = _structure(old, names)
        changes = _structure_changes(structure, old_structure)
        same_bag = Counter(words) == Counter(other)
        same_sentences = Counter(tuple(normalized_words(s)) for s in _sentences(text)) == Counter(
            tuple(normalized_words(s)) for s in _sentences(old))
        list_only = bool(names) and _canonical_lists(expression) == _canonical_lists(other_expression)
        smaller, larger = sorted((words, other), key=len)
        whole_body_reused = (len(smaller) >= 8 and len(smaller) / len(larger) >= .65
                            and any(larger[i:i + len(smaller)] == smaller
                                    for i in range(len(larger) - len(smaller) + 1)))
        same_skeleton = _predicate_skeleton(expression) == _predicate_skeleton(other_expression)
        decision, reason = "distinct", "different_expression"
        if words == other:
            decision, reason = "duplicate", "same_words"
        elif _only_generic_padding(smaller, larger):
            decision, reason = "duplicate", "expanded_or_shortened_copy"
        advisory = (sequence >= .68 and overlap >= .55 or phrase_copy >= .65 or
                    same_bag or same_sentences or list_only or same_skeleton or whole_body_reused)
        comparisons.append({"previous_index": index, "decision": decision, "reason": reason,
            "similarity_advisory": bool(advisory),
            "metrics": {"weighted_sequence": round(sequence, 6), "weighted_word_overlap": round(overlap, 6),
                        "shorter_containment": round(containment, 6), "copied_phrase_coverage": round(phrase_copy, 6),
                        "same_word_multiset": same_bag},
            "actual_structure": {"current": structure, "previous": old_structure, "changes": changes},
            "reused_spans": _reused_spans(text, old)})
    report = {"policy_version": TEXT_DUPLICATE_POLICY, "comparisons": comparisons,
              "protected_name_phrases": [" ".join(name) for name in names],
              "structure_method": "English surface heuristics; similarity and model review are advisory"}
    return summarize_text_duplicates(report)


def summarize_text_duplicates(report):
    for decision in ("duplicate",):
        hit = next((item for item in report["comparisons"] if item["decision"] == decision), None)
        if hit:
            report.update(status=decision, reason=hit["reason"], duplicate_index=hit["previous_index"])
            return report
    report.update(status="distinct", reason="different_expression", duplicate_index=None)
    return report


def apply_duplicate_review(report, response, text, previous):
    """Require a complete pairwise verdict and literal evidence from both bodies."""
    pending = {item["previous_index"]: item for item in report["comparisons"]
               if item.get("similarity_advisory") and item["decision"] != "duplicate"}
    names = [tuple(name.split()) for name in report.get("protected_name_phrases", [])]
    if not isinstance(response, dict) or set(response) != {"comparisons"} or not isinstance(response["comparisons"], list):
        raise ValueError("Duplicate review must return a comparisons list")
    found, validated = set(), []
    for verdict in response["comparisons"]:
        short_fields = {"previous_index", "decision", "reason", "aspect", "current_quote", "previous_quote"}
        if isinstance(verdict, dict) and set(verdict) == short_fields:
            evidence = {"current": verdict["current_quote"], "previous": verdict["previous_quote"]}
            if verdict["decision"] == "duplicate" and verdict["aspect"] == "copy":
                verdict = {**{key: verdict[key] for key in ("previous_index", "decision", "reason")},
                           "reused_spans": [evidence], "structural_differences": []}
            elif verdict["decision"] == "distinct" and verdict["aspect"] in {"subject", "voice", "clause_structure", "fact_grouping"}:
                verdict = {**{key: verdict[key] for key in ("previous_index", "decision", "reason")},
                           "reused_spans": [], "structural_differences": [{**evidence, "aspect": verdict["aspect"]}]}
        if not isinstance(verdict, dict) or set(verdict) != {"previous_index", "decision", "reason", "reused_spans", "structural_differences"}:
            raise ValueError("Duplicate review has invalid verdict fields")
        index = verdict["previous_index"]
        if type(index) is not int or index not in pending or index in found:
            raise ValueError("Duplicate review has an unknown or repeated previous_index")
        found.add(index)
        decision = verdict["decision"]
        if decision not in {"duplicate", "distinct"} or not isinstance(verdict["reason"], str) or not verdict["reason"].strip() or len(verdict["reason"]) > 600:
            raise ValueError("Duplicate review needs a concise supported decision")
        for field in ("reused_spans", "structural_differences"):
            if not isinstance(verdict[field], list) or len(verdict[field]) > 5:
                raise ValueError("Duplicate review evidence must be bounded lists")
            for evidence in verdict[field]:
                if not isinstance(evidence, dict):
                    raise ValueError("Duplicate review evidence must contain body excerpts")
                for key, body in (("current", text), ("previous", previous[index])):
                    quote = evidence.get(key)
                    if not isinstance(quote, str) or len(normalized_words(quote)) < 2 or " ".join(quote.split()) not in " ".join(body.split()):
                        raise ValueError("Duplicate review excerpt is missing or not present in the actual body")
                if field == "structural_differences":
                    if evidence.get("aspect") not in {"subject", "voice", "clause_structure", "fact_grouping"}:
                        raise ValueError("Duplicate review must name an actual structural aspect")
                    if normalized_words(evidence["current"]) == normalized_words(evidence["previous"]):
                        raise ValueError("Identical excerpts cannot prove a structural difference")
                    if evidence["aspect"] != "subject":
                        def shape(quote):
                            return ["<name>" if word.startswith("@") else "<number>" if word.startswith("#") else word
                                    for word in _expression(quote, names)]
                        if shape(evidence["current"]) == shape(evidence["previous"]):
                            raise ValueError("Names or dates alone cannot prove a changed clause or grouping")
                elif not any(_weight(word) == 1 for word in _expression(evidence["current"], names)):
                    raise ValueError("A repeated name or date alone cannot prove expression copying")
        if decision == "duplicate" and not verdict["reused_spans"]:
            raise ValueError("A duplicate verdict must point to reused body fragments")
        if decision == "distinct" and not verdict["structural_differences"]:
            raise ValueError("A distinct verdict must demonstrate a concrete structural difference")
        validated.append((pending[index], verdict))
    if found != set(pending):
        raise ValueError("Duplicate review must judge EVERY requested pair")
    # Apply atomically only after the complete response has passed validation.
    for item, verdict in validated:
        # A short reused fragment cannot turn a valid paraphrase into a hard copy.
        item.update(model_review=verdict, review_disposition="advisory")
    return summarize_text_duplicates(report)
