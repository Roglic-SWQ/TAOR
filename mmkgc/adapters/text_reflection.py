"""Apply model-written, source-bound text patches without rewriting correct spans."""
from __future__ import annotations

from collections.abc import Mapping
import json
import re


TEXT_EDIT_VERSION = "source_bound_text_edits_v3"


def operation_id(operation):
    return operation.get("check_id") or operation.get("claim_id")


def prose_correction(operation):
    # S/R/O already specifies the relationship direction. Showing the graph's
    # in/out bookkeeping tempted the generator to write "out of entity scope".
    correction = {key: operation[key] for key in ('action', 'subject', 'relation', 'object',
                   'observation_scope', 'image_observation') if key in operation}
    image = operation.get('image_observation')
    if image:
        correction.update(subject=image['observed_subject'], relation=image['relation'], object=image['object'])
    return correction


def _legacy_patch_schema(operations, facts):
    ids = [operation_id(item) for item in operations]
    fact_ids = [item["fact_id"] for item in facts if isinstance(item, Mapping) and item.get("fact_id")]
    fact_type = {"type": "string", "enum": fact_ids} if fact_ids else {"type": "string"}
    return {"type": "object", "additionalProperties": False, "required": ["edits"], "properties": {
        "edits": {"type": "array", "minItems": 1, "maxItems": max(1, len(ids) * 2), "items": {
            "type": "object", "additionalProperties": False,
            "required": ["issue_ids", "action", "before", "after", "fact_ids"], "properties": {
                "issue_ids": {"type": "array", "minItems": 1, "uniqueItems": True,
                              "items": {"type": "string", "enum": ids}},
                "action": {"enum": ["add", "replace", "remove"]},
                "before": {"type": "string"}, "after": {"type": "string"},
                "fact_ids": {"type": "array", "uniqueItems": True, "items": fact_type,
                             **({"maxItems": 0} if not fact_ids else {})},
            }}}}}


def patch_groups(previous, operations, preservation_targets=()):
    """Fix the source span/action in code; the model supplies only replacement prose."""
    groups, additions = [], []
    sentences = [(match.start(), match.end()) for match in re.finditer(r"\S[\s\S]*?(?:[.!?](?=\s|$)|$)", previous)]
    for operation in operations:
        if operation['action'] == 'add':
            additions.append(operation)
            continue
        quote = operation.get('quote') or operation['observed']
        if quote not in previous:
            quotes = [entry[5:].strip() for entry in operation.get('evidence', []) if entry.startswith('text:')]
            quote = next((value for value in quotes if value and value in previous), quote)
        start = previous.find(quote)
        if start < 0 or previous.find(quote, start + 1) >= 0:
            raise ValueError('The original repair assertion cannot be uniquely located')
        end = start + len(quote)
        # A scope fix may need to replace the sentence subject, not only a
        # quoted noun phrase. Keep overlapping issues in one coherent edit.
        if operation['action'] != 'remove':
            touching = [(left, right) for left, right in sentences if left < end and right > start]
            start, end = min(left for left, _ in touching), max(right for _, right in touching)
        merged = [group for group in groups if start < group['end'] and end > group['start']]
        ops = [operation]
        for group in merged:
            start, end = min(start, group['start']), max(end, group['end'])
            ops.extend(group['operations'])
            groups.remove(group)
        groups.append({'start': start, 'end': end, 'operations': ops})
    # A missing relationship gets its own short output slot. An omnibus
    # addition encouraged the small generator to recite the whole description.
    for operation in additions:
        groups.append({'start': len(previous), 'end': len(previous), 'operations': [operation]})
    result = []
    for index, group in enumerate(sorted(groups, key=lambda item: (item['start'], item['end'])), 1):
        ops = group['operations']
        before = previous[group['start']:group['end']]
        preserve = [item for item in preservation_targets
                    if before and item.get('quote') and (item['quote'] in before or before in item['quote'])
                    and item.get('check_id') not in {operation_id(op) for op in ops}]
        result.append({'edit_id': f'edit_{index}', 'issue_ids': [operation_id(item) for item in ops],
            'action': 'add' if group['start'] == group['end'] else 'remove' if all(item['action'] == 'remove' for item in ops) else 'replace',
            'before': before, 'preserve': preserve,
            'fact_ids': sorted({item['fact_id'] for item in ops if item.get('fact_id')}),
            'requirements': [item.get('expected', item.get('observed')) for item in ops],
            'corrections': [prose_correction(item) for item in ops],
            'instruction': ('Correct the named entity relationship from the structured correction; the original '
                            'sentence assigns it to the wrong image/person. Use the named work/person from subject/object '
                            'instead of calling it the image. Preserve every listed preserve fact, keeping supplied-image '
                            'observations about their own view. Do not retain the wrong attribution.'
                            if any(item['action'] == 'correct_scope' and item.get('assertion_scope') == 'entity' for item in ops) else
                            'Keep these observations explicitly about the supplied image view, not the work itself; '
                            'preserve distinct original_image_refs as separate views.'
                            if any(item['action'] == 'correct_scope' for item in ops) else
                            'State each required relationship explicitly in natural English, preserving all named participants.')})
    return result


def patch_schema(operations, facts, previous=None, preservation_targets=()):
    if previous is None:
        return _legacy_patch_schema(operations, facts)
    groups = patch_groups(previous, operations, preservation_targets)
    return {'type': 'object', 'additionalProperties': False, 'required': ['edits'], 'properties': {
        'edits': {'type': 'object', 'additionalProperties': False, 'required': [g['edit_id'] for g in groups],
                  'properties': {g['edit_id']: {'type': 'string',
                      'maxLength': max(512, len(g['before']) * 2 + 240 * len(g['requirements']))}
                                 for g in groups}}}}


def validate_repair_prose(text):
    """Catch literal loops and editor chatter, never similarity between facts."""
    normalized = lambda value: ' '.join(re.findall(r'\w+', value.casefold()))
    sentences = [normalized(m.group()) for m in re.finditer(r'\S[\s\S]*?(?:[.!?](?=\s|$)|$)', text)]
    seen = set()
    for sentence in sentences:
        if len(sentence.split()) >= 5:
            if sentence in seen:
                raise ValueError('Text repair contains a repeated complete sentence')
            seen.add(sentence)
    words = normalized(text).split()
    for size in range(6, min(32, len(words) // 3) + 1):
        for start in range(len(words) - size * 3 + 1):
            chunk = words[start:start + size]
            if chunk == words[start + size:start + 2 * size] == words[start + 2 * size:start + 3 * size]:
                raise ValueError('Text repair contains a repeated prose loop')
    if re.search(r'(?im)^\s*(?:here is (?:the|your) (?:revised|corrected)|'
                 r'(?:revised|corrected) (?:text|description)\s*:|'
                 r'(?:i (?:have|will)|we (?:must|need to)) (?:preserv|repair|rewrit|correct)|'
                 r'(?:preserve|keep) (?:all |the )?(?:previously verified|other correct) (?:facts|content))', text):
        raise ValueError('Text repair contains editing instructions instead of description prose')
    if re.search(r'\b(?:in|out of|within|under) (?:the )?(?:entity|assertion|observation) scope\b|'
                 r'\b(?:assertion_scope|verification_mode|original_image_refs|check_id|fact_id)\b', text, re.I):
        raise ValueError('Text repair leaked internal fields into description prose')


def apply_text_patch(raw, previous, operations, facts):
    from jsonschema import Draft202012Validator

    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    payload = json.loads(text)
    if isinstance(payload, dict) and isinstance(payload.get('edits'), dict):
        errors = list(Draft202012Validator(patch_schema(operations, facts, previous)).iter_errors(payload))
        if errors:
            raise ValueError('Invalid text edit: ' + errors[0].message)
        payload = {'edits': [{key: group[key] for key in ('issue_ids', 'action', 'before', 'fact_ids')} |
                            {'after': payload['edits'][group['edit_id']]}
                            for group in patch_groups(previous, operations)]}
    errors = list(Draft202012Validator(_legacy_patch_schema(operations, facts)).iter_errors(payload))
    if errors:
        raise ValueError("Invalid text edit: " + errors[0].message)
    by_id = {operation_id(item): item for item in operations}
    covered, replacements, additions = set(), [], []
    for edit in payload["edits"]:
        requested = [by_id[issue] for issue in edit["issue_ids"]]
        action, before, after = edit["action"], edit["before"], edit["after"]
        validate_repair_prose(after)
        if after.strip() and not re.search(r'[.!?][\"\u201d\u2019\x27)]*$', after.strip()):
            after = after.rstrip() + '.'
            edit['after'] = after
        allowed = {"add" if item["action"] == "add" else "remove" if item["action"] == "remove" else "replace"
                   for item in requested}
        if allowed != {action} and not (action == 'replace' and allowed <= {'replace', 'remove'}):
            raise ValueError("Patch action does not match the requested repair")
        required = {item["fact_id"] for item in requested if item.get("fact_id")}
        if not required <= set(edit["fact_ids"]):
            raise ValueError("Patch must cite each repaired relationship's own source fact")
        if action != "remove" and not after.strip():
            raise ValueError("An addition or replacement needs nonempty text")
        if action == "remove" and after:
            raise ValueError("A removal must have an empty replacement")
        if not before and action != "add":
            raise ValueError("A replacement/removal requires a unique original span")
        if before:
            start = previous.find(before)
            if start < 0 or previous.find(before, start + 1) >= 0:
                raise ValueError("Patch before must match one unique contiguous original span")
            end = start + len(before)
            for item in requested:
                if item["action"] == "correct_scope" and not (item["quote"] in before or before in item["quote"]):
                    raise ValueError("Scope correction must edit its actual quoted assertion")
        else:
            start = end = len(previous)
        if action == "add":
            words = lambda value: ' '.join(re.findall(r'\w+', value.casefold()))
            addition = words(after)
            for match in re.finditer(r'\S[\s\S]*?(?:[.!?](?=\s|$)|$)', previous):
                sentence = words(match.group())
                if len(sentence.split()) >= 8 and sentence in addition:
                    raise ValueError('An addition must contain only new material, not repeat an existing sentence')
            additions.append((end, after.strip()))
        else:
            # A replacement may retain its own sentence, but must not copy
            # untouched sentences into every replacement slot.
            words = lambda value: ' '.join(re.findall(r'\w+', value.casefold()))
            replacement = words(after)
            for match in re.finditer(r'\S[\s\S]*?(?:[.!?](?=\s|$)|$)', previous):
                sentence = words(match.group())
                if (len(sentence.split()) >= 8 and match.group() not in before
                        and sentence in replacement):
                    raise ValueError('A replacement must not repeat an untouched sentence')
            if any(start < right and end > left for left, right, _ in replacements):
                raise ValueError("Combine overlapping edits into one patch with all relevant issue_ids")
            replacements.append((start, end, after))
        covered.update(edit["issue_ids"])
    if covered != set(by_id):
        raise ValueError("Patch must explicitly address every requested issue")
    if any(left < anchor < right for anchor, _ in additions for left, right, _ in replacements):
        raise ValueError("Insertion anchor cannot be inside another replaced span")
    edits = list(replacements)
    for anchor in sorted({anchor for anchor, _ in additions}):
        value = " ".join(value for position, value in additions if position == anchor)
        prefix = " " if anchor and not previous[anchor - 1].isspace() else ""
        suffix = " " if anchor < len(previous) and not previous[anchor].isspace() else ""
        edits.append((anchor, anchor, prefix + value + suffix))
    revised = previous
    for start, end, replacement in sorted(edits, key=lambda item: (item[0], item[1]), reverse=True):
        revised = revised[:start] + replacement + revised[end:]
    validate_repair_prose(revised)
    return revised.strip(), payload["edits"]
