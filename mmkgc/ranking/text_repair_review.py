"""One bounded, source-bound comparison when retained text receives a new verdict."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from mmkgc.observation import REPAIR_CONFIDENCE


REVIEW_VERSION = "text_repair_comparison_v1"
SOURCE_KEYS = ("check_id", "fact_id", "expected", "subject", "relation", "object", "direction",
               "requirement", "evidence_refs", "assertion_scope", "observation_scope", "image_observation")


def actual_quotes(check, body):
    quotes = [(check.get('assertion') or {}).get('quote', '')]
    quotes += [value[5:].strip() for value in check.get('evidence', []) if value.startswith('text:')]
    return list(dict.fromkeys(q for q in quotes if q and q in body))


def retained_verdict_conflicts(original, revised):
    """Retained wording is a reason to review, never proof of semantic equality."""
    before = original.get('generated_content', {}).get('value', '')
    after = revised.get('generated_content', {}).get('value', '')
    checked = {c['check_id']: c for c in (revised.get('observation') or {}).get('fact_checks', [])}
    result = []
    for old in (original.get('observation') or {}).get('fact_checks', []):
        new = checked.get(old['check_id'], {})
        if (old.get('status') != 'supported' or old.get('verification_mode') != 'direct'
                or old.get('confidence', 0) < REPAIR_CONFIDENCE
                or (new.get('status') == 'supported' and new.get('confidence', 0) >= REPAIR_CONFIDENCE)
                or any(old.get(k) != new.get(k) for k in SOURCE_KEYS)):
            continue
        retained = [q for q in actual_quotes(old, before) if q in after]
        if retained:
            result.append({'check_id': old['check_id'], 'retained_quotes': retained})
    return result


def build_prompt(before_prompt, after_prompt, conflicts):
    requests = [json.loads(p.split('INPUT_JSON:\n', 1)[1]) for p in (before_prompt, after_prompt)]
    first, second = requests
    if first['CHECK_TARGETS'] != second['CHECK_TARGETS'] or first['EVIDENCE_BUNDLE'] != second['EVIDENCE_BUNDLE']:
        raise ValueError('Text comparison requires identical source facts and verification targets')
    comparison = {'type': 'object', 'additionalProperties': False,
        'required': ['check_id', 'verdict', 'reason', 'context_evidence'], 'properties': {
            'check_id': {'enum': [c['check_id'] for c in conflicts]},
            'verdict': {'enum': ['consistent', 'context_changed', 'unresolved']},
            'reason': {'type': 'string', 'minLength': 1},
            'context_evidence': {'type': 'object', 'additionalProperties': False,
                'required': ['a', 'b'], 'properties': {k: {'type': ['string', 'null']} for k in ('a', 'b')}}}}
    schema = {'type': 'object', 'additionalProperties': False,
        'required': ['judgments', 'comparisons'], 'properties': {
            'judgments': {'type': 'object', 'additionalProperties': False, 'required': ['a', 'b'],
                'properties': {k: r['response_schema'] for k, r in zip(('a', 'b'), requests)}},
            'comparisons': {'type': 'array', 'minItems': len(conflicts), 'maxItems': len(conflicts), 'items': comparison}}}
    # Previous scores/statuses are deliberately absent. Both bodies are judged
    # against the same evidence, without treating the old verdict as authority.
    request = {'task': REVIEW_VERSION, 'TARGET_ENTITY': first['TARGET_ENTITY'],
        'EVIDENCE_BUNDLE': first['EVIDENCE_BUNDLE'], 'CHECK_TARGETS': first['CHECK_TARGETS'],
        'DISPUTED_CHECK_IDS': [c['check_id'] for c in conflicts],
        'bodies': {k: {'CANDIDATE_TEXT': r['CANDIDATE_TEXT'], 'REPAIR_TARGETS': r.get('REPAIR_TARGETS', [])}
                   for k, r in zip(('a', 'b'), requests)}, 'response_schema': schema}
    rules = Path(__file__).with_name('prompts').joinpath('text_judge_compact_v1.txt').read_text(encoding='utf-8')
    prompt = (rules + '\nCOMPARISON REVIEW: Assess bodies a and b independently against the shared source facts. '
        'Return a complete compact judgment and four rubric scores for EACH body. The prior judgments are not supplied. '
        'For each disputed check, explain whether both bodies express the same supported/unsupported claim (consistent), '
        'changed surrounding context genuinely changes its participants, negation, reference or scope (context_changed), '
        'or the evidence cannot settle the comparison (unresolved). Unchanged quoted words alone do not prove unchanged meaning. '
        'For context_changed cite actual context from a/b and identify what changed; at least one cited span must be '
        'absent from the other body. For consistent, statuses and verification modes must agree; both supported checks '
        'need sufficient confidence. Correct an erroneous initial interpretation in BOTH bodies rather than automatically '
        'accepting the earlier or later interpretation. Preserve work/image/depicted-person distinctions. '
        'Return only the comparison response_schema JSON.\nINPUT_JSON:\n' + json.dumps(request, ensure_ascii=False))
    return prompt, schema, requests


def validate_comparisons(payload, schema, requests, results, conflicts):
    Draft202012Validator(schema).validate(payload)
    rows = payload['comparisons']
    if sorted(c['check_id'] for c in rows) != sorted(c['check_id'] for c in conflicts):
        raise ValueError('Comparison must cover each disputed check exactly once')
    bodies = [r['CANDIDATE_TEXT'] for r in requests]
    checks = [{c['check_id']: c for c in result.observation['fact_checks']} for result in results]
    for row in rows:
        cid = row['check_id']
        if row['verdict'] != 'unresolved' and any(
                c[cid]['status'] in {'uncertain', 'unverifiable'} or c[cid]['confidence'] < REPAIR_CONFIDENCE
                for c in checks):
            raise ValueError('An uncertain comparison must remain unresolved')
        if row['verdict'] == 'consistent':
            a, b = (c[cid] for c in checks)
            if (a['status'], a['verification_mode']) != (b['status'], b['verification_mode']):
                raise ValueError('Consistent comparison cannot contain different fact verdicts')
        spans = [row['context_evidence'][k] for k in ('a', 'b')]
        for body, span in zip(bodies, spans):
            if span is not None and (not span or span not in body):
                raise ValueError('Comparison context must quote actual body text')
        if row['verdict'] == 'context_changed' and not any(
                span and span not in bodies[1 - i] for i, span in enumerate(spans)):
            raise ValueError('Changed-context comparison requires evidence of an actual textual change')
    return deepcopy(rows)
