"""Extraction scope, complete-sentence recovery and source-bound review reuse."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.source_text_triples import (
    resplit_text_source_batch, source_text_task, targeted_source_repair, text_source_batches,
)
from mmkgc.adapters.source_fact_validation import (
    REVIEW_SCHEMA, SourceFactValidator, require_source_fact_validation,
)
from mmkgc.stages.modeling import build_knowledge_input, KnowledgeResponseValidationError
from mmkgc.stages.semantic import StrictJsonStagePlanner
from test_triple_modeling import example


def payload(prompt):
    return json.loads(prompt.split('INPUT_JSON:\n', 1)[1])


def test_extraction_and_both_patch_tasks_hide_full_identity_audit_and_separate_current_body():
    record, coarse, _, _ = example()
    context, body = 'Museum is a museum.\n', 'It has a red facade.'
    record.existing_modalities['text'] = context + body
    inputs = build_knowledge_input(record, 'image', coarse)
    inputs['identity_grounding'] = {
        'status': 'resolved', 'target': deepcopy(inputs['entity']), 'primary_type': 'museum',
        'core_identity': record.label, 'support_review': {'quotes': ['AUDIT_ONLY_LONG_SOURCE']},
        'identity_evidence': [{'quote': 'AUDIT_ONLY_LONG_SOURCE'}],
    }
    inputs['text_extraction_batch'] = {'index': 2, 'count': 2,
        'source_char_start': len(context), 'source_char_end': len(context + body)}
    before = deepcopy(inputs)
    task = source_text_task(inputs)
    data = payload(task.prompt())
    assert data['evidence_catalog'][0]['content'] == body
    assert data['context_for_coreference'] == context
    assert set(data['identity_lock']) == {'target', 'primary_type', 'core_identity'}
    assert 'AUDIT_ONLY_LONG_SOURCE' not in task.prompt()
    bad = {'extracted_triples': [{'subject': '__TARGET__', 'relation': 'facade color', 'object': ''}],
           'uncertain_aspects': []}
    with pytest.raises(KnowledgeResponseValidationError) as caught:
        task.decode(bad)
    for review in (False, True):
        patch = targeted_source_repair(task, bad, caught.value.errors, review=review)
        data = payload(patch.prompt)
        assert data['source']['text'] == body and data['context_for_coreference'] == context
        assert 'AUDIT_ONLY_LONG_SOURCE' not in patch.prompt

    reviewed_sources = []
    validator = SourceFactValidator(task, inputs)
    triple = {'subject': '__TARGET__', 'relation': 'facade color', 'object': 'red'}

    def review_request(prompt, validate):
        data = payload(prompt)
        reviewed_sources.extend(item['text'] for item in data['source']['sentences'])
        support = next(item for item in data['source']['sentences'] if 'red facade' in item['text'])
        response = {'reviews': [{
            'claim_id': data['claims'][0]['claim_id'], 'decision': 'supported',
            'evidence_sentence_ids': [support['sentence_id']],
            'reason': 'The current source sentence establishes the facade color.',
        }]}
        return validate(response), 1, None

    validator.check({'extracted_triples': [triple]}, review_request)
    assert ''.join(reviewed_sources) == context.strip() + body
    assert 'AUDIT_ONLY_LONG_SOURCE' not in ''.join(reviewed_sources)
    assert inputs == before


def test_long_sentence_is_not_reduced_to_an_isolated_secretary_tail():
    record, coarse, _, _ = example()
    long_sentence = 'Museum operates under ' + 'a detailed licence and agreement ' * 14 + 'from the Home Secretary. '
    text = 'Museum is a museum. ' + long_sentence + 'It has a red facade.'
    record.existing_modalities['text'] = text
    inputs = build_knowledge_input(record, 'image', coarse)
    batches = text_source_batches(inputs, max_chars=100)
    spans = [batch['text_extraction_batch'] for batch in batches]
    assert ''.join(text[span['source_char_start']:span['source_char_end']] for span in spans) == text
    sentence_batch = next(batch for batch in batches if long_sentence in source_text_task(batch).extraction_text())
    assert source_text_task(sentence_batch).extraction_text() == long_sentence
    assert resplit_text_source_batch(sentence_batch) == []
    assert all(source_text_task(batch).extraction_text().strip() != 'Secretary.' for batch in batches)


def test_literal_newline_sentence_boundaries_preserve_verbatim_source_offsets():
    record, coarse, _, _ = example()
    text = ('Museum is a museum.\\nIt has a red facade.\\nIt has an arch entrance.\\n') * 10
    record.existing_modalities['text'] = text
    batches = text_source_batches(build_knowledge_input(record, 'image', coarse), max_chars=80)
    bodies = [source_text_task(batch).extraction_text() for batch in batches]
    assert ''.join(bodies) == text
    assert all(body.endswith('\\n') for body in bodies)


@pytest.mark.parametrize('supported', [True, False])
def test_cross_batch_cache_reuses_only_supported_reviews_and_resets_per_entity_build(supported):
    record, coarse, _, _ = example()
    text = 'Museum has a red facade. ' * 65
    record.existing_modalities['text'] = text
    review_requests = []

    def complete(prompt):
        data = payload(prompt)
        if data.get('schema') == REVIEW_SCHEMA:
            review_requests.append(data)
            return json.dumps({'reviews': [{
                'claim_id': item['claim_id'], 'decision': 'supported' if supported else 'not_supported',
                'evidence_sentence_ids': [data['source']['sentences'][0]['sentence_id']] if supported else [],
                'reason': 'The original establishes this assertion.' if supported else 'Not established.',
            } for item in data['claims']]})
        return json.dumps({'entity_profile': {'primary_type': 'museum', 'core_identity': record.label},
            'extracted_triples': [{'subject': '__TARGET__', 'relation': 'facade color', 'object': 'red'}],
            'uncertain_aspects': []})

    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True,
        source_fact_validation=True, max_knowledge_repairs=0)
    batches = text_source_batches(build_knowledge_input(record, 'image', coarse))
    result = planner.build_knowledge(record, 'image', coarse)
    require_source_fact_validation(result)
    expected = 1 if supported else len(batches)
    assert len(review_requests) == expected
    assert result['source_fact_validation']['review_cache_hits'] == (len(batches) - 1 if supported else 0)
    planner.build_knowledge(record, 'image', coarse)
    assert len(review_requests) == expected * 2


def test_batch_failure_saves_the_complete_entity_call_history(tmp_path):
    from mmkgc.io import RunWriter
    from test_missing_image_completion import batch, make_job

    job = make_job(tmp_path, 1)
    entry = batch.begin_entity(job, job.manifest[0], 1)
    writer = RunWriter(job.root / 'attempts', 'attempt_0001', {})
    exc = TimeoutError('Stage 1 total time budget exhausted')
    exc.model_calls = [
        {'stage': 'stage1_knowledge', 'status': 'applied', 'response_text': 'earlier batch'},
        {'stage': 'stage1_knowledge', 'status': 'failed', 'response_text': ''},
    ]
    exc.model_call = exc.model_calls[-1]
    batch.record_entity_failure(job, writer, entry, exc)
    detail = batch.load(job.root / 'failure_details/Q1_attempt1.json')
    assert detail['model_calls'] == exc.model_calls
    saved = [json.loads(line) for line in (writer.entities_dir / 'Q1/model_calls.jsonl').read_text().splitlines()]
    assert saved == exc.model_calls
