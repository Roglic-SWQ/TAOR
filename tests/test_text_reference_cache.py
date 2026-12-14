"""Short-ID normalization must preserve roles, source checks and cache ownership."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from mmkgc.adapters.qwen import QwenConfig
from mmkgc.text_completion.adapters import TextCompletionKnowledgePlanner, TextCompletionRelationPlanner
from mmkgc.text_completion.cache import ValidatedTextCache
from mmkgc.text_completion.references import TextReferenceBindings
from mmkgc.stages.modeling import KnowledgeResponseValidationError
from mmkgc.stages.semantic import KNOWLEDGE_REQUEST_CONTEXT
from test_image_knowledge import fixture, extraction, transport, text_and_image
from test_text_completion_stage1_json import run
from test_shared_fact_selection import selected, target


def planner(root, cache=None):
    return TextCompletionKnowledgePlanner(QwenConfig('Qwen/test', 'http://localhost/v1', 'EMPTY'),
                                          dataset_root=root, cache=cache)


def short_reply(refs=None):
    value = extraction(refs or ['I1'])
    value['entity_profile'].update(core_identity='E0', evidence_refs=['I1'])
    value['extracted_triples'][0]['subject'] = 'E0'
    return value


def test_short_ids_normalize_only_explicit_refs_and_preserve_incoming_roles(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    response = short_reply([' `i 01` ', 'I1'])
    response['extracted_triples'][0].update(subject='Artist', relation='painted', object=' e 0 ')
    requests = transport(monkeypatch, ['A blue circle.', json.dumps(response)])
    client = planner(tmp_path)
    result = run(client, entity)
    fact = result['relation_facts'][0]
    assert (fact['subject'], fact['relation'], fact['object'], fact['direction']) == ('Artist', 'painted', 'Scene', 'in')
    assert fact['evidence_refs'] == ['existing:image:original']
    wire, _ = text_and_image(requests[-1])
    payload = json.loads(wire.split('INPUT_JSON:\n', 1)[1])
    assert payload['target_name'] == 'Scene' and payload['entity_names']['E0'] == 'Scene'
    assert payload['image_modeling']['original_image_ref'] == 'I1'
    assert client.calls[-1]['reference_bindings']['evidence']['I1'] == 'existing:image:original'
    assert KNOWLEDGE_REQUEST_CONTEXT.get() is None


@pytest.mark.parametrize('refs', [['I999'], ['D1'], []])
def test_invalid_or_missing_support_is_not_filled_even_with_one_image(tmp_path, monkeypatch, refs):
    entity, _ = fixture(tmp_path)
    value = short_reply()
    value['extracted_triples'][0]['evidence_refs'] = refs
    requests = transport(monkeypatch, ['A blue circle.', json.dumps(value)])
    client = planner(tmp_path)
    client.max_knowledge_repairs = 0
    result = run(client, entity)
    assert result['relation_facts'] == []
    assert result['image_fact_audit']['status'] == 'partial'
    assert len(requests) == 2


def test_invalid_field_repair_keeps_other_rows_and_same_original(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    bad = short_reply(['I999'])
    bad['extracted_triples'].append({'subject': 'E0', 'relation': 'background color', 'object': 'white',
                                      'evidence_refs': ['I1']})
    patch = {'fields': {'/extracted_triples/0/evidence_refs': [' i1 ', 'I1']}, 'facts': {}}
    requests = transport(monkeypatch, ['A blue circle on white.', json.dumps(bad), json.dumps(patch)])
    result = run(planner(tmp_path), entity)
    assert len(result['relation_facts']) == 2
    assert {f['object'] for f in result['relation_facts']} == {'a blue circle', 'white'}
    assert len({text_and_image(body)[1] for body in requests}) == 1
    schema = requests[-1]['guided_json']['properties']['fields']['properties']
    assert set(schema) == {'/extracted_triples/0/evidence_refs'}
    assert 'I1' in schema['/extracted_triples/0/evidence_refs']['items']['enum']


def test_two_image_ids_keep_their_own_descriptions_and_pixel_order(tmp_path, monkeypatch):
    from test_stage1_multi_image import scene, transport as multi_transport, image_bytes, original_ref, description_ref
    entity, paths = scene(tmp_path, 2)
    value = short_reply(['I2', 'D2'])
    value['entity_profile']['evidence_refs'] = ['I2']
    empty = short_reply(['I1']); empty['extracted_triples'] = []
    review = {'decisions': [], 'additional_triples': [], 'image_coverage': [
        {'original_image_ref': 'I1', 'status': 'no_useful_facts', 'reason': 'No reliable detail in this view.'}]}
    requests, _ = multi_transport(monkeypatch, ['First view.', 'Second view.', empty, review, value])
    result = run(planner(tmp_path), entity)
    fact = next(fact for fact in result['relation_facts'] if fact['relation'] == 'contains')
    assert set(fact['evidence_refs']) == {original_ref(2), description_ref(2)}
    assert image_bytes(requests[2]) == [paths[0].read_bytes()]
    assert image_bytes(requests[-1]) == [paths[1].read_bytes()]


def test_image_ids_remain_fixed_across_extraction_batches(tmp_path, monkeypatch):
    from test_stage1_multi_image import scene, transport as multi_transport, original_ref, image_bytes
    entity, paths = scene(tmp_path, 3)
    replies = ['View 1.', 'View 2.', 'View 3.']
    for index in range(1, 4):
        value = short_reply([f'I{index}'])
        value['entity_profile']['evidence_refs'] = [f'I{index}']
        replies.append(value)
    requests, _ = multi_transport(monkeypatch, replies)
    client = TextCompletionKnowledgePlanner(QwenConfig('Qwen/test', 'http://localhost/v1', 'EMPTY',
        stage1_image_batch_size=1), dataset_root=tmp_path)
    result = run(client, entity)
    fact = next(fact for fact in result['relation_facts'] if fact['relation'] == 'contains')
    assert set(fact['evidence_refs']) == {original_ref(1), original_ref(2), original_ref(3)}
    calls = [call for call in client.calls if call['stage'] == 'stage1_knowledge']
    assert [list(call['reference_bindings']['evidence'].keys())[-2:] for call in calls] == [
        ['I1', 'D1'], ['I2', 'D2'], ['I3', 'D3']]
    assert image_bytes(requests[-1]) == [paths[-1].read_bytes()]


def test_wrong_image_pair_is_not_silently_rebound(tmp_path, monkeypatch):
    from test_stage1_multi_image import scene, transport as multi_transport
    entity, _ = scene(tmp_path, 2)
    multi_transport(monkeypatch, ['First view.', 'Second view.', short_reply(['I2', 'D1']), short_reply(['I1', 'D2'])])
    client = planner(tmp_path)
    client.max_knowledge_repairs = 0
    # Each source is isolated. Both views below deliberately contain invalid support.
    result = run(client, entity)
    assert result['image_fact_audit']['status'] == 'partial'
    assert all(fact['source_modalities'] == ['graph'] for fact in result['relation_facts'])


def test_unknown_object_entity_id_is_rechecked_and_not_treated_as_a_literal_fact(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    bad = short_reply()
    bad['extracted_triples'][0]['object'] = 'E999'
    transport(monkeypatch, ['A blue circle.', json.dumps(bad)])
    client = planner(tmp_path)
    client.max_knowledge_repairs = 0
    result = run(client, entity)
    assert not result['relation_facts']
    assert any(error['code'] == 'unknown_entity_id'
               for error in client.calls[-1]['validation_attempts'][0]['errors'])


def test_truncated_description_never_enters_the_cache(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    requests = transport(monkeypatch, [('Unfinished description', 'length'), json.dumps(short_reply())])
    cache = ValidatedTextCache(tmp_path / 'cache')
    result = run(planner(tmp_path, cache), entity)
    cache.flush()
    assert len(requests) == 2 and not (tmp_path / 'cache/image_descriptions').exists()
    assert result['relation_facts']


def test_successful_descriptions_and_facts_survive_restart_and_source_change_invalidates(tmp_path, monkeypatch):
    entity, image = fixture(tmp_path)
    requests = transport(monkeypatch, ['A blue circle.', json.dumps(short_reply())])
    cache = ValidatedTextCache(tmp_path / 'cache')
    first = run(planner(tmp_path, cache), entity)
    cache.flush()
    assert len(requests) == 2
    restarted = ValidatedTextCache(tmp_path / 'cache')
    second = run(planner(tmp_path, restarted), entity)
    assert len(requests) == 2 and first['relation_facts'] == second['relation_facts']
    assert restarted.hits == {'image_descriptions': 1, 'facts': 1}
    from PIL import Image
    Image.new('RGB', (8, 8), 'red').save(image)
    changed = transport(monkeypatch, ['A red circle.', json.dumps(short_reply())])
    run(planner(tmp_path, restarted), entity)
    assert len(changed) == 2


def test_failed_extraction_reuses_description_but_never_caches_invalid_facts(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    requests = transport(monkeypatch, ['A blue circle.', json.dumps(short_reply(['I999']))])
    cache = ValidatedTextCache(tmp_path / 'cache')
    client = planner(tmp_path, cache)
    client.max_knowledge_repairs = 0
    result = run(client, entity)
    assert result['image_fact_audit']['status'] == 'partial'
    cache.flush()
    assert not (tmp_path / 'cache/facts').exists()
    retry = transport(monkeypatch, [json.dumps(short_reply())])
    run(planner(tmp_path, ValidatedTextCache(tmp_path / 'cache')), entity)
    assert len(retry) == 1


def test_failed_field_repair_reuses_valid_rows_after_restart(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    bad = short_reply(['I999'])
    valid = {'subject': 'E0', 'relation': 'background color', 'object': 'white', 'evidence_refs': ['I1']}
    bad['extracted_triples'].append(valid)
    transport(monkeypatch, ['A blue circle on white.', json.dumps(bad)])
    cache = ValidatedTextCache(tmp_path / 'cache')
    client = planner(tmp_path, cache)
    client.max_knowledge_repairs = 0
    result = run(client, entity)
    assert {f['object'] for f in result['relation_facts']} == {'white'}
    cache.flush()
    assert not (tmp_path / 'cache/facts').exists()
    saved = json.loads(next((tmp_path / 'cache/partial_fact_repairs').iterdir()).read_text())['value']
    assert [fact['object'] for fact in saved['validated_triples']] == ['white']
    patch = {'fields': {'/extracted_triples/0/evidence_refs': ['I1']}, 'facts': {}}
    requests = transport(monkeypatch, [json.dumps(patch)])
    resumed = planner(tmp_path, ValidatedTextCache(tmp_path / 'cache'))
    result = run(resumed, entity)
    assert len(requests) == 1
    assert {fact['object'] for fact in result['relation_facts']} == {'white', 'a blue circle'}
    assert resumed.calls[-1]['partial_response_cache_hit']
    assert set(requests[0]['guided_json']['properties']['fields']['properties']) == {
        '/extracted_triples/0/evidence_refs'}


def test_selection_uses_short_fact_ids_then_rebinds_full_evidence_and_targets(monkeypatch):
    knowledge, _, _ = selected('text')
    before = deepcopy(knowledge)
    client = TextCompletionRelationPlanner(QwenConfig('test', 'http://localhost/v1', 'EMPTY'))
    captured = []
    def complete(messages, schema):
        captured.append((messages, schema))
        return json.dumps({'status': 'ready', 'selected_fact_ids': [' f02 ', 'F2', 'F3']})
    monkeypatch.setattr(client, '_complete', complete)
    result = client.plan(target(), 'text', knowledge, 3)
    assert result['fine_grained_relation_selection']['selected_fact_ids'] == ['rf:2', 'rf:3']
    payload = json.loads(captured[0][0][1]['content'])
    assert payload['entity_label'] == 'E0'
    assert all(fact['fact_id'].startswith('F') for fact in payload.get('triples', payload.get('relation_facts')))
    assert 'Museum' in captured[0][0][0]['content']
    assert knowledge == before


def test_unknown_fact_id_is_rechecked_instead_of_discarded(monkeypatch):
    knowledge, _, _ = selected('text')
    client = TextCompletionRelationPlanner(QwenConfig('test', 'http://localhost/v1', 'EMPTY'), max_contract_repairs=0)
    monkeypatch.setattr(client, '_complete', lambda *args: json.dumps({'status': 'ready', 'selected_fact_ids': ['F999']}))
    with pytest.raises(ValueError):
        client.plan(target(), 'text', knowledge, 3)


def test_cache_rejects_tampering_and_new_evidence_key(tmp_path):
    cache = ValidatedTextCache(tmp_path)
    source = {'image': 'hash1', 'model': 'v1'}
    cache.put('facts', source, {'ok': True})
    cache.flush()
    assert cache.get('facts', {'image': 'hash2', 'model': 'v1'}) is None
    entry = next((tmp_path / 'facts').iterdir())
    entry.write_text(entry.read_text().replace('true', 'false'))
    assert cache.get('facts', source) is None
