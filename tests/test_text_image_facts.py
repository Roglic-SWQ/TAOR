"""Nancy-style graph copying, image recovery, view scope and provenance audits."""
from dataclasses import replace
import json

import pytest

from mmkgc.adapters.qwen import QwenConfig
from mmkgc.io.writer import _stage_artifact
from mmkgc.pipeline import _semantic_model_calls
from mmkgc.stages.candidate_planning import apply_fact_selection
from mmkgc.stages.generation import _model_generation_context
from mmkgc.stages.plan_context import compile_plan_context
from mmkgc.text_completion.adapters import TextCompletionKnowledgePlanner
from mmkgc.text_completion.cache import ValidatedTextCache
from mmkgc.text_completion.image_facts import IMAGE_FACT_POLICY
from test_image_knowledge import fixture, transport, text_and_image, extraction as legacy_extraction
from test_stage1_multi_image import scene, transport as multi_transport, image_bytes, response, original_ref
from test_text_completion_stage1_json import run


def extraction(*args, **kwargs):
    result = legacy_extraction(*args, **kwargs)
    result['entity_profile']['core_identity'] = 'E0'
    return result


def planner(root, cache=None):
    return TextCompletionKnowledgePlanner(QwenConfig('Qwen/test', 'http://localhost/v1', 'EMPTY'),
                                          dataset_root=root, cache=cache)


def observation(ref='I1', relation='depicted clothing', value='a black top'):
    return {'subject': 'E0', 'relation': relation, 'object': value, 'evidence_refs': [ref]}


def review(decisions=None, additions=None, coverage=None):
    return {'decisions': decisions or [], 'additional_triples': additions or [],
            'image_coverage': coverage or [{'original_image_ref': 'I1', 'status': 'covered',
                                          'reason': 'The supplied view shows a black top.'}]}


def nancy(tmp_path):
    entity, path = fixture(tmp_path)
    return replace(entity, label='Nancy Allen (actress)', description='', neighbors=[
        {'entity_key': 'Carrie', 'label': 'Carrie', 'relation': 'created', 'direction': 'out',
         'description': 'PRIVATE_GRAPH_NEIGHBOUR_DESCRIPTION'},
        {'entity_key': 'Not_for_Publication', 'label': 'Not for Publication', 'relation': 'actedIn',
         'direction': 'out'}]), path


def test_graph_is_hidden_and_visual_facts_survive_selection_generation_and_saved_audits(tmp_path, monkeypatch):
    entity, _ = nancy(tmp_path)
    reply = extraction(['I1'])
    reply['entity_profile'].update(primary_type='person', core_identity='E0', evidence_refs=['I1'])
    reply['extracted_triples'] = [observation()]
    requests = transport(monkeypatch, ['A person in a black top.', json.dumps(reply)])
    client = planner(tmp_path)
    result = run(client, entity)
    prompt, _ = text_and_image(requests[1])
    payload = json.loads(prompt.split('INPUT_JSON:\n')[1])
    assert payload.get('fact_candidates', []) == []
    assert payload['entity_names'] == {'E0': 'Nancy Allen (actress)'}
    assert 'Not for Publication' not in prompt and 'Carrie' not in prompt and 'PRIVATE_GRAPH' not in prompt
    assert all(item['source'] == 'existing_modality' for item in payload['evidence_catalog'])
    assert len(result['relation_facts']) == 3
    graph = [fact for fact in result['relation_facts'] if fact['fact_id'].startswith('rf:')]
    visual = next(fact for fact in result['relation_facts'] if fact['fact_id'].startswith('mf:'))
    assert all(fact['source_modalities'] == ['graph'] for fact in graph)
    assert visual['observation_scope'] == {'kind': 'supplied_image', 'original_image_refs': ['existing:image:original']}
    assert visual['claim'].startswith('In the supplied image(s):')
    selection = apply_fact_selection(result, {'status': 'ready', 'selected_fact_ids': [graph[0]['fact_id']]}, 'text', 64)
    audit = selection['fine_grained_relation_selection']['image_fact_selection'][0]
    assert audit['unselected_fact_ids'] == [visual['fact_id']] and audit['selected_fact_ids'] == []
    saved = _stage_artifact('fine_grained_relation_selection', selection['fine_grained_relation_selection'])['data']
    assert saved['image_fact_selection'] == [audit]
    assert _stage_artifact('knowledge_modeling', result)['data']['image_fact_audit']['coverage'][0]['fact_ids'] == [visual['fact_id']]
    all_selected = apply_fact_selection(result, {'status': 'ready', 'selected_fact_ids': [visual['fact_id']]}, 'text', 64)
    compiled, reasoning = compile_plan_context(result, all_selected, 'text')
    item = compiled['fine_grained_relation_selection']['candidates'][0]
    context = _model_generation_context(result, item, reasoning, 'text', '', '')
    assert context['source_facts'][0]['observation_scope'] == visual['observation_scope']
    assert 'In the supplied image(s)' in item['verification_targets'][0]['claim'] or any(
        'In the supplied image(s)' in target['claim'] for target in item['verification_targets'])
    assert _semantic_model_calls(client, start_index=0)[-1]['image_fact_audit']['policy_version'] == IMAGE_FACT_POLICY


def test_copied_graph_claim_is_removed_from_image_evidence_and_missing_observations_recovered(tmp_path, monkeypatch):
    entity, path = nancy(tmp_path)
    bad = extraction(['I1'])
    bad['entity_profile']['evidence_refs'] = ['I1']
    bad['extracted_triples'] = [observation(relation='created', value='Carrie')]
    verdict = review([{'index': 0, 'decision': 'unsupported', 'evidence_refs': [],
                      'reason': 'A portrait contains no movie credit.'}], [observation()])
    requests = transport(monkeypatch, ['A person wearing a black top.', json.dumps(bad), json.dumps(verdict)])
    result = run(planner(tmp_path), entity)
    graph = next(fact for fact in result['relation_facts'] if fact['relation'] == 'created')
    assert graph['source_modalities'] == ['graph']
    assert not any(ref.startswith('existing:image') for ref in graph['evidence_refs'])
    assert any(fact['relation'] == 'depicted clothing' for fact in result['relation_facts'])
    assert len({text_and_image(body)[1] for body in requests}) == 1
    assert result['image_fact_audit']['status'] == 'reviewed'
    assert result['image_fact_audit']['review_requests'] == 1
    prompt = text_and_image(requests[-1])[0]
    assert 'PRIVATE_GRAPH_NEIGHBOUR_DESCRIPTION' not in prompt
    assert not {'response_format', 'guided_json'} & requests[-1].keys()


@pytest.mark.parametrize('mode', ['invalid_json', 'unknown_original', 'no_useful_facts'])
def test_empty_extraction_is_rechecked_once_and_unresolved_coverage_is_explicit(tmp_path, monkeypatch, mode):
    entity, _ = fixture(tmp_path)
    empty = extraction(['I1']); empty['entity_profile']['evidence_refs'] = ['I1']; empty['extracted_triples'] = []
    verdict = review(coverage=[{'original_image_ref': 'I1', 'status': 'no_useful_facts',
                               'reason': 'No reliable detail can be established.'}])
    if mode == 'unknown_original': verdict['image_coverage'][0]['original_image_ref'] = 'I999'
    requests = transport(monkeypatch, ['A shape is visible.', json.dumps(empty),
                                      'broken JSON' if mode == 'invalid_json' else json.dumps(verdict)])
    result = run(planner(tmp_path), entity)
    assert len(requests) == 3 and result['relation_facts'] == []
    assert result['image_fact_audit']['status'] == ('reviewed' if mode == 'no_useful_facts' else 'failed')
    assert result['image_fact_audit']['coverage'][0]['status'] == ('no_useful_facts' if mode == 'no_useful_facts' else 'unresolved')


def test_failed_review_preserves_graph_and_valid_image_rows_without_polluting_cache(tmp_path, monkeypatch):
    entity, _ = nancy(tmp_path)
    bad = extraction(['I1']); bad['entity_profile']['evidence_refs'] = ['I1']
    bad['extracted_triples'] = [observation(relation='created', value='Carrie'), observation()]
    transport(monkeypatch, ['A black top.', json.dumps(bad), '{}'])
    cache = ValidatedTextCache(tmp_path/'cache')
    result = run(planner(tmp_path, cache), entity); cache.flush()
    assert len(result['relation_facts']) == 3
    assert next(f for f in result['relation_facts'] if f['relation']=='created')['source_modalities'] == ['graph']
    assert result['image_fact_audit']['status'] == 'failed'
    assert not (tmp_path/'cache/facts').exists()


def test_readable_credit_can_support_graph_overlap_after_explicit_review(tmp_path, monkeypatch):
    entity, _ = nancy(tmp_path)
    bad = extraction(['I1']); bad['entity_profile']['evidence_refs'] = ['I1']
    bad['extracted_triples'] = [observation(relation='created', value='Carrie')]
    verdict = review([{'index': 0, 'decision': 'supported', 'evidence_refs': ['I1'],
                      'reason': 'The attached credit explicitly states the supplied relation.'}])
    transport(monkeypatch, ['A readable film credit.', json.dumps(bad), json.dumps(verdict)])
    result = run(planner(tmp_path), entity)
    graph = next(f for f in result['relation_facts'] if f['relation']=='created')
    assert graph['source_modalities'] == ['graph', 'image']
    assert 'observation_scope' not in graph


def test_uncovered_second_image_can_add_complementary_view_without_losing_pixel_order(tmp_path, monkeypatch):
    entity, paths = scene(tmp_path, 2)
    first = response([1])
    empty = response([2]); empty['extracted_triples'] = []
    verdict = review(additions=[observation('I2', 'depicted entrance', 'an arch')], coverage=[
        {'original_image_ref':'I2','status':'covered','reason':'An entrance arch is visible.'}])
    requests, _ = multi_transport(monkeypatch, ['A brick wall.', 'An entrance arch.', first, empty, verdict])
    result = run(planner(tmp_path), entity)
    assert image_bytes(requests[2]) == [paths[0].read_bytes()]
    assert image_bytes(requests[-1]) == [paths[1].read_bytes()]
    assert len(result['image_fact_audit']['coverage']) == 2
    assert all(item['fact_ids'] for item in result['image_fact_audit']['coverage'])
    assert len(result['relation_facts']) == 3


def test_review_cache_replays_checked_facts_and_view_scope(tmp_path, monkeypatch):
    entity, _ = fixture(tmp_path)
    empty = extraction(['I1']); empty['entity_profile']['evidence_refs'] = ['I1']; empty['extracted_triples'] = []
    requests = transport(monkeypatch, ['A black top.',json.dumps(empty),json.dumps(review(additions=[observation()]))])
    cache = ValidatedTextCache(tmp_path/'cache')
    first = run(planner(tmp_path,cache), entity); cache.flush()
    again = run(planner(tmp_path,ValidatedTextCache(tmp_path/'cache')),entity)
    assert len(requests)==3 and first['relation_facts']==again['relation_facts']
    assert again['image_fact_audit']['status']=='reviewed'


@pytest.mark.parametrize('problem', ['missing_decision', 'unknown_original', 'wrong_description_pair',
                                    'reintroduced_claim', 'false_coverage', 'malformed_addition'])
def test_invalid_review_is_atomic_and_never_adds_false_image_corroboration(tmp_path, monkeypatch, problem):
    entity, _ = nancy(tmp_path)
    bad = extraction(['I1']); bad['entity_profile']['evidence_refs'] = ['I1']
    bad['extracted_triples'] = [observation(relation='created', value='Carrie')]
    verdict = review([{'index':0,'decision':'unsupported','evidence_refs':[], 'reason':'Portrait only.'}], [observation()])
    if problem == 'missing_decision': verdict['decisions'] = []
    if problem == 'unknown_original': verdict['additional_triples'][0]['evidence_refs'] = ['I999']
    if problem == 'wrong_description_pair': verdict['additional_triples'][0]['evidence_refs'] = ['D2','I1']
    if problem == 'reintroduced_claim': verdict['additional_triples'][0] = observation(relation='created',value='Carrie')
    if problem == 'false_coverage': verdict['additional_triples'] = []
    if problem == 'malformed_addition': verdict['additional_triples'][0]['relation'] = {}
    transport(monkeypatch,['Portrait.',json.dumps(bad),json.dumps(verdict)])
    result=run(planner(tmp_path),entity)
    assert result['image_fact_audit']['status']=='failed'
    assert len(result['relation_facts'])==2
    assert all(f['source_modalities']==['graph'] for f in result['relation_facts'])


def test_batch_merge_retains_view_scopes_and_image_coverage(tmp_path, monkeypatch):
    entity, _ = scene(tmp_path, 3)
    replies=['First view.','Second view.','Third view.',response([1]),response([2]),response([3])]
    multi_transport(monkeypatch,replies)
    client=TextCompletionKnowledgePlanner(QwenConfig('Qwen/test','http://localhost/v1','EMPTY',
        stage1_image_batch_size=1),dataset_root=tmp_path)
    result=run(client,entity)
    fact=next(f for f in result['relation_facts'] if f['relation']=='wall material')
    assert fact['observation_scope']['original_image_refs']==[original_ref(i) for i in (1,2,3)]
    assert len(result['image_fact_audit']['coverage'])==3
    assert all(row['fact_ids']==[fact['fact_id']] for row in result['image_fact_audit']['coverage'])


def test_image_review_shares_the_original_stage_deadline(tmp_path, monkeypatch):
    entity,_=nancy(tmp_path)
    bad=extraction(['I1']); bad['entity_profile']['evidence_refs']=['I1']
    bad['extracted_triples']=[observation(relation='created',value='Carrie')]
    verdict=review([{'index':0,'decision':'unsupported','evidence_refs':[], 'reason':'Portrait only.'}],[observation()])
    clock={'now':0.0}; timeouts=[]
    monkeypatch.setattr('mmkgc.adapters.qwen.time.perf_counter',lambda:clock['now'])
    def advance(index): clock['now']={1:2.0,2:5.0,3:7.0}[index]
    transport(monkeypatch,['Portrait.',json.dumps(bad),json.dumps(verdict)],advance,timeouts)
    client=planner(tmp_path); client.knowledge_stage_timeout_seconds=10
    result=run(client,entity)
    assert timeouts==[10.0,8.0,5.0]
    assert result['image_fact_audit']['status']=='reviewed'
