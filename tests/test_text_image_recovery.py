"""Source isolation, image identity and depicted-subject recovery for text jobs."""
from copy import deepcopy
from dataclasses import replace
import json

import jsonschema
import pytest

from mmkgc.adapters.qwen import QwenConfig
from mmkgc.stages.candidate_planning import apply_fact_selection
from mmkgc.stages.generation import _model_generation_context
from mmkgc.stages.plan_context import compile_plan_context
from mmkgc.text_completion.adapters import TextCompletionKnowledgePlanner
from mmkgc.text_completion.cache import ValidatedTextCache
from mmkgc.generation_prompts import compact_text_payload
from test_image_knowledge import fixture, transport, text_and_image
from test_stage1_multi_image import scene, transport as multi_transport, original_ref, image_bytes
from test_text_completion_stage1_json import run


def client(root, cache=None):
    return TextCompletionKnowledgePlanner(QwenConfig('Qwen/test', 'http://localhost/v1', 'EMPTY'),
                                          dataset_root=root, cache=cache)


def observation(ref='I1', subject='a person in the poster', relation='wears', value='a white shirt'):
    return {'observed_subject': subject, 'relation': relation, 'object': value, 'evidence_refs': [ref]}


def response(ref='I1', rows=None, status='uncertain', title=''):
    return {'entity_profile': {'primary_type': 'entity', 'core_identity': 'E0', 'evidence_refs': []},
            'image_match': {'status': status, 'visible_title': title, 'reason': 'Visible text or identity is uncertain.'},
            'observations': [observation(ref)] if rows is None else rows, 'uncertain_aspects': []}


def film(tmp_path):
    target, path = fixture(tmp_path)
    return replace(target, label='Manoharam', neighbors=[{'entity_key': 'Laya', 'label': 'Laya',
        'relation': 'actedIn', 'direction': 'in'}]), path


def test_depicted_subject_reaches_generation_without_making_movie_wear_clothes(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    requests = transport(monkeypatch, ['A poster with a person in a white shirt.', json.dumps(response())])
    result = run(client(tmp_path), target)
    graph = next(f for f in result['relation_facts'] if f['source_modalities'] == ['graph'])
    visual = next(f for f in result['relation_facts'] if f['source_modalities'] == ['image'])
    assert graph['subject'] == 'Laya' and graph['object'] == 'Manoharam'
    assert visual['image_observation']['observed_subject'] == 'a person in the poster'
    assert visual['relation'] != 'wears'
    assert 'a person in the poster' in visual['claim']
    assert visual['observation_scope']['target_match'] == 'uncertain'
    assert result['entity_profile']['primary_type'] == 'entity'
    selection = apply_fact_selection(result, {'status': 'ready', 'selected_fact_ids': [f['fact_id']
        for f in result['relation_facts']]}, 'text', 64)
    compiled, reasoning = compile_plan_context(result, selection, 'text')
    candidate = compiled['fine_grained_relation_selection']['candidates'][0]
    context = _model_generation_context(result, candidate, reasoning, 'text', '', '')
    assert any(f.get('image_observation') == visual['image_observation'] for f in context['source_facts'])
    wire_payload = compact_text_payload({**context, 'entity': {'label': target.label}})
    picture_fact = next(f for f in wire_payload['source_facts'] if f.get('kind') == 'image_observation')
    assert picture_fact['subject'] == 'a person in the poster' and picture_fact['relation'] == 'wears'
    assert 'image_observation' not in picture_fact
    wire, _ = text_and_image(requests[-1])
    assert 'Laya' not in wire
    assert 'observed_subject' in wire and 'first/second person' in wire


def test_over_the_moon_child_subject_does_not_need_target_in_every_observation(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    target = replace(target, label='Over the Moon (film)')
    rows = [observation(subject='the character on the left', relation='has hair', value='black hair'),
            observation(subject='a background character', relation='holds', value='a red umbrella')]
    transport(monkeypatch, ['Two illustrated characters.', json.dumps(response(rows=rows))])
    result = run(client(tmp_path), target)
    assert len(result['relation_facts']) == 3
    assert {f['image_observation']['observed_subject'] for f in result['relation_facts'] if 'image_observation' in f} == {
        'the character on the left', 'a background character'}


def test_wrong_visible_title_excludes_image_and_keeps_graph(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(rows=[], status='mismatched', title='Footlight Parade')
    requests = transport(monkeypatch, ['The title Footlight Parade is printed.', json.dumps(reply),
                           json.dumps({**reply['image_match'], 'title_language': 'english'})])
    result = run(client(tmp_path), target)
    assert len(result['relation_facts']) == 1
    assert result['relation_facts'][0]['source_modalities'] == ['graph']
    assert result['image_fact_audit']['coverage'][0]['status'] == 'excluded_mismatch'
    assert result['entity_profile']['primary_type'] == 'entity'
    assert requests[-1]['max_tokens'] <= 512
    jsonschema.validate({**reply['image_match'], 'title_language': 'english'}, requests[-1]['guided_json'])


def test_uncertain_face_keeps_neutral_visual_facts_but_not_a_biography(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response()
    reply['entity_profile'].update(primary_type='politician', evidence_refs=['I1'])
    transport(monkeypatch, ['A man in a white shirt.', json.dumps(reply)])
    result = run(client(tmp_path), target)
    assert result['entity_profile']['primary_type'] == 'entity'
    assert len(result['relation_facts']) == 2


@pytest.mark.parametrize('bad,code', [
    (observation(subject='I1'), 'evidence_id_as_entity'),
    (observation(subject='E999'), 'unknown_entity_id'),
    (observation(relation='has_artist', value='Erykah Badu'), 'unsupported_image_inference'),
    (observation(subject='E0'), 'unresolved_depicted_subject'),
    (observation(ref='D1'), 'missing_original_image_ref'),
    (observation(ref='I999'), 'unknown_evidence_ref'),
])
def test_bad_row_can_be_withdrawn_while_valid_row_is_frozen(tmp_path, monkeypatch, bad, code):
    target, _ = film(tmp_path)
    reply = response(rows=[bad, observation(value='a black hat')])
    patch = {'fields': {'/observations/0': None}, 'facts': {}}
    requests = transport(monkeypatch, ['A person with a hat.', json.dumps(reply), json.dumps(patch)])
    planner = client(tmp_path)
    result = run(planner, target)
    assert {f['object'] for f in result['relation_facts']} == {'Manoharam', 'a black hat'}
    jsonschema.validate(patch, requests[-1]['guided_json'])
    assert set(requests[-1]['guided_json']['properties']['fields']['properties']) == {'/observations/0'}
    assert code in {e['code'] for e in planner.calls[-1]['validation_attempts'][0]['errors']}
    assert len({text_and_image(body)[1] for body in requests}) == 1


def test_all_errors_are_reported_in_one_attempt(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(rows=[observation(subject='I1'), observation(ref='D1')])
    transport(monkeypatch, ['A person.', json.dumps(reply)])
    planner = client(tmp_path); planner.max_knowledge_repairs = 0
    result = run(planner, target)
    assert {e['code'] for e in planner.calls[-1]['validation_attempts'][0]['errors']} >= {
        'evidence_id_as_entity', 'missing_original_image_ref'}
    assert len(result['relation_facts']) == 1
    assert result['image_fact_audit']['status'] == 'partial'


def test_unchanged_merged_patch_stops_and_retains_valid_observations(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    bad = observation(subject='I1')
    reply = response(rows=[bad, observation(value='a black hat')])
    patch = {'fields': {'/observations/0': bad}, 'facts': {}}
    requests = transport(monkeypatch, ['A person.', json.dumps(reply), json.dumps(patch)])
    planner = client(tmp_path)
    result = run(planner, target)
    assert len(requests) == 3
    assert planner.calls[-1]['contract_repair_stopped_reason'] == 'repeated_invalid_response'
    assert len(result['relation_facts']) == 2
    assert len(result['image_fact_audit']['excluded_observations']) == 1


def test_profile_for_wrong_work_must_be_repaired(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(rows=[])
    reply['entity_profile'].update(primary_type='movie', core_identity='Footlight Parade')
    patch = {'fields': {'/entity_profile': {'primary_type': 'entity', 'core_identity': 'E0', 'evidence_refs': []}}, 'facts': {}}
    requests = transport(monkeypatch, ['A poster.', json.dumps(reply), json.dumps(patch)])
    planner = client(tmp_path)
    result = run(planner, target)
    assert result['entity_profile']['core_identity'] == target.label
    assert planner.calls[-1]['validation_attempts'][0]['errors'][0]['code'] == 'profile_target_mismatch'
    jsonschema.validate(patch, requests[-1]['guided_json'])


def test_false_matched_title_cannot_establish_identity(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(status='matched', title='A Different Movie')
    transport(monkeypatch, ['A different title.', json.dumps(reply)])
    planner = client(tmp_path); planner.max_knowledge_repairs = 0
    result = run(planner, target)
    visual = next(f for f in result['relation_facts'] if 'image_observation' in f)
    assert visual['observation_scope']['target_match'] == 'uncertain'
    assert result['entity_profile']['primary_type'] == 'entity'


def test_full_json_repair_uses_observation_contract(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    requests = transport(monkeypatch, ['A person.', '{"entity_profile":', json.dumps(response())])
    result = run(client(tmp_path), target)
    assert len(result['relation_facts']) == 2
    assert set(requests[-1]['guided_json']['properties']) == {
        'image_match', 'observations', 'uncertain_aspects'}


def test_failed_image_is_isolated_and_other_image_survives(tmp_path, monkeypatch):
    target, paths = scene(tmp_path, 2)
    requests, _ = multi_transport(monkeypatch, ['First view.', 'Second view.', 'invalid JSON', response('I2')])
    planner = client(tmp_path); planner.max_knowledge_repairs = 0
    result = run(planner, target)
    assert len(result['relation_facts']) == 2
    visual = next(f for f in result['relation_facts'] if 'image_observation' in f)
    assert visual['evidence_refs'] == [original_ref(2)]
    assert image_bytes(requests[-1]) == [paths[1].read_bytes()]
    coverage = result['image_fact_audit']['coverage']
    assert coverage[0]['status'] == 'extraction_failed' and coverage[1]['status'] == 'covered'


def test_uncertain_first_image_cannot_override_matched_second_profile(tmp_path, monkeypatch):
    target, _ = scene(tmp_path, 2)
    good = response('I2', status='matched', title='Scene')
    good['image_match']['reason'] = 'The title Scene is readable.'
    good['entity_profile'].update(primary_type='building', evidence_refs=['I2'])
    multi_transport(monkeypatch, ['Unidentified view.', 'Scene.', response(), good])
    result = run(client(tmp_path), target)
    assert result['entity_profile']['primary_type'] == 'building'
    assert result['entity_profile']['evidence_refs'] == [original_ref(2)]


def test_truncated_caption_does_not_block_original_extraction_or_enter_cache(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    cache = ValidatedTextCache(tmp_path/'cache')
    requests = transport(monkeypatch, [('unfinished', 'length'), json.dumps(response())])
    planner = client(tmp_path, cache)
    result = run(planner, target); cache.flush()
    assert len(requests) == 2 and len(result['relation_facts']) == 2
    assert planner.calls[0]['status'] == 'failed'
    assert not (tmp_path/'cache/image_descriptions').exists()


def test_partial_recovery_never_populates_successful_fact_cache(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    cache = ValidatedTextCache(tmp_path/'cache')
    transport(monkeypatch, ['A person.', json.dumps(response(rows=[observation(ref='I999'), observation()]))])
    planner = client(tmp_path, cache); planner.max_knowledge_repairs = 0
    result = run(planner, target); cache.flush()
    assert len(result['relation_facts']) == 2
    assert not (tmp_path/'cache/facts').exists()
    assert (tmp_path/'cache/partial_fact_repairs').exists()


def test_checked_observations_and_subject_scope_survive_cache_restart(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    requests = transport(monkeypatch, ['A person.', json.dumps(response())])
    cache = ValidatedTextCache(tmp_path/'cache')
    first = run(client(tmp_path, cache), target); cache.flush()
    second = run(client(tmp_path, ValidatedTextCache(tmp_path/'cache')), target)
    assert len(requests) == 2
    assert first['relation_facts'] == second['relation_facts']


def test_new_wire_contract_omits_profile_and_returns_neutral_observations(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(); del reply['entity_profile']
    requests = transport(monkeypatch, ['A person.', json.dumps(reply)])
    result = run(client(tmp_path), target)
    payload = json.loads(text_and_image(requests[-1])[0].split('INPUT_JSON:\n')[1])
    assert set(payload['response_template']) == {'image_match', 'observations', 'uncertain_aspects'}
    assert result['entity_profile']['core_identity'] == target.label


def test_foreign_title_is_rechecked_and_uncertainty_keeps_neutral_observations(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(status='mismatched', title='Un titre traduit')
    verdict = {'status': 'uncertain', 'visible_title': 'Un titre traduit',
               'reason': 'The foreign title may be a localized title; identity is unresolved.', 'title_language': 'other'}
    requests = transport(monkeypatch, ['A foreign language title.', json.dumps(reply), json.dumps(verdict)])
    result = run(client(tmp_path), target)
    assert len(requests) == 3
    assert len(result['relation_facts']) == 2
    assert result['image_fact_audit']['coverage'][0]['status'] == 'covered'
    assert result['image_fact_audit']['image_match']['status'] == 'uncertain'


def test_conflicting_description_title_triggers_original_review_and_removes_wrong_image(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(rows=[observation(subject='Andrew', relation='actor_in', value='Falling Awake'), observation()])
    verdict = {'status': 'mismatched', 'visible_title': 'Falling Awake',
               'reason': 'The title printed in large letters names another film.', 'title_language': 'english'}
    requests = transport(monkeypatch, ['The film is titled "Falling Awake".', json.dumps(reply), json.dumps(verdict)])
    result = run(client(tmp_path), target)
    assert len(requests) == 3 and len(result['relation_facts']) == 1
    assert result['image_fact_audit']['coverage'][0]['status'] == 'excluded_mismatch'


def test_failed_title_review_quarantines_suspect_image_without_erasing_graph(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    requests = transport(monkeypatch, ['The film is titled "Falling Awake".', json.dumps(response()), '{}'])
    cache = ValidatedTextCache(tmp_path/'cache')
    result = run(client(tmp_path, cache), target); cache.flush()
    assert len(requests) == 3 and len(result['relation_facts']) == 1
    assert result['image_fact_audit']['identity_review']['status'] == 'failed'
    assert not (tmp_path/'cache/facts').exists()


def test_appearance_does_not_establish_matched_identity_even_if_name_is_copied(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(status='matched', title='Manoharam')
    reply['image_match']['reason'] = 'The person has matching hair and clothing.'
    transport(monkeypatch, ['A person.', json.dumps(reply)])
    planner = client(tmp_path); planner.max_knowledge_repairs = 0
    result = run(planner, target)
    assert next(f['observation_scope']['target_match'] for f in result['relation_facts']
                if 'observation_scope' in f) == 'uncertain'


def test_language_cue_blocks_false_mismatch_even_if_title_language_is_unknown(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(status='mismatched', title='Il titolo')
    verdict = {'status': 'mismatched', 'visible_title': 'Il titolo', 'title_language': 'unknown',
               'reason': 'A different printed title is visible.'}
    transport(monkeypatch, ['The title of the movie is written in Italian, "Il titolo".',
                           json.dumps(reply), json.dumps(verdict)])
    result = run(client(tmp_path), target)
    assert len(result['relation_facts']) == 2
    assert result['image_fact_audit']['image_match']['status'] == 'uncertain'
    assert result['image_fact_audit']['identity_review']['foreign_language_hint']


def test_title_review_preserves_valid_rows_and_drops_unsupported_biography(tmp_path, monkeypatch):
    target, _ = film(tmp_path)
    reply = response(rows=[observation(subject='a named actor', relation='actor_in', value='Another Film'), observation()])
    verdict = {'status': 'uncertain', 'visible_title': 'Another Film', 'title_language': 'other',
               'reason': 'The title could be localized; target identity remains uncertain.'}
    transport(monkeypatch, ['The film is titled "Another Film".', json.dumps(reply), json.dumps(verdict)])
    result = run(client(tmp_path), target)
    assert len(result['relation_facts']) == 2
    assert result['image_fact_audit']['status'] == 'partial'
    assert result['image_fact_audit']['identity_review']['status'] == 'checked'
