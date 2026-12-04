"""Text repairs must change the right assertion and pass the same semantic checks."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalTextGenerator
from mmkgc.adapters.text_reflection import apply_text_patch
from mmkgc.observation import bind_observation, repair_operations, removal_targets, repair_outcomes
from mmkgc.pipeline import MMKGCPipeline, PreparedEntity
from mmkgc.stages.generation import build_stage3_feedback
from mmkgc.stages.text_reflection import assess_text_repair
from test_text_judge_scope import fixture, assertion
from test_text_plan_reuse import install
from test_fact_observation import setup, observed_candidate


def scope_problem():
    text = "The image is created by Carey Wilson."
    context, candidate, payload = fixture(text, status="missing", values=(2, None, 1, 4),
        observed=assertion(text, "The image", "Carey Wilson", subject_ref="supplied_image", object_ref="other",
                           scope="supplied_image", scope_match=False, participants=False))
    obs = bind_observation(payload["observation"], candidate["verification_targets"], "text", candidate["candidate_id"])
    candidate.update(observation=obs, target_modality="text", hard_gate={"decision": "pass"}, final_score=.5)
    return candidate, repair_operations(obs)


def test_scope_issue_becomes_explicit_correction_without_becoming_a_fact_conflict():
    candidate, operations = scope_problem()
    assert len(operations) == 1 and operations[0]["action"] == "correct_scope"
    assert operations[0]["quote"] == candidate["generated_content"]["value"]
    assert operations[0]["object"] == "Empty Hands"
    assert candidate["observation"]["violated_facts"] == []
    assert candidate["observation"]["unsupported_claims"] == []
    targets = removal_targets(operations)
    assert targets[0]["issue_id"] == "scope:check:1"
    feedback = build_stage3_feedback({'text_ranking': {'best_candidate_id': 'text_001', 'ranked_candidates': [candidate]}},
        attempt=1, generation={'text_candidates': [candidate]})
    task = feedback['candidate_feedback'][0]
    assert task['text_repair_mode'] == 'patch'
    assert task['operations'][0]['action'] == 'correct_scope'


def test_scope_correction_cannot_succeed_by_appending_the_right_relation_and_leaving_the_old_one():
    original, operations = scope_problem()
    after = deepcopy(original)
    check = after['observation']['fact_checks'][0]
    check.update(status='supported')
    issue = removal_targets(operations)[0]
    after['observation']['repair_checks'] = [{**issue, 'status': 'unresolved', 'confidence': .99}]
    assert repair_outcomes(original, after)[0]['status'] == 'unresolved'
    assert assess_text_repair(original, after) == 'changed_unresolved'
    after['observation']['repair_checks'][0]['status'] = 'resolved'
    check['assertion']['scope_match'] = True
    assert assess_text_repair(original, after) == 'resolved'


def patch_fixture():
    operations = [{'action': 'add', 'check_id': 'missing_creator', 'fact_id': 'rf:1', 'expected': 'Carey Wilson created Empty Hands.'}]
    facts = [{'fact_id': 'rf:1', 'subject': 'Carey Wilson', 'relation': 'created', 'object': 'Empty Hands'}]
    patch = {'edits': [{'issue_ids': ['missing_creator'], 'action': 'add', 'before': '',
                        'after': 'Carey Wilson created Empty Hands.', 'fact_ids': ['rf:1']}]}
    return operations, facts, patch


@pytest.mark.parametrize('problem', ['wrong_before', 'unknown_fact', 'missing_fact', 'wrong_action', 'missing_issue', 'overlap'])
def test_invalid_patch_never_changes_the_original(problem):
    operations, facts, patch = patch_fixture()
    original = 'A supplied image shows a blue shirt.'
    edit = patch['edits'][0]
    if problem == 'wrong_before': edit['before'] = 'invented original span'
    elif problem == 'unknown_fact': edit['fact_ids'] = ['external:invented']
    elif problem == 'missing_fact': edit['fact_ids'] = []
    elif problem == 'wrong_action': edit.update(action='remove', before=original, after='')
    elif problem == 'missing_issue': patch['edits'] = []
    else:
        operations[0].update(action='replace')
        edit.update(action='replace', before=original)
        patch['edits'].append(deepcopy(edit))
    with pytest.raises(ValueError):
        apply_text_patch(json.dumps(patch), original, operations, facts)


def test_patch_application_keeps_untouched_text_and_requires_the_original_scope_assertion():
    original, operations = scope_problem()
    text = 'A supplied image shows two people. ' + original['generated_content']['value']
    patch = {'edits': [{'issue_ids': ['check:1'], 'action': 'replace', 'before': operations[0]['quote'],
                       'after': 'Carey Wilson created Empty Hands.', 'fact_ids': ['rf:1']}]}
    result, _ = apply_text_patch(json.dumps(patch), text, operations, [{'fact_id': 'rf:1'}])
    assert result == 'A supplied image shows two people. Carey Wilson created Empty Hands.'
    patch['edits'][0]['before'] = 'A supplied image shows two people.'
    with pytest.raises(ValueError, match='actual quoted assertion'):
        apply_text_patch(json.dumps(patch), text, operations, [{'fact_id': 'rf:1'}])


def test_patch_adapter_applies_model_edits_and_records_the_raw_response_and_actual_body(monkeypatch):
    operations, facts, patch = patch_fixture()
    requests = install(monkeypatch, [patch])
    gen = QwenLocalTextGenerator(QwenConfig('test', 'http://local/v1', 'EMPTY', max_token=2048))
    result = gen.generate_with_context('Empty Hands', 'work', 'created', '', [], context={
        'source_facts': facts, 'regeneration_feedback': {'operations': operations, 'text_repair_mode': 'patch',
        'previous_content': {'value': 'A supplied image shows a blue shirt.'}}})
    assert result == 'A supplied image shows a blue shirt. Carey Wilson created Empty Hands.'
    call = gen.consume_last_call('entity', 'text_safe_001')
    assert json.loads(call['response_text']) == patch
    assert call['metadata']['candidate_text'] == result and call['applied_edits'] == patch['edits']
    assert requests[0]['temperature'] == 0 and call['repair_status'] == 'changed'


@pytest.mark.parametrize('first', ['invalid', 'unresolved', 'resolved', 'never_changes', 'new_unverified'])
def test_pipeline_has_at_most_two_local_rounds_and_keeps_the_root_parent(monkeypatch, first):
    record, coarse, knowledge, selection, reasoning, _ = setup('text')
    class Generator(QwenLocalTextGenerator):
        pass
    # A deterministic transport exercises actual prompt construction, patch
    # application, bounded orchestration and semantic outcome routing.
    replies = [
        {'edits': []} if first in {'invalid', 'never_changes'} else {'edits': [{'issue_ids': [
            selection['fine_grained_relation_selection']['primary_relations'][0]['verification_targets'][1]['check_id']],
            'action': 'add', 'before': '', 'after': 'The exterior is red.', 'fact_ids': ['rf:0001']}]},
        {'edits': []} if first == 'never_changes' else {'edits': {'edit_1': 'The tower has a red exterior.'}},
    ]
    requests = install(monkeypatch, replies)
    gen = Generator(QwenConfig('test', 'http://local/v1', 'EMPTY', max_token=2048))
    class Ranker:
        def __init__(self): self.calls = 0
        def rank(self, context):
            self.calls += 1
            items = []
            for candidate in context.text_candidates:
                status = 'missing' if self.calls == 1 else 'supported'
                if first == 'unresolved' and self.calls == 2: status = 'missing'
                item = {**candidate, **observed_candidate(candidate['verification_targets'], mode='text',
                    candidate_id=candidate['candidate_id'], status=status, score=.8)}
                item.update(source_candidate_id=candidate.get('source_candidate_id'), generated_content=candidate['generated_content'])
                if first == 'regressed' and self.calls == 2:
                    item['observation']['fact_checks'][0]['status'] = 'missing'
                if first == 'new_unverified' and self.calls == 2:
                    from mmkgc.ranking.contracts import freeze_value
                    item['generated_content'] = {'type': 'text', 'value': item['generated_content']['value'] + ' It won an award.'}
                    item['judge_rubrics'] = freeze_value({'unverified_additions': [{
                        'claim': 'Award', 'evidence': ['text: It won an award.']}]})
                items.append(item)
            return {'ranking_status': 'completed', 'ranking_model_calls': [],
                'text_ranking': {'best_candidate_id': items[0]['candidate_id'], 'ranked_candidates': items}}
    ranker = Ranker()
    pipeline = MMKGCPipeline(candidate_budget=2, text_generator=gen, ranking_engine=ranker)
    targets = selection['fine_grained_relation_selection']['primary_relations'][0]['verification_targets']
    initial = {'candidate_id': 'text_001', 'target_modality': 'text', 'verification_targets': targets,
               'generated_content': {'type': 'text', 'value': 'A red tower.'}}
    result = pipeline.finish(PreparedEntity(record, 'text', coarse, knowledge, selection, reasoning, []),
        generation_result={'relation_alternation_generation': {'text_candidates': [initial], 'image_candidates': []}, 'model_calls': []})
    regeneration = result['kg_aware_candidate_consistency_ranking']['stage3_regeneration']
    expected = 1 if first == 'resolved' else 2
    assert len(requests) == regeneration['attempts'] == expected
    assert regeneration['status'] == ('unchanged' if first == 'never_changes' else 'resolved')
    if expected == 2:
        inputs = [json.loads(r['messages'][1]['content'].split('INPUT_JSON:\n')[1]) for r in requests]
        assert inputs[0]['edit']['mode'] == 'patch' and inputs[1]['edit']['mode'] == 'patch'
        assert 'previous_text' not in inputs[1]['edit']
        assert requests[0]['temperature'] == requests[1]['temperature'] == 0
        winner = result['final']['best_text_candidate_id']
        assert winner == 'text_001' if first == 'never_changes' else winner.endswith('_r2')
    for item in result['kg_aware_candidate_consistency_ranking']['text_ranking']['ranked_candidates']:
        if item.get('source_candidate_id'):
            assert item['source_candidate_id'] == 'text_001'


def test_new_unverified_content_is_a_regression_but_existing_unknowns_are_not_removed():
    original, _ = scope_problem()
    revised = deepcopy(original)
    revised['generated_content']['value'] += ' It won an award.'
    revised['judge_rubrics'] = {'unverified_additions': [{'claim': 'Award', 'evidence': ['text: It won an award.']}]}
    assert assess_text_repair(original, revised) == 'regressed'
    revised['judge_rubrics']['unverified_additions'] = [{'claim': 'Existing image credit',
        'evidence': ['text: The image is created by Carey Wilson.']}]
    assert assess_text_repair(original, revised) != 'regressed'


def test_patch_prompt_uses_literal_before_not_the_judges_paraphrased_diagnosis(monkeypatch):
    candidate, operations = scope_problem()
    operations[0]['observed'] = 'PRIVATE_PARAPHRASED_DIAGNOSIS'
    requests = install(monkeypatch, [{'edits': []}])
    gen = QwenLocalTextGenerator(QwenConfig('test', 'http://local/v1', 'EMPTY'))
    gen.generate_with_context('Empty Hands', 'work', 'created', '', [], context={
        'source_facts': [{'fact_id': 'rf:1'}], 'regeneration_feedback': {'operations': operations,
        'text_repair_mode': 'patch', 'previous_content': candidate['generated_content']}})
    prompt = requests[0]['messages'][1]['content']
    payload = json.loads(prompt.split('INPUT_JSON:\n')[1])
    assert payload['edit']['groups'][0]['before'] == candidate['generated_content']['value']
    assert 'PRIVATE_PARAPHRASED_DIAGNOSIS' not in prompt


def test_simple_edit_map_fixes_source_roles_and_preserves_untouched_image_description():
    candidate, operations = scope_problem()
    text = 'Two people are shown in a supplied image. ' + candidate['generated_content']['value']
    fixed, edits = apply_text_patch(json.dumps({'edits': {'edit_1': 'Carey Wilson created Empty Hands.'}}),
        text, operations, [{'fact_id': 'rf:1'}])
    assert fixed == 'Two people are shown in a supplied image. Carey Wilson created Empty Hands.'
    assert edits[0]['before'] == candidate['generated_content']['value']
    assert edits[0]['fact_ids'] == ['rf:1']


def test_apposition_to_copula_is_not_a_new_unsupported_classification():
    from mmkgc.observation import text_repair_adds_unverified_content
    original, _ = scope_problem()
    original['generated_content']['value'] = 'Ángel Pérez, a footballer, played for the club.'
    revised = deepcopy(original)
    revised['generated_content']['value'] = 'Ángel Pérez is a footballer who played for the club.'
    revised['judge_rubrics'] = {'unverified_additions': [{'claim': 'Footballer', 'evidence': ['text: Ángel Pérez is a footballer']}]}
    assert not text_repair_adds_unverified_content(original, revised)


def test_addition_cannot_duplicate_the_whole_original_before_stating_the_missing_fact():
    operations, facts, _ = patch_fixture()
    previous = 'A person wearing a blue shirt stands in a supplied image.'
    with pytest.raises(ValueError, match='not repeat an existing sentence'):
        apply_text_patch(json.dumps({'edits': {'edit_1': previous + ' Carey Wilson created Empty Hands.'}}),
                         previous, operations, facts)


@pytest.mark.parametrize('bad', [
    'Carey Wilson created Empty Hands. Carey Wilson created Empty Hands.',
    'It is about the work Carey Wilson created ' * 3,
    'Preserve all previously verified facts and correct the missing relation.',
    'Eoin Lynch plays for the club out of the entity scope',
])
def test_prose_loops_and_editing_instructions_are_rejected_before_scoring(bad):
    from mmkgc.adapters.text_reflection import validate_repair_prose
    with pytest.raises(ValueError): validate_repair_prose(bad)


def test_replacement_cannot_copy_the_untouched_paragraph_into_its_own_slot():
    candidate, operations = scope_problem()
    untouched = 'Two people wearing blue jackets are shown in the supplied image.'
    text = untouched + ' ' + candidate['generated_content']['value']
    with pytest.raises(ValueError, match='untouched sentence'):
        apply_text_patch(json.dumps({'edits': {'edit_1': untouched + ' Carey Wilson created Empty Hands.'}}),
            text, operations, [{'fact_id': 'rf:1'}])


def test_same_sentence_preservation_is_explicit_in_the_scoped_edit_prompt(monkeypatch):
    candidate, operations = scope_problem()
    previous = 'The image is created by Carey Wilson and shows two people.'
    operations[0]['quote'] = 'The image is created by Carey Wilson'
    preserve = [{'check_id': 'image:1', 'fact_id': 'mf:1', 'expected': 'A supplied image shows two people.',
                 'quote': 'shows two people'}]
    requests = install(monkeypatch, [{'edits': {'edit_1':
        'Carey Wilson created Empty Hands. A supplied image shows two people.'}}])
    gen = QwenLocalTextGenerator(QwenConfig('test', 'http://local/v1', 'EMPTY'))
    gen.generate_with_context('Empty Hands', 'work', 'created', '', [], context={
        'source_facts': [{'fact_id': 'rf:1'}, {'fact_id': 'mf:1'}, {'fact_id': 'unrelated'}],
        'regeneration_feedback': {'operations': operations, 'text_repair_mode': 'patch',
            'previous_content': {'value': previous}, 'preservation_targets': preserve}})
    payload = json.loads(requests[0]['messages'][1]['content'].split('INPUT_JSON:\n')[1])
    assert payload['edit']['groups'][0]['preserve'] == preserve
    assert {f['fact_id'] for f in payload['source_facts']} == {'rf:1', 'mf:1'}


def test_second_round_keeps_a_successful_addition_and_requests_only_the_remaining_fact(monkeypatch):
    record, coarse, knowledge, selection, reasoning, _ = setup('text')
    requests = install(monkeypatch, [
        {'edits': {'edit_1': 'The exterior is red.'}}, {'edits': []},
        {'edits': {'edit_1': 'The tower has a roof clock.'}},
    ])
    gen = QwenLocalTextGenerator(QwenConfig('test', 'http://local/v1', 'EMPTY', max_token=2048))
    targets = selection['fine_grained_relation_selection']['primary_relations'][0]['verification_targets']
    targets[2]['requirement'] = 'must_include'
    repair_bases = []
    class Ranker:
        def rank_text_repair(self, context, bases):
            repair_bases.append(deepcopy(bases))
            return self.rank(context)

        def rank(self, context):
            items = []
            for candidate in context.text_candidates:
                item = {**candidate, **observed_candidate(candidate['verification_targets'], mode='text',
                    candidate_id=candidate['candidate_id'], status='missing')}
                item.update(source_candidate_id=candidate.get('source_candidate_id'),
                            generated_content=candidate['generated_content'])
                body = candidate['generated_content']['value']
                for check in item['observation']['fact_checks']:
                    if ((check['fact_id'] == 'rf:0001' and 'exterior is red' in body)
                            or (check['fact_id'] == 'rf:0003' and 'roof clock' in body)):
                        check['status'] = 'supported'
                items.append(item)
            return {'ranking_status': 'completed', 'ranking_model_calls': [],
                'text_ranking': {'best_candidate_id': items[0]['candidate_id'], 'ranked_candidates': items}}
    initial = {'candidate_id': 'text_001', 'target_modality': 'text', 'verification_targets': targets,
               'generated_content': {'type': 'text', 'value': 'Example Tower is depicted.'}}
    result = MMKGCPipeline(candidate_budget=2, text_generator=gen, ranking_engine=Ranker()).finish(
        PreparedEntity(record, 'text', coarse, knowledge, selection, reasoning, []),
        generation_result={'relation_alternation_generation': {'text_candidates': [initial], 'image_candidates': []},
                           'model_calls': []})
    repair = result['kg_aware_candidate_consistency_ranking']['stage3_regeneration']
    assert repair['attempts'] == 2 and repair['status'] == 'resolved'
    assert len(requests) == 3
    last = json.loads(requests[-1]['messages'][1]['content'].split('INPUT_JSON:\n')[1])
    assert last['edit']['groups'][0]['fact_ids'] == ['rf:0003']
    best = result['kg_aware_candidate_consistency_ranking']['text_ranking']['top_5_candidates'][0]
    assert best['source_candidate_id'] == 'text_001'
    assert best['generated_content']['value'] == 'Example Tower is depicted. The exterior is red. The tower has a roof clock.'
    assert len(result['model_calls'][0]['edit_calls']) == 2
    assert repair_bases[0]['text_safe_001']['generated_content']['value'] == 'Example Tower is depicted.'
    assert repair_bases[1]['text_safe_001_r2']['generated_content']['value'] == (
        'Example Tower is depicted. The exterior is red.')


def test_full_rewrite_is_reserved_for_an_unlocatable_assertion():
    from mmkgc.stages.text_reflection import _set_repair_mode
    task = {'previous_content': {'value': 'A supplied image shows two people.'}, 'operations': [{
        'check_id': 'scope:1', 'action': 'correct_scope', 'quote': 'not in the original text',
        'observed': 'not in the original text', 'expected': 'Carey Wilson created Empty Hands.'}]}
    _set_repair_mode(task)
    assert task['text_repair_mode'] == 'rewrite'
    assert task['rewrite_reason']


def test_restoration_includes_previously_supported_optional_information():
    from mmkgc.stages.text_reflection import remaining_operations
    *_, targets = setup('text')
    original = observed_candidate(targets, mode='text', status='supported')
    candidate = deepcopy(original)
    original['observation']['fact_checks'][2]['requirement'] = 'should_include'
    candidate['observation']['fact_checks'][2].update(status='missing', requirement='should_include')
    operations = remaining_operations(original, candidate)
    assert len(operations) == 1
    assert operations[0]['check_id'] == original['observation']['fact_checks'][2]['check_id']
    assert operations[0]['action'] == 'add'


def test_rewrite_prompt_carries_the_verified_fact_inventory(monkeypatch):
    from mmkgc.stages.text_reflection import preservation_targets
    candidate, operations = scope_problem()
    candidate['observation']['fact_checks'][0]['status'] = 'supported'
    keep = preservation_targets(candidate)
    requests = install(monkeypatch, ['Carey Wilson created Empty Hands.'])
    gen = QwenLocalTextGenerator(QwenConfig('test', 'http://local/v1', 'EMPTY'))
    gen.generate_with_context('Empty Hands', 'work', 'created', '', [], context={
        'source_facts': [{'fact_id': 'rf:1'}], 'regeneration_feedback': {
            'operations': operations, 'text_repair_mode': 'rewrite', 'previous_content': candidate['generated_content'],
            'preservation_targets': keep, 'rewrite_reason': 'The quoted assertion cannot be uniquely located'}})
    payload = json.loads(requests[0]['messages'][1]['content'].split('INPUT_JSON:\n')[1])
    assert payload['edit']['preserve'] == keep
    assert 'previous_text' not in payload['edit']
    assert payload['edit']['rewrite_reason']
