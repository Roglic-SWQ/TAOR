"""Retained prose triggers comparison, without assuming either Judge was right."""
from copy import deepcopy
import json

import pytest

from mmkgc.observation import bind_observation, repair_is_eligible
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
from mmkgc.ranking.text_repair_review import retained_verdict_conflicts
from mmkgc.stages.text_reflection import assess_text_repair
from test_judge_rubrics import Client
from test_text_judge_scope import assertion, fixture
from test_text_judge_wire import wire_payload


def comparison_fixture():
    body = 'Carey Wilson created Empty Hands.'
    context, original, canonical = fixture(body, observed=assertion(body, 'Carey Wilson', 'Empty Hands'))
    observation = bind_observation(canonical['observation'], original['verification_targets'], 'text', 'text_001')
    original.update(observation=observation, hard_gate={'decision': 'pass'})
    revised = deepcopy(original)
    revised.update(candidate_id='text_safe_001', source_candidate_id='text_001')
    revised['generated_content']['value'] += ' A supplied image depicts a person.'
    revised['observation']['fact_checks'][0]['status'] = 'uncertain'
    conflicts = retained_verdict_conflicts(original, revised)
    return context, original, revised, canonical, conflicts


def response(canonical, *, verdict='consistent'):
    wire = wire_payload(canonical)
    quote = canonical['scores']['entity_semantics']['evidence'][0].removeprefix('text:').strip()
    return {'judgments': {'a': deepcopy(wire), 'b': deepcopy(wire)}, 'comparisons': [{
        'check_id': 'check:1', 'verdict': verdict, 'reason': 'The same source-bound assessment applies to both bodies.',
        'context_evidence': {'a': quote, 'b': quote}}]}


def test_retained_words_only_trigger_review_and_never_override_a_fact_verdict():
    _, original, revised, _, conflicts = comparison_fixture()
    assert conflicts[0]['check_id'] == 'check:1'
    assert revised['observation']['fact_checks'][0]['status'] == 'uncertain'
    revised['generated_content']['value'] = 'A supplied image depicts a person.'
    assert retained_verdict_conflicts(original, revised) == []
    revised['generated_content']['value'] = original['generated_content']['value']
    revised['observation']['fact_checks'][0]['evidence_refs'] = ['another:source']
    assert retained_verdict_conflicts(original, revised) == []


def test_one_comparison_revalidates_both_actual_bodies_and_all_four_scores():
    context, original, revised, canonical, conflicts = comparison_fixture()
    client = Client(response(canonical))
    results, comparisons, call = GPT4OMiniRankingJudge(client, use_rubrics=True).review_text_repair(
        context, original, revised, conflicts)
    assert len(client.calls) == 1
    assert all(r.observation['fact_checks'][0]['status'] == 'supported' for r in results)
    assert all(r.score.normalized_score == 1 for r in results)
    assert comparisons[0]['verdict'] == 'consistent'
    assert call['kind'] == 'text_repair_comparison'
    request = json.loads(client.calls[0][0].split('INPUT_JSON:\n')[1])
    assert request['bodies']['a']['CANDIDATE_TEXT'] == original['generated_content']['value']
    assert request['bodies']['b']['CANDIDATE_TEXT'] == revised['generated_content']['value']
    assert 'previous_judgments' not in request


def test_comparison_can_correct_an_initially_inflated_supported_verdict_in_both_bodies():
    text = 'The image is created by Carey Wilson.'
    actual = assertion(text, 'The image', 'Carey Wilson', subject_ref='supplied_image',
        object_ref='other', scope='supplied_image', participants=False, scope_match=False, relation='is created by')
    context, original, canonical = fixture(text, status='missing', observed=actual, values=(2, None, 1, 4))
    original['observation'] = bind_observation(canonical['observation'], original['verification_targets'], 'text', 'text_001')
    original['observation']['fact_checks'][0]['status'] = 'supported'
    revised = deepcopy(original)
    revised.update(candidate_id='text_safe_001', source_candidate_id='text_001')
    revised['observation']['fact_checks'][0]['status'] = 'missing'
    conflicts = retained_verdict_conflicts(original, revised)
    results, _, _ = GPT4OMiniRankingJudge(Client(response(canonical)), use_rubrics=True).review_text_repair(
        context, original, revised, conflicts)
    assert [r.observation['fact_checks'][0]['status'] for r in results] == ['missing', 'missing']
    assert all(r.score.normalized_score < 1 for r in results)


@pytest.mark.parametrize('problem', ['fake_quote', 'different_verdicts', 'changed_without_change', 'duplicate_id',
                                    'unknown_id', 'invalid_participant', 'uncertain_consistent', 'missing_dimension'])
def test_invalid_comparison_is_bounded_and_cannot_silently_reconcile_scores(problem):
    context, original, revised, canonical, conflicts = comparison_fixture()
    data = response(canonical)
    if problem == 'fake_quote': data['comparisons'][0]['context_evidence']['b'] = 'Invented words.'
    elif problem == 'different_verdicts':
        data['judgments']['b']['fact_checks'][0]['status'] = 'uncertain'
    elif problem == 'changed_without_change': data['comparisons'][0]['verdict'] = 'context_changed'
    elif problem == 'duplicate_id': data['comparisons'].append(deepcopy(data['comparisons'][0]))
    elif problem == 'unknown_id': data['comparisons'][0]['check_id'] = 'other:check'
    elif problem == 'invalid_participant':
        data['judgments']['b']['fact_checks'][0]['assertion']['subject']['text'] = 'not in quote'
    elif problem == 'uncertain_consistent':
        for body in data['judgments'].values(): body['fact_checks'][0]['confidence'] = .1
    elif problem == 'missing_dimension': del data['judgments']['b']['scores']['semantic_coverage']
    client = Client(data)
    with pytest.raises(Exception) as caught:
        GPT4OMiniRankingJudge(client, use_rubrics=True).review_text_repair(context, original, revised, conflicts)
    assert len(client.calls) == 1
    assert caught.value.model_call['status'] == 'failed'


def test_unresolved_review_blocks_selection_without_claiming_text_was_deleted():
    _, original, revised, _, _ = comparison_fixture()
    revised['repair_review_status'] = 'incomplete'
    assert assess_text_repair(original, revised) == 'review_incomplete'
    assert not repair_is_eligible(original, revised)


def test_changed_context_requires_a_literal_different_span_and_can_preserve_a_regression():
    context, original, revised, canonical, conflicts = comparison_fixture()
    addition = 'Here, Empty Hands means the supplied picture, not the work.'
    revised['generated_content']['value'] += ' ' + addition
    data = response(canonical, verdict='context_changed')
    data['comparisons'][0]['context_evidence']['b'] = addition
    changed = data['judgments']['b']['fact_checks'][0]
    changed.update(status='missing')
    changed['assertion'].update(scope='supplied_image', scope_match=False, participants_match=False)
    changed['assertion']['object']['referent'] = 'supplied_image'
    data['judgments']['b']['scores']['verified_fact_consistency']['score'] = None
    data['judgments']['b']['scores']['entity_semantics']['score'] = 2
    results, rows, _ = GPT4OMiniRankingJudge(Client(data), use_rubrics=True).review_text_repair(
        context, original, revised, conflicts)
    assert rows[0]['verdict'] == 'context_changed'
    assert results[0].observation['fact_checks'][0]['status'] == 'supported'
    assert results[1].observation['fact_checks'][0]['status'] == 'missing'


@pytest.mark.parametrize('review', ['supported', 'old_wrong', 'unresolved', 'transport_failure', 'unavailable'])
def test_reflection_reviews_once_and_merges_only_a_confirmed_result(monkeypatch, review):
    from test_fact_observation import setup, observed_candidate
    from mmkgc.stages.generation import build_stage3_feedback
    from mmkgc.stages.text_reflection import run_text_reflection
    record, _, knowledge, selection, reasoning, targets = setup('text')
    targets[0]['requirement'] = 'should_include'
    original = observed_candidate(targets, mode='text')
    original['generated_content']['value'] = 'Example Tower is a tower.'
    ranking = {'ranking_status': 'completed', 'text_ranking': {
        'ranked_candidates': [original], 'best_candidate_id': original['candidate_id']}}
    generation = {'text_candidates': [original], 'image_candidates': []}
    feedback = build_stage3_feedback(ranking, attempt=1, generation=generation)
    revised = deepcopy(original)
    revised.update(candidate_id='text_safe_001', source_candidate_id='text_001')
    revised['generated_content']['value'] += ' Its exterior is red.'
    revised['observation']['fact_checks'][0]['status'] = 'missing'
    revised['observation']['fact_checks'][1]['status'] = 'supported'
    # The literal identity quote survived; it is the Judge verdict that changed.
    monkeypatch.setattr('mmkgc.stages.text_reflection.safer_relation_alternation_generation',
        lambda *a, **k: {'model_calls': [], 'relation_alternation_generation': {
            'text_candidates': [revised], 'image_candidates': []}})
    calls = []
    def compare(old, new, conflicts):
        calls.append(conflicts)
        if review == 'transport_failure': raise TimeoutError('comparison timed out')
        a, b = deepcopy(old), deepcopy(new)
        if review == 'supported':
            b['observation']['fact_checks'][0]['status'] = 'supported'
        elif review == 'old_wrong':
            a['observation']['fact_checks'][0]['status'] = 'missing'
            a['final_score'] = .2
        b['repair_review_status'] = 'incomplete' if review == 'unresolved' else 'completed'
        return a, b, {'status': 'scored', 'review_version': 'test', 'comparisons': []}
    _, result, _, judge_calls = run_text_reflection(record, knowledge, reasoning, selection, object(), 2,
        generation, ranking, feedback, lambda _: {'text_ranking': {'ranked_candidates': [revised]},
        'ranking_status': 'completed'}, compare_retry=None if review == 'unavailable' else compare)
    trace = result['stage3_regeneration']
    assert trace['attempts'] == 1
    assert len(calls) == (0 if review == 'unavailable' else 1)
    if review in {'supported', 'old_wrong'}:
        assert trace['status'] == 'resolved'
        assert result['text_ranking']['best_candidate_id'] == 'text_safe_001'
    else:
        assert trace['status'] == 'review_incomplete'
        assert result['text_ranking']['best_candidate_id'] == 'text_001'
        assert trace['attempt_history'][0]['candidates'][0]['lost_verified_facts'] == []
    if review == 'old_wrong':
        parent = next(c for c in result['text_ranking']['ranked_candidates'] if c['candidate_id'] == 'text_001')
        assert parent['observation']['fact_checks'][0]['status'] == 'missing'
        assert parent['final_score'] == .2
    # Caller-owned initial scores/observations are still auditable.
    assert original['observation']['fact_checks'][0]['status'] == 'supported'


def test_engine_replaces_both_judgments_and_recalculates_the_existing_fusion():
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.ranking.engine import ModelFusionRankingEngine
    from pathlib import Path
    from mmkgc.ranking.profiles import Stage4Profile, GPT4OMiniJudgeConfig, LocalScorerConfig
    from test_text_judge_scope import graph_fact
    context, original, revised, canonical, conflicts = comparison_fixture()
    data = response(canonical)
    for body in data['judgments'].values(): body['scores']['textual_usability']['score'] = 2
    judge = GPT4OMiniRankingJudge(Client(data), use_rubrics=True)
    disabled = LocalScorerConfig(False, False, None, None)
    profile = Stage4Profile('comparison-test', disabled, disabled, disabled, disabled,
                            GPT4OMiniJudgeConfig(True, Path('unused.yaml'), 120))
    engine = ModelFusionRankingEngine(profile=profile,
                                      scorers={'gpt4omini_judge': judge})
    real_context = build_ranking_context('entity:1', 'Empty Hands', 'text', {},
        {'relation_facts': [graph_fact()]}, {}, {'relation_alternation_generation': {
            'text_candidates': [original]}}, {})
    for candidate in (original, revised):
        candidate.update(model_scores={'sentence_bert': .8, 'gpt4omini_judge': 1},
                         judge_rubrics={'old': True}, final_score=1)
    a, b, call = engine.review_text_repair(real_context, original, revised, conflicts)
    assert a['judge_rubrics']['rubric_scores']['textual_usability']['score'] == 2
    assert b['judge_rubrics']['rubric_scores']['textual_usability']['score'] == 2
    assert a['model_scores']['sentence_bert'] == b['model_scores']['sentence_bert'] == .8
    assert a['final_score'] == pytest.approx(.3 * .8 + .7 * (10 / 12))
    assert a['final_score'] == b['final_score']
    assert call['previous_judgments']['a']['final_score'] == 1
