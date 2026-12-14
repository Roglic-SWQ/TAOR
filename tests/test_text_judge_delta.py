"""Incremental judging must preserve context, source boundaries and current scores."""
from copy import deepcopy
import json

import pytest

from mmkgc.ranking import text_judge_wire
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge, GPT4OMiniJudgeParseError, build_text_judge_prompt
from test_judge_rubrics import Client
from test_text_judge_scope import assertion, fixture, graph_fact
from test_text_judge_wire import wire_payload


def scene():
    old = "Carey Wilson created Empty Hands."
    context, candidate, payload = fixture(old, observed=assertion(old, "Carey Wilson", "Empty Hands"),
                                           values=(3, 4, 2, 4))
    target = deepcopy(candidate['verification_targets'][0])
    target.update(check_id='check:2', fact_id='rf:2', subject='Empty Hands', relation='releasedIn',
                  object='1924', direction='out', claim='Empty Hands was released in 1924.')
    candidate['verification_targets'].append(target)
    extra = {'fact_id': 'rf:2', 'subject': 'Empty Hands', 'relation': 'releasedIn',
             'object': '1924', 'direction': 'out', 'evidence_refs': ['kg:1']}
    context.to_prompt_payload = lambda: {'relation_facts': [graph_fact(), extra]}
    payload['observation']['fact_checks'].append({'check_id':'check:2', 'status':'missing',
        'verification_mode':'direct', 'observed':'Release date absent.', 'evidence':['text: Release date absent.'],
        'confidence':.99, 'reason':'Release date absent.', 'assertion':None})
    judged = GPT4OMiniRankingJudge(Client(wire_payload(payload)), use_rubrics=True).judge_text(context, candidate)
    base = deepcopy(candidate)
    base.update(observation=json.loads(json.dumps(judged.observation)),
                judge_rubrics=json.loads(json.dumps(judged.score.details)), hard_gate={'decision':'pass'})
    body = old + ' Empty Hands was released in 1924.'
    after = deepcopy(candidate)
    after.update(candidate_id='text_safe_001', source_candidate_id='text_001',
                 generated_content={'type':'text','value':body}, _text_judge_base=base)
    new_payload = deepcopy(payload)
    for name in new_payload['scores']:
        new_payload['scores'][name].update(score=4)
    new_payload['observation']['fact_checks'][1].update(status='supported',
        reason='Supported.', assertion=assertion('Empty Hands was released in 1924.', 'Empty Hands', '1924',
            subject_ref='target_entity',object_ref='other', relation='was released in'))
    wire = wire_payload(new_payload)
    wire['fact_checks'] = wire['fact_checks'][1:]
    wire['reuse_confirmed'] = ['check:1']
    wire['quotes'] = [q for q in wire['quotes'] if q['id']!='q1']
    for score in wire['scores'].values():score['evidence']=['reuse:1']
    return context, base, after, wire, new_payload


def test_incremental_addition_reuses_confirmed_checks_and_rescores_current_body():
    context, base, after, wire, _ = scene()
    client=Client(wire)
    result=GPT4OMiniRankingJudge(client,use_rubrics=True).judge_text(context,after)
    request=json.loads(client.calls[0][0].split('INPUT_JSON:\n')[1])
    assert request['DELTA_REVIEW']['recheck_ids']==['check:2']
    assert request['CANDIDATE_TEXT']==after['generated_content']['value']
    assert 'scores' not in request['DELTA_REVIEW']
    assert len(wire['fact_checks'])==1 and len(result.observation['fact_checks'])==2
    assert all(c['status']=='supported' for c in result.observation['fact_checks'])
    assert result.score.details['rubric_scores']['semantic_coverage']['score']==4
    assert base['judge_rubrics']['rubric_scores']['semantic_coverage']['score']==2
    assert list(result.score.details['text_delta_review']['reused_check_ids'])==['check:1']
    assert result.score.details['text_judge_provenance']['body_sha256']!=base['judge_rubrics']['text_judge_provenance']['body_sha256']


@pytest.mark.parametrize('problem',['missing_confirmation','missing_required','duplicate_confirmation','unknown_confirmation','duplicate_fresh','reserved_quote'])
def test_partial_or_ambiguous_delta_never_inherits_support(problem):
    context, _, after, wire, _ = scene()
    if problem=='missing_confirmation':wire['reuse_confirmed']=[]
    elif problem=='missing_required':wire['fact_checks']=[]
    elif problem=='duplicate_confirmation':wire['reuse_confirmed']*=2
    elif problem=='unknown_confirmation':wire['reuse_confirmed']=['other:check']
    elif problem=='duplicate_fresh':wire['fact_checks']*=2
    else:wire['quotes'].append({'id':'reuse:1','text':'Empty Hands'})
    with pytest.raises(GPT4OMiniJudgeParseError):
        GPT4OMiniRankingJudge(Client(wire,wire),use_rubrics=True).judge_text(context,after)


@pytest.mark.parametrize('problem',['preceding_context','sentence_qualification','source_changed','tampered_body','failed_base','no_provenance'])
def test_context_source_or_body_changes_force_full_recheck(problem):
    context, base, after, _, _ = scene()
    if problem=='preceding_context':after['generated_content']['value']='The image is a forgery. '+after['generated_content']['value']
    elif problem=='sentence_qualification':
        base['observation']['fact_checks'][0]['assertion']['quote']='Carey Wilson created Empty Hands'
        after['generated_content']['value']='Carey Wilson created Empty Hands only in a fictional story. Empty Hands was released in 1924.'
    elif problem=='source_changed':context.to_prompt_payload=lambda:{'relation_facts':[dict(graph_fact(),qualifiers={'uncertain':True})]}
    elif problem=='tampered_body':base['generated_content']['value']+=' Additional text.'
    elif problem=='failed_base':base['hard_gate']['decision']='reject'
    else:base['judge_rubrics'].pop('text_judge_provenance')
    request=json.loads(build_text_judge_prompt(context,after,use_rubrics=True).split('INPUT_JSON:\n')[1])
    assert 'DELTA_REVIEW' not in request


def test_retained_words_do_not_prevent_new_context_from_overriding_a_fact():
    context, base, after, wire, canonical = scene()
    after['generated_content']['value']+=' Carey Wilson did not create Empty Hands.'
    canonical['scores']['verified_fact_consistency']['score']=2
    canonical['scores']['entity_semantics']['score']=3
    canonical['observation']['fact_checks'][0].update(status='contradicted',reason='Explicit negation.',
        assertion=assertion('Carey Wilson did not create Empty Hands.','Carey Wilson','Empty Hands',relation='did not create'))
    override=wire_payload(canonical)
    override['reuse_confirmed']=[]
    result=GPT4OMiniRankingJudge(Client(override),use_rubrics=True).judge_text(context,after)
    assert result.observation['fact_checks'][0]['status']=='contradicted'
    assert not result.score.details['text_delta_review']['reused_check_ids']
    assert result.score.details['rubric_scores']['verified_fact_consistency']['score']==2


def test_semantic_correction_returns_only_the_affected_check_and_short_scores():
    context, candidate, canonical=fixture('Carey Wilson created Empty Hands.',
        observed=assertion('Carey Wilson created Empty Hands.','Carey Wilson','Empty Hands'))
    bad=wire_payload(canonical)
    bad['fact_checks'][0]['assertion']['subject']['text']='Not present'
    corrected=wire_payload(canonical)
    client=Client(bad,corrected)
    result=GPT4OMiniRankingJudge(client,use_rubrics=True).judge_text(context,candidate)
    assert len(client.calls)==2 and 'TARGETED_JUDGMENT_CORRECTION' in client.calls[1][0]
    assert result.observation['fact_checks'][0]['assertion']['subject']['text']=='Carey Wilson'


def test_scoring_correction_does_not_require_echoing_fact_checks_or_quotes():
    context,candidate,canonical=fixture('Carey Wilson did not create Empty Hands.',status='contradicted',
        observed=assertion('Carey Wilson did not create Empty Hands.','Carey Wilson','Empty Hands',relation='did not create'),
        values=(3,2,2,4))
    wire=wire_payload(canonical);bad=deepcopy(wire);bad['scores']['verified_fact_consistency']['score']=4
    fix=deepcopy(wire);fix['fact_checks']=[];fix['quotes']=[]
    client=Client(bad,fix)
    result=GPT4OMiniRankingJudge(client,use_rubrics=True).judge_text(context,candidate)
    assert len(client.calls)==2 and result.score.details['rubric_scores']['verified_fact_consistency']['score']==2
    assert client.calls[1][1]['properties']['fact_checks']['minItems']==0


def test_same_semantic_error_stops_after_one_corrective_call():
    context,base,after,wire,canonical=scene()
    # First response is complete but contradicts its own factual score.
    canonical['observation']['fact_checks'][0]['status']='contradicted'
    bad=wire_payload(canonical)
    after.pop('_text_judge_base')
    client=Client(bad,bad,bad)
    with pytest.raises(GPT4OMiniJudgeParseError) as exc:
        GPT4OMiniRankingJudge(client,use_rubrics=True).judge_text(context,after)
    assert len(client.calls)==2 and exc.value.details['contract_repair_retries']==1


def test_truncated_json_uses_one_short_complete_retry_without_echoing_the_fragment():
    context,candidate,canonical=fixture('Carey Wilson created Empty Hands.',
        observed=assertion('Carey Wilson created Empty Hands.','Carey Wilson','Empty Hands'))
    class RawClient:
        def __init__(self):self.calls=[]
        def complete_structured(self,prompt,schema):
            self.calls.append(prompt)
            return '{"BROKEN_TRUNCATED_FIXTURE":' if len(self.calls)==1 else json.dumps(wire_payload(canonical))
    client=RawClient()
    result=GPT4OMiniRankingJudge(client,use_rubrics=True).judge_text(context,candidate)
    assert len(client.calls)==2 and result.score.normalized_score==1
    assert 'BROKEN_TRUNCATED_FIXTURE' not in client.calls[1]
    assert 'Do not continue the fragment' in client.calls[1]


def test_engine_routes_private_base_to_judge_without_exporting_it_as_candidate_evidence():
    from pathlib import Path
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.ranking.engine import ModelFusionRankingEngine
    from mmkgc.ranking.profiles import Stage4Profile,LocalScorerConfig,GPT4OMiniJudgeConfig
    context,base,after,wire,_=scene()
    clean={k: deepcopy(v) for k,v in after.items() if k != '_text_judge_base'}
    real=build_ranking_context(context.entity_key,context.entity_label,'text',{},context.to_prompt_payload(),{},
        {'relation_alternation_generation':{'text_candidates':[clean]}},{})
    # Judge base needs a judgment made against this exact sanitized context.
    from mmkgc.ranking.context import candidate_ranking_context
    scoped=candidate_ranking_context(real,real.text_candidates[0])
    source_request=json.loads(build_text_judge_prompt(scoped,{**clean,'generated_content':base['generated_content']},use_rubrics=True).split('INPUT_JSON:\n')[1])
    base['judge_rubrics']['text_judge_provenance']=text_judge_wire.provenance(source_request)
    off=LocalScorerConfig(False,False,None,None)
    profile=Stage4Profile('delta',off,off,off,off,GPT4OMiniJudgeConfig(True,Path('unused'),120))
    client=Client(wire);engine=ModelFusionRankingEngine(profile=profile,scorers={'gpt4omini_judge':GPT4OMiniRankingJudge(client,use_rubrics=True)})
    result=engine.rank_text_repair(real,{clean['candidate_id']:base})
    ranked=result['text_ranking']['ranked_candidates'][0]
    assert 'DELTA_REVIEW' in client.calls[0][0]
    assert ranked['judge_rubrics']['text_delta_review']['reused_check_ids']==['check:1']
    assert '_text_judge_base' not in ranked
