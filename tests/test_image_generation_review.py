"""Semantic failures stop planning before SDXL and retain source-bound diagnostics."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.image_generation_review import (
    ImageSemanticValidationError, draft_text, require_reviews, review_prompt, review_schema, validate_review,
)
from mmkgc.adapters.qwen import QwenLocalImagePromptGenerator
from mmkgc.generation_prompts import generation_payload
from mmkgc.stages.generation import relation_alternation_generation
from mmkgc.stages.presentation import IMAGE_PRESENTATION_POLICY
from test_image_prompt_sequential import config, focus, DESCRIPTIONS, PROMPTS
from test_shared_fact_selection import selected, target, Images


def passed(ids=('rf:2', 'rf:3'), **updates):
    return {'status':'pass','main_subject':'Museum','depiction_kind':'evidence_based',
            'supported_fact_ids':list(ids),'missing_information':[],'issues':[], **updates}


def rejected(quote, code='wrong_subject', status='revise', ids=('rf:2',)):
    return passed(status=status, issues=[{'code':code,'draft_quote':quote,'fact_ids':list(ids),
        'reason':'The selected facts do not support this depicted subject or claim.'}],
        missing_information=['Supported visual content for the target'] if status=='insufficient_evidence' else [])


def transport(monkeypatch, replies):
    """Explicit responses include EVERY generation and independent review request."""
    captured = []
    responses = iter(replies)
    class Response:
        def __init__(self, content): self.content = content
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            return json.dumps({'choices':[{'finish_reason':'stop','message':{'content':self.content}}]}).encode()
    def send(req, timeout):
        body = json.loads(req.data)
        captured.append(json.JSONDecoder().raw_decode(body['messages'][-1]['content'].split('INPUT_JSON:\n')[1])[0])
        reply = next(responses)
        if isinstance(reply, Exception): raise reply
        return Response(reply if isinstance(reply, str) else json.dumps(reply))
    monkeypatch.setattr('mmkgc.adapters.qwen.request.urlopen', send)
    return captured


def context(budget=10):
    knowledge, selection, reasoning = selected()
    item = selection['fine_grained_relation_selection']['candidates'][0]
    from mmkgc.stages.generation import _model_generation_context
    result = _model_generation_context(knowledge, item, reasoning, 'image', '', '')
    result['presentation_context'] = {'policy_version':IMAGE_PRESENTATION_POLICY,
        'remaining_request_budget':budget,'previous_candidates':[]}
    return result


def good_sequence():
    return [focus(), {'image_description':DESCRIPTIONS[0]},
            {'positive_prompt':PROMPTS[0]}, passed()]


def test_one_final_review_binds_actual_prompt_focus_description_and_source_scope(monkeypatch):
    captured = transport(monkeypatch, good_sequence())
    inputs = context()
    inputs['reference_visual_observation'] = {'appearance':'PRIVATE_REFERENCE_APPEARANCE'}
    before = deepcopy(inputs)
    generator = QwenLocalImagePromptGenerator(config())
    result = generator.generate_with_context('Museum','museum','profile','',[],context=inputs)
    assert inputs == before
    assert [r['generation_step'] for r in captured] == ['focus','describe','compress','semantic_review']
    assert [r['reviewed_stage'] for r in captured if r['generation_step']=='semantic_review'] == ['compress']
    assert all('PRIVATE_REFERENCE_APPEARANCE' not in json.dumps(p) for p in captured)
    assert all(p['source_facts']==inputs['source_facts'] for p in captured)
    require_reviews(result['semantic_reviews'], result['focus_plan'], result['image_description'], result['positive_prompt'])
    with pytest.raises(ImageSemanticValidationError, match='actual compressed'):
        require_reviews(result['semantic_reviews'], result['focus_plan'], result['image_description'], 'Changed subject')
    call = generator.consume_last_call('Q1','image_001')
    assert len(call['sampling_attempts']) == 4
    assert len(call['semantic_review_calls']) == 1
    assert all('temperature' in attempt for attempt in call['sampling_attempts'])


def test_final_review_gets_one_targeted_rewrite_and_re_review(monkeypatch):
    bad = {'positive_prompt':'Museum red brick facade and arched entrance beside an authentic director chair, soft daylight, architectural photography.'}
    replies = [focus(), {'image_description':DESCRIPTIONS[0]}, bad, rejected('director chair'),
               {'positive_prompt':PROMPTS[0]}, passed()]
    captured = transport(monkeypatch, replies)
    generator = QwenLocalImagePromptGenerator(config())
    result = generator.generate_with_context('Museum','museum','profile','',[],context=context())
    assert result['positive_prompt']==PROMPTS[0]
    assert len(captured)==6
    calls = generator.consume_last_call('Q1','image_001')
    reviews = calls['semantic_reviews']
    assert [r['status'] for r in reviews if r['stage']=='compress']==['revise','pass']
    repair = json.dumps(captured[4], ensure_ascii=False)
    assert 'director chair' in repair and 'validation_error' in repair


@pytest.mark.parametrize('quote,code', [
    ('directorial debut','unsupported_claim'), ('director chair','wrong_subject'),
    ('Milouš Kvaček portrait','wrong_subject'), ('soccer player','relation_changed'),
    ('football uniform','ambiguous_depiction'), ('authentic street layout','unsupported_appearance'),
    ('official language crest','unsupported_appearance'),
])
def test_repeated_semantic_failure_never_returns_an_sdxl_prompt(monkeypatch, quote, code):
    bad = {'positive_prompt':f'Museum red brick facade and arched entrance beside {quote}, soft daylight, architectural photography.'}
    captured=transport(monkeypatch,[focus(), {'image_description':DESCRIPTIONS[0]}, bad,
        rejected(quote,code), bad, rejected(quote,code)])
    generator=QwenLocalImagePromptGenerator(config())
    with pytest.raises(ImageSemanticValidationError) as error:
        generator.generate_with_context('Entity','entity','profile','',[],context=context())
    assert error.value.failure_code=='semantic_rejected'
    assert len(captured)==6 and [p['generation_step'] for p in captured[:3]]==['focus','describe','compress']
    call=generator.consume_last_call('Q1','image_001')
    assert call['status']=='failed' and call['failure_code']=='semantic_rejected'
    assert call['failed_stage']=='compress'


def test_insufficient_evidence_stops_without_forcing_another_presentation(monkeypatch):
    captured=transport(monkeypatch,[focus(), {'image_description':DESCRIPTIONS[0]},
        {'positive_prompt':PROMPTS[0]}, rejected('red brick facade',status='insufficient_evidence')])
    generator=QwenLocalImagePromptGenerator(config())
    with pytest.raises(ImageSemanticValidationError) as error:
        generator.generate_with_context('Entity','entity','profile','',[],context=context())
    assert error.value.failure_code=='insufficient_evidence' and len(captured)==4


@pytest.mark.parametrize('failure', ['{}', OSError('endpoint unavailable')])
def test_review_failures_are_retried_once_and_never_treated_as_pass(monkeypatch, failure):
    captured=transport(monkeypatch,[focus(), {'image_description':DESCRIPTIONS[0]},
        {'positive_prompt':PROMPTS[0]}, failure, failure])
    generator=QwenLocalImagePromptGenerator(config())
    with pytest.raises(ImageSemanticValidationError) as error:
        generator.generate_with_context('Entity','entity','profile','',[],context=context())
    assert error.value.failure_code=='review_incomplete' and len(captured)==5
    call=generator.consume_last_call('Q1','image_001')
    assert all(r['status']=='failed' for r in call['semantic_review_calls'])


def test_review_and_rewrites_share_budget_and_cannot_skip_final_review(monkeypatch):
    bad={'positive_prompt':'Museum red brick facade and arched entrance beside an authentic director chair, soft daylight, architectural photography.'}
    replies=[focus(), {'image_description':DESCRIPTIONS[0]}, bad, rejected('director chair'),
             {'positive_prompt':PROMPTS[0]}]
    captured=transport(monkeypatch,replies)
    with pytest.raises(ImageSemanticValidationError) as error:
        QwenLocalImagePromptGenerator(config()).generate_with_context('Museum','museum','profile','',[],context=context(5))
    assert len(captured)==5 and error.value.failure_code=='review_incomplete'


def test_semantically_failed_prompt_is_not_used_but_valid_prompt_fills_its_slot(monkeypatch):
    bad={'positive_prompt':'Museum red brick facade and arched entrance beside an authentic director chair, soft daylight, architectural photography.'}
    captured=transport(monkeypatch,[focus(), {'image_description':DESCRIPTIONS[0]}, bad,
        rejected('director chair'), bad, rejected('director chair'), *good_sequence()])
    knowledge, selection, reasoning=selected()
    result=relation_alternation_generation(target(),'image',knowledge,reasoning,selection,None,
        QwenLocalImagePromptGenerator(config()),Images(),candidate_budget=2)
    data=result['relation_alternation_generation']
    assert [c['candidate_id'] for c in data['image_candidates']]==['image_001', 'image_002']
    assert len(result['generated_image_artifacts'])==2
    assert data['image_candidates'][0]['metadata']['image_candidate_kind']=='seed_variant'
    assert data['image_candidates'][0]['metadata']['prompt_source_candidate_id']=='image_002'
    assert data['image_prompt_search']['shortfall']==0
    assert data['image_prompt_search']['status']=='generated'
    assert data['image_prompt_search']['seed_variant_count']==1
    assert data['image_prompt_search']['semantic_failures'][0]['failure_code']=='semantic_rejected'
    assert data['image_prompt_search']['requests']==len(captured)==10
    assert len(data['image_candidates'][0]['metadata']['semantic_reviews'])==1


@pytest.mark.parametrize('failure_code', ['semantic_rejected', 'insufficient_evidence', 'review_incomplete'])
def test_all_failed_reviews_are_reported_and_persisted_without_calling_sdxl(monkeypatch, tmp_path, failure_code):
    from mmkgc.io.writer import RunWriter
    from mmkgc.pipeline import MMKGCPipeline
    from test_generation_only import prepared

    class NoImages:
        def generate(self, *args, **kwargs):
            raise AssertionError('Rejected planning must never reach SDXL')

    bad={'positive_prompt':'Museum red brick facade and arched entrance beside an authentic director chair, soft daylight, architectural photography.'}
    if failure_code=='semantic_rejected':
        replies=[focus(), {'image_description':DESCRIPTIONS[0]}, bad, rejected('director chair'), bad, rejected('director chair')]
    elif failure_code=='insufficient_evidence':
        replies=[focus(), {'image_description':DESCRIPTIONS[0]}, {'positive_prompt':PROMPTS[0]},
                 rejected('red brick facade',status='insufficient_evidence')]
    else:
        replies=[focus(), {'image_description':DESCRIPTIONS[0]}, {'positive_prompt':PROMPTS[0]},
                 OSError('unavailable'),OSError('unavailable')]
    captured=transport(monkeypatch,replies)
    engine=MMKGCPipeline(candidate_budget=1, image_prompt_generator=QwenLocalImagePromptGenerator(config()),
                        image_generator=NoImages(),skip_stage4=True)
    result=engine.finish(prepared())
    assert result['final']['generation_status']=='semantic_review_failed'
    search=result['final']['image_prompt_search']
    assert search['generated_image_count']==0 and search['shortfall']==1
    assert search['semantic_failures']==[{'candidate_id':'image_001','failure_code':failure_code,'failed_stage':'compress'}]
    assert search['requests']==len(captured)
    expected_reviews=2 if failure_code in {'semantic_rejected','review_incomplete'} else 1
    assert search['semantic_review_requests']==expected_reviews
    assert result['generated_image_artifacts']==[]
    writer=RunWriter(tmp_path,'rejected',{})
    writer.write_entity(result)
    saved=json.loads((writer.entities_dir/'Q1'/'3_relation_alternation_generation.json').read_text())
    assert saved['data']['image_prompt_search']['semantic_failures']==search['semantic_failures']


def test_valid_conceptual_expression_is_not_rejected_for_missing_exact_appearance(monkeypatch):
    seq=good_sequence()
    seq[3]=passed(depiction_kind='conceptual', missing_information=['Exact exterior dimensions'])
    transport(monkeypatch,seq)
    result=QwenLocalImagePromptGenerator(config()).generate_with_context('Museum','museum','profile','',[],context=context())
    assert result['semantic_reviews'][0]['depiction_kind']=='conceptual'


@pytest.mark.parametrize('change', ['unknown_fact','fabricated_excerpt','pass_with_issue','empty_basis','unclear_pass'])
def test_review_contract_rejects_unverifiable_or_contradictory_verdicts(change):
    payload=generation_payload('Museum','museum','profile','',[],context())
    value=rejected('red brick texture')
    if change=='unknown_fact': value['issues'][0]['fact_ids']=['unknown']
    elif change=='fabricated_excerpt': value['issues'][0]['draft_quote']='not actually in draft'
    elif change=='pass_with_issue': value['status']='pass'
    elif change=='empty_basis': value=passed(supported_fact_ids=[])
    else: value=passed(depiction_kind='unclear')
    with pytest.raises(ValueError): validate_review(value,payload,'compress',PROMPTS[0])


def test_review_schema_separates_fact_ids_from_source_evidence_ids():
    payload = {'source_facts': [{'fact_id': 'rf:1', 'evidence_refs': ['existing:text']}],
               'identity_context': {'evidence_refs': ['existing:text']},
               'focus_plan': {'visual_focus': 'Museum'}, 'candidate_description': 'Museum facade'}
    schema = review_schema(payload)['properties']
    assert schema['supported_fact_ids']['items']['enum'] == ['rf:1']
    assert schema['source_evidence_ids']['items']['enum'] == ['existing:text']
    assert schema['issues']['items']['properties']['fact_ids']['items']['enum'] == ['rf:1']
    value = passed(ids=('rf:1',), source_evidence_ids=['existing:text'])
    checked = validate_review(value, payload, 'compress', PROMPTS[0])
    assert checked['source_evidence_ids'] == ['existing:text']
    with pytest.raises(ValueError, match='source evidence'):
        validate_review(passed(ids=('existing:text',)), payload, 'compress', PROMPTS[0])


def test_review_prompt_separates_rendering_from_appearance_and_binds_literal_draft():
    payload=generation_payload('Kooky','movie','profile','',[],context())
    prompt=review_prompt(payload,'compress',PROMPTS[0])
    value=json.loads(prompt.split('INPUT_JSON:\n')[1])
    assert value['draft']==draft_text('compress',PROMPTS[0])
    assert 'NO fixed presentation' in prompt
    assert 'Affiliation does not establish a playing role' in prompt
    assert 'drafts, not evidence' in prompt


@pytest.mark.parametrize('kind', ['soccer club', 'movie', 'book', 'novel', 'album', 'song', 'artwork'])
def test_generation_uses_entity_context_without_type_presentation_plan(kind):
    from test_shared_fact_selection import selected
    from mmkgc.stages.generation import _model_generation_context
    from mmkgc.generation_prompts import (
        generation_payload, build_generation_prompt, build_image_description_prompt, build_image_focus_prompt,
    )
    knowledge, selection, reasoning = selected()
    profile = knowledge['stage1_v3']['entity_profile']
    profile['primary_type'] = kind
    item = selection['fine_grained_relation_selection']['candidates'][0]
    ctx = _model_generation_context(knowledge, item, reasoning, 'image', '', '')
    assert ctx['identity_context']['primary_type'] == kind
    assert ctx['identity_context']['core_identity'] == profile['core_identity']
    assert [fact['fact_id'] for fact in ctx['source_facts']] == item['fact_ids']
    payload = generation_payload('Example', kind, 'profile', '', [], ctx)
    prompts = [build_image_focus_prompt(payload), build_image_description_prompt(payload), build_generation_prompt('image', payload)]
    assert all('representation_plan' not in prompt for prompt in prompts)
    assert all(profile['core_identity'] in prompt for prompt in prompts)
    assert all('source_facts' in prompt and 'identity_context' in prompt for prompt in prompts)
    assert 'reference_visual_observation' not in ctx

