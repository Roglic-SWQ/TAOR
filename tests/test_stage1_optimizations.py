"""Bound false-rejection review, select usable text, and stop repeated streams."""
from io import BytesIO
import json
import time

import pytest

from mmkgc.adapters.entity_identity import IdentityGroundingError
from mmkgc.adapters.semantic_identity import SCHEMA, REVIEW_SCHEMA, revalidate
from mmkgc.adapters.source_stream import read_source_completion
from mmkgc.adapters.source_text_triples import source_response_recovery_reason
from mmkgc.data import MKGWDataStore
from mmkgc.data.text_sources import text_source_issue
from mmkgc.stages.semantic import KNOWLEDGE_REQUEST_CONTEXT, StrictJsonStagePlanner
from test_data import make_fixture, write
from test_semantic_identity import setup
from test_stage1_source_bound import reply
from test_triple_modeling import example


def identity_planner(decisions):
    text = 'Example is an action film.'
    record, coarse, inputs = setup(text, 'Example')
    observed = []
    decisions = iter(decisions)

    def complete(prompt):
        payload = json.loads(prompt.split('INPUT_JSON:\n')[1])
        observed.append((payload, KNOWLEDGE_REQUEST_CONTEXT.get()['deadline']))
        if payload.get('schema') == SCHEMA:
            return json.dumps({'status': 'resolved', 'identity_quote': text, 'type_phrase': 'movie'})
        if payload.get('schema') == REVIEW_SCHEMA:
            decision = next(decisions)
            return json.dumps({'decision': decision,
                'evidence_sentence_ids': ['s1'], 'reason': 'The original sentence identifies the target type.'})
        return json.dumps({'extracted_triples': [], 'uncertain_aspects': []})

    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    planner.source_identity_mode = 'semantic'
    return planner, record, coarse, inputs, observed


def test_negative_review_gets_one_reconsideration_without_reextracting_or_extending_deadline():
    planner, record, coarse, inputs, observed = identity_planner(['not_supported', 'supported'])
    result = planner.build_knowledge(record, 'image', coarse)
    assert [p['schema'] for p, _ in observed].count(SCHEMA) == 1
    reviews = [p for p, _ in observed if p['schema'] == REVIEW_SCHEMA]
    assert len(reviews) == 2
    assert reviews[0]['source'] == reviews[1]['source']
    assert reviews[0]['proposed_identity'] == reviews[1]['proposed_identity']
    assert reviews[1]['reconsideration']['previous_decision'] == 'not_supported'
    assert len({deadline for _, deadline in observed}) == 1
    assert planner.calls[0]['semantic_review_retries'] == 1
    assert planner.calls[0]['attempts'][0]['reviews'][0]['semantic_decision'] == 'not_supported'
    revalidate(inputs, result['identity_grounding'])


@pytest.mark.parametrize('decisions,expected_requests', [
    (['not_supported', 'not_supported'], 2),
    (['insufficient_evidence', 'insufficient_evidence'], 2),
    (['contradicted'], 1),
])
def test_review_still_rejects_after_bounded_reconsideration(decisions, expected_requests):
    planner, record, coarse, _, observed = identity_planner(decisions)
    with pytest.raises(IdentityGroundingError):
        planner.build_knowledge(record, 'image', coarse)
    assert sum(p['schema'] == REVIEW_SCHEMA for p, _ in observed) == expected_requests
    assert len(observed) <= 4
    assert planner.calls[0]['failure_category'] in {'semantic_rejected', 'insufficient_evidence'}


def test_wrong_type_proposal_can_be_reextracted_once_after_review_rejection():
    record, coarse, inputs = setup('2013 single by Example Artist', 'Example Song')
    observed, reviews = [], []

    def complete(prompt):
        payload = json.loads(prompt.split('INPUT_JSON:\n')[1])
        observed.append((payload, KNOWLEDGE_REQUEST_CONTEXT.get()['deadline']))
        if payload['schema'] == SCHEMA:
            phrase = 'music single' if 'validation_errors' in payload else 'music album'
            return json.dumps({'status': 'resolved', 'identity_quote': record.description, 'type_phrase': phrase})
        if payload['schema'] == REVIEW_SCHEMA:
            phrase = payload['proposed_identity']['type_phrase']
            reviews.append(phrase)
            return json.dumps({'decision': 'supported' if phrase == 'music single' else 'not_supported',
                'evidence_sentence_ids': ['s1'], 'reason': 'The source says single rather than album.'})
        return json.dumps({'extracted_triples': [], 'uncertain_aspects': []})

    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    planner.source_identity_mode = 'semantic'
    result = planner.build_knowledge(record, 'image', coarse)
    assert result['identity_grounding']['primary_type'] == 'song'
    assert reviews == ['music album', 'music album', 'music single']
    assert planner.calls[0]['semantic_review_retries'] == 1
    assert planner.calls[0]['semantic_identity_reextractions'] == 1
    assert len({d for _, d in observed}) == 1
    revalidate(inputs, result['identity_grounding'])


def test_nameless_metadata_hides_familiar_title_only_in_model_prompt():
    from mmkgc.adapters.semantic_identity import extract_prompt, review_prompt
    _, _, inputs = setup('2013 single by Example Artist', 'Major Distribution')
    before = json.dumps(inputs, sort_keys=True)
    proposal = {'identity_quote': '2013 single by Example Artist', 'type_phrase': 'music single'}
    for prompt in (extract_prompt(inputs), review_prompt(inputs, proposal)):
        payload = json.loads(prompt.split('INPUT_JSON:\n')[1])
        assert payload['target']['reference'] == '__TARGET__'
        assert 'Major Distribution' not in prompt
    assert json.dumps(inputs, sort_keys=True) == before


@pytest.mark.parametrize('label,short,abstract,issue', [
    ('Questing, Not Coasting', 'single by Maxïmo Park',
     'Quicken the Heart is the third studio album by Maxïmo Park.', 'different_opening_subject'),
    ('Ricochet', '1991 film directed by Russell Mulcahy',
     'A ricochet is a rebound. Ricochet may also refer to:', 'disambiguation'),
    ('Major Distribution', '2013 single by 50 Cent, Snoop Dogg, Jeezy',
     'Major Distribution may refer to: one song or another song', 'disambiguation'),
])
def test_bad_abstract_falls_back_to_short_source_without_modifying_dataset(tmp_path, label, short, abstract, issue):
    root = make_fixture(tmp_path)
    info_path = root / 'entity_info.json'
    info = json.loads(info_path.read_text())
    info['Q1'].update(label=label, description=short)
    info_path.write_text(json.dumps(info))
    path = root / 'entity_texts.tsv'
    write(path, 'entity_key\tabstract_status\tabstract\nQ1\tfound\t' + abstract + '\n')
    before = path.read_bytes()
    store = MKGWDataStore(root)
    assert store.entity_metadata(0)['description'] == short
    assert store.text_source_selection['Q1']['abstract_issue'] == issue
    assert store.text_source_selection['Q1']['fallback_used'] is True
    assert store.build_record(0, 'image').description == short
    assert path.read_bytes() == before


def test_disambiguation_with_no_usable_fallback_is_missing_text(tmp_path):
    root = make_fixture(tmp_path)
    path = root / 'entity_info.json'
    info = json.loads(path.read_text())
    info['Q1']['description'] = 'Example Film may refer to: several works'
    path.write_text(json.dumps(info))
    write(root / 'entity_texts.tsv', 'entity_key\tabstract_status\tabstract\nQ1\tfound\tExample Film may refer to: several works\n')
    store = MKGWDataStore(root)
    assert store.entity_metadata(0)['description'] == ''
    assert store.text_source_selection['Q1']['selected_source'] == 'none'


@pytest.mark.parametrize('text,label,aliases', [
    ('A cofactor for DNA synthesis.', 'Folic acid', ()),
    ('AC/DC is an Australian rock band.', 'AC_DC', ()),
    ('John Griffith London was an American author.', 'Jack London', ['John Griffith London']),
    ('This is an ancient settlement.', 'Example', ()),
])
def test_source_selection_preserves_unnamed_summaries_and_known_aliases(text, label, aliases):
    assert text_source_issue(text, label, aliases) is None


@pytest.mark.parametrize('label,short,text', [
    ('Lee Tergesen', 'American actor', 'Lee Allen Tergesen is an American actor.'),
    ('Kanye West', 'American rapper', 'Ye was an American rapper and record producer.'),
    ('Example', 'British film producer', 'Another Full Name is a film director.'),
])
def test_different_names_alone_never_trigger_automatic_source_replacement(label, short, text):
    assert text_source_issue(text, label, short_description=short) is None


class EventStream(BytesIO):
    headers = {'Content-Type': 'text/event-stream; charset=utf-8'}


def sse(contents, finish=True):
    lines = []
    for content in contents:
        value = {'model': 'qwen', 'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': None}]}
        lines.append(b'data: ' + json.dumps(value).encode() + b'\n\n')
    if finish:
        lines.append(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
        lines.append(b'data: {"choices":[],"usage":{"completion_tokens":20}}\n\n')
        lines.append(b'data: [DONE]\n\n')
    return b''.join(lines)


def test_stream_repetition_disconnects_before_consuming_remaining_generation():
    triple = json.dumps({'subject': '__TARGET__', 'relation': 'located in', 'object': 'Indian Ocean'})
    raw = sse(['{"extracted_triples":[', *[triple + ','] * 100])
    stream, event = EventStream(raw), {}
    result = read_source_completion(stream, event=event)
    assert stream.tell() < len(raw) / 5
    assert result['choices'][0]['finish_reason'] == 'client_repetition'
    assert event == {'client_stop_reason': 'repeated_triples', 'stream_disconnected': True}
    assert source_response_recovery_reason(result['choices'][0]['message']['content'], []) == 'repeated_triples'


def test_stream_keeps_distinct_triples_and_usage_and_accepts_json_transport():
    triples = [{'subject': '__TARGET__', 'relation': 'value', 'object': str(i)} for i in range(8)]
    raw = json.dumps({'extracted_triples': triples, 'uncertain_aspects': []})
    result = read_source_completion(EventStream(sse([raw[i:i+7] for i in range(0, len(raw), 7)])))
    assert result['choices'][0]['message']['content'] == raw
    assert result['usage']['completion_tokens'] == 20
    assert read_source_completion(BytesIO(json.dumps(result).encode())) == result


def test_unfinished_stream_and_expired_stage_do_not_authorize_partial_json():
    with pytest.raises(TimeoutError, match='terminal finish'):
        read_source_completion(EventStream(sse(['{"extracted_triples":'], finish=False)))
    with pytest.raises(TimeoutError, match='time budget'):
        read_source_completion(EventStream(sse(['{}'])), deadline=time.perf_counter() - 1)


def test_qwen_adapter_streams_source_extraction_and_records_the_early_stop(monkeypatch):
    from mmkgc.adapters.qwen import QwenConfig, QwenLocalSemanticStagePlanner
    from mmkgc.adapters.source_text_triples import SCHEMA as SOURCE_SCHEMA
    triple = json.dumps({'subject': '__TARGET__', 'relation': 'located in', 'object': 'Indian Ocean'})
    stream = EventStream(sse(['{"extracted_triples":[', *[triple + ','] * 100]))
    requests = []

    def send(req, timeout):
        requests.append(json.loads(req.data))
        return stream

    monkeypatch.setattr('mmkgc.adapters.qwen.request.urlopen', send)
    planner = QwenLocalSemanticStagePlanner(QwenConfig('Qwen/test', 'http://127.0.0.1:12345/v1', 'EMPTY'))
    call = {'stage': 'stage1_knowledge', 'contract_repair_retries': 0, 'network_attempts': []}
    token = KNOWLEDGE_REQUEST_CONTEXT.set({'deadline': time.perf_counter() + 60, 'call': call})
    try:
        raw = planner._complete_prompt('Extract original source.\nINPUT_JSON:\n' + json.dumps({'schema': SOURCE_SCHEMA}))
    finally:
        KNOWLEDGE_REQUEST_CONTEXT.reset(token)
    assert requests[0]['stream'] is True
    assert 'guided_json' not in requests[0]
    assert stream.closed
    assert call['network_attempts'][0]['finish_reason'] == 'client_repetition'
    assert source_response_recovery_reason(raw, call['network_attempts']) == 'repeated_triples'


def test_repetition_takes_precedence_over_length_and_bounds_entity_recovery():
    record, coarse, _, _ = example()
    text = 'Museum is a museum. ' + 'Museum has a red facade. ' * 12
    record.existing_modalities['text'] = text
    calls = []
    data = reply()
    data['extracted_triples'] *= 4
    raw = json.dumps(data)
    assert source_response_recovery_reason(raw, [{'finish_reason': 'length'}]) == 'repeated_triples'

    def complete(prompt):
        calls.append(KNOWLEDGE_REQUEST_CONTEXT.get()['deadline'])
        return raw

    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True)
    result = planner.build_knowledge(record, 'image', coarse)
    assert len(calls) <= 4 and len(set(calls)) == 1
    spans = result['source_extraction']['unresolved_spans']
    assert spans and all(s['stop_reason'] == 'repetition_resplit_limit' for s in spans)
    assert result['source_extraction']['accepted_triple_count'] == 0
    assert max(c.get('text_extraction_batch', {}).get('recovery_depth', 0) for c in planner.calls) == 1
