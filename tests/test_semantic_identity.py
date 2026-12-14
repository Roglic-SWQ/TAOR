from copy import deepcopy
import json

import pytest

from mmkgc.adapters.entity_identity import IdentityGroundingError, require_identity_grounding
from mmkgc.adapters.semantic_identity import SCHEMA, REVIEW_SCHEMA, CHECKS, bind_identity, revalidate
from mmkgc.adapters.identity_protocol import normalize_identity_response, source_span
from mmkgc.data import EntityRecord
from mmkgc.stages.modeling import build_knowledge_input
from mmkgc.stages.semantic import StrictJsonStagePlanner


def setup(text="A carbohydrate is a large biological molecule.", label="Carbohydrate"):
    record = EntityRecord(1, "/m/target", label, text, [], {"text": text}, {"text": text, "image": None})
    coarse = {"selected_relations": []}
    return record, coarse, build_knowledge_input(record, "image", coarse)


def response(text="A carbohydrate is a large biological molecule.", phrase="large biological molecule"):
    return {"status": "resolved", "identity_quote": text, "type_phrase": phrase,
            "related_mentions": [], "reason": ""}


def review(text, *, accepted=True):
    return {"status": "supported" if accepted else "not_supported", "checks": dict.fromkeys(CHECKS, accepted),
            "quotes": [text], "reason": "Original source supports this target definition." if accepted else "Type belongs to a related entity."}


@pytest.mark.parametrize("label,text,phrase", [
    ("Carbohydrate", "A carbohydrate is a large biological molecule.", "large biological molecule"),
    ("Jack London", 'John Griffith "Jack" London was an American author.', "author"),
    ("A cappella", "A cappella music is singing without instrumental sound.", "singing"),
])
def test_source_bound_semantic_types_accept_open_vocabulary_and_aliases(label, text, phrase):
    _, _, inputs = setup(text, label)
    result = bind_identity(inputs, response(text, phrase), review(text))
    revalidate(inputs, result)
    span = result["identity_evidence"][0]
    assert text[span["type_char_start"]:span["type_char_end"]] == phrase
    assert result["core_identity"] == label
    changed = deepcopy(result)
    changed["primary_type"] = "invented"
    with pytest.raises(ValueError, match="proof changed"):
        revalidate(inputs, changed)


def test_literal_quote_alone_cannot_override_a_negative_semantic_review():
    text = "An example film by Jane, an American author."
    _, _, inputs = setup(text, "Example Film")
    with pytest.raises(ValueError, match="did not establish"):
        bind_identity(inputs, response(text, "author"), review(text, accepted=False))
    with pytest.raises(ValueError, match="original-source"):
        bind_identity(inputs, response("Fabricated sentence.", "sentence"), review(text))


def test_semantic_profile_is_locked_and_revalidated_through_the_pipeline():
    record, coarse, _ = setup()
    def complete(prompt):
        data = json.loads(prompt.split("INPUT_JSON:\n")[1])
        if data.get("schema") == SCHEMA:
            return json.dumps(response())
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(review(record.description))
        return json.dumps({"entity_profile": {"primary_type": "large biological molecule", "core_identity": "__TARGET__"},
                           "extracted_triples": [], "uncertain_aspects": []})
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    planner.source_identity_mode = "semantic"
    knowledge = planner.build_knowledge(record, "image", coarse)
    require_identity_grounding(knowledge, record)
    knowledge["identity_grounding"]["support_review"]["quotes"] = ["Fabricated evidence."]
    with pytest.raises(IdentityGroundingError):
        require_identity_grounding(knowledge, record)


@pytest.mark.parametrize("text,quote,phrase", [
    ("Facebook Inc. is an American company headquartered in Menlo Park , California.",
     "facebook inc. is an american company headquartered in Menlo Park, California.", "AMERICAN  COMPANY"),
    ("In the history of France, the First Republic, officially the French Republic, was founded in 1792.",
     "The First Republic, officially the French Republic, was founded in 1792.", "THE FRENCH REPUBLIC"),
    ("FC Energie Cottbus is a German\nfootball club.",
     "FC ENERGIE COTTBUS IS A GERMAN football club.", "german football club"),
    ("Straße is an organization.", "STRASSE IS AN ORGANIZATION.", "ORGANIZATION"),
])
def test_formatting_variants_bind_exact_original_offsets_and_survive_revalidation(text, quote, phrase):
    _, _, inputs = setup(text, "Example")
    original = {"status": "resolved", "identity_quote": quote, "type_phrase": phrase}
    before = deepcopy(original)
    result = bind_identity(inputs, original, review(quote))
    assert original == before
    span = result["identity_evidence"][0]
    assert text[span["char_start"]:span["char_end"]] == span["quote"]
    assert text[span["type_char_start"]:span["type_char_end"]] == span["type_phrase"]
    assert result["support_review"]["quotes"] == [span["quote"]]
    revalidate(inputs, result)


@pytest.mark.parametrize("mentions", [
    None, "optional", {}, [None], [{"name": "Example", "quote": "Example is a film."}],
    [{"name": "Invented", "quote": "Invented is the creator."}],
    [{"name": "Jane", "quote": "Jane made this film."}],
])
def test_optional_related_mentions_do_not_block_core_identity(mentions):
    text = "Example is a film. Jane directed it."
    _, _, inputs = setup(text, "Example")
    candidate = {"status": "resolved", "identity_quote": "Example is a film.",
                 "type_phrase": "film", "related_mentions": mentions}
    result = bind_identity(inputs, candidate, review(text))
    assert result["primary_type"] == "film"
    assert result["related_mentions"] == []


def test_valid_optional_mentions_are_retained_and_normalized():
    text = "Example is a film. Jane directed it."
    candidate = {"status": "resolved", "identity_quote": "Example is a film.", "type_phrase": "film",
                 "related_mentions": [{"name": "JANE", "quote": "jane  directed it."}, None]}
    result, audit = normalize_identity_response(text, "Example", candidate)
    assert result["related_mentions"] == [{"name": "Jane", "quote": "Jane directed it."}]
    assert "related_mentions_filtered" in audit


@pytest.mark.parametrize("wrapper", ["response", "result", "response_template"])
def test_legacy_wrappers_are_accepted_using_only_the_original_program_source(wrapper):
    text = "Example is a film."
    _, _, inputs = setup(text, "Example")
    candidate = {wrapper: {"status": "resolved", "identity_quote": text, "type_phrase": "film"}}
    if wrapper == "response_template":
        candidate.update(schema=SCHEMA, source={"text": "untrusted echoed source"})
    result = bind_identity(inputs, candidate, {"response_template": review(text)})
    assert result["identity_evidence"][0]["quote"] == text
    revalidate(inputs, result)


def test_ambiguous_wrappers_remain_a_protocol_error():
    text = "Example is a film."
    candidate = {"status": "resolved", "identity_quote": text, "type_phrase": "film"}
    with pytest.raises(ValueError, match="unambiguous"):
        normalize_identity_response(text, "Example", {"response": candidate, "response_template": candidate})


@pytest.mark.parametrize("text,quote", [
    ("The rapist is a character.", "Therapist is a character."),
    ("It is not a film.", "It is a film."),
    ("It is a film.", "It is a movie."),
    ("An American author.", "An author, American."),
])
def test_format_normalization_never_drops_words_or_changes_punctuation(text, quote):
    assert source_span(text, quote) is None


def test_partial_unicode_casefold_expansion_is_not_a_source_span():
    assert source_span("ß", "s") is None
    assert source_span("ß", "SS") == ("ß", 0, 1)


@pytest.mark.parametrize("status", ["Resolved", " RESOLVED "])
def test_status_case_and_whitespace_are_normalized(status):
    text = "Example is a film."
    result, audit = normalize_identity_response(text, "Example", {
        "status": status, "identity_quote": text, "type_phrase": "film"})
    assert result["status"] == "resolved"
    assert "status_normalized" in audit


@pytest.mark.parametrize("phrase", ["molecule", "German football club"])
def test_type_words_absent_from_the_source_are_not_a_transport_error(phrase):
    text = "A cofactor for DNA synthesis."
    normalized, _ = normalize_identity_response(text, "Folic acid", {
        "status": "resolved", "identity_quote": text, "type_phrase": phrase})
    assert normalized['type_phrase'] == phrase


@pytest.mark.parametrize("label,text,quote,phrase,expected", [
    ("Example University", "Example University provides higher education and awards degrees.",
     "Example University provides higher education and awards degrees.", "organization", "organization"),
    ("Folic acid", "A cofactor for DNA synthesis.",
     "A cofactor for DNA synthesis.", "molecule", "molecule"),
    ("French First Republic", "The First Republic, officially the French Republic, was founded in 1792.",
     "the French Republic", "First Republic", "first republic"),
])
def test_derived_types_keep_real_quote_offsets_without_inventing_type_offsets(label, text, quote, phrase, expected):
    _, _, inputs = setup(text, label)
    candidate = {"status": "resolved", "identity_quote": quote, "type_phrase": phrase}
    result = bind_identity(inputs, candidate, review(text))
    assert result['primary_type'] == expected
    span = result['identity_evidence'][0]
    assert text[span['char_start']:span['char_end']] == quote
    assert span['type_phrase'] == phrase
    assert span['type_char_start'] is None and span['type_char_end'] is None
    revalidate(inputs, json.loads(json.dumps(result)))
    with pytest.raises(ValueError, match='did not establish'):
        bind_identity(inputs, candidate, review(text, accepted=False))
    altered = deepcopy(result)
    altered['identity_evidence'][0]['type_phrase'] = 'another unsupported type'
    with pytest.raises(ValueError, match='proof changed'):
        revalidate(inputs, altered)
    altered = deepcopy(result)
    altered['identity_evidence'][0]['type_char_start'] = 0
    with pytest.raises(ValueError, match='proof changed'):
        revalidate(inputs, altered)


@pytest.mark.parametrize('phrase', ['', ' ', '\n\t'])
def test_resolved_identity_still_requires_a_nonempty_type(phrase):
    with pytest.raises(ValueError, match='nonempty type_phrase'):
        normalize_identity_response('A university.', 'Example', {
            'status': 'resolved', 'identity_quote': 'A university.', 'type_phrase': phrase})


def test_derived_type_survives_pipeline_profile_binding_and_saved_artifacts():
    from mmkgc.io.writer import _stage_artifact
    text = 'Example University provides higher education and awards degrees.'
    record, coarse, _ = setup(text, 'Example University')
    stages = []
    def complete(prompt):
        payload = json.loads(prompt.split('INPUT_JSON:\n')[1])
        stages.append(payload['schema'])
        if payload['schema'] == SCHEMA:
            return json.dumps({'status': 'resolved', 'identity_quote': text, 'type_phrase': 'organization'})
        if payload['schema'] == REVIEW_SCHEMA:
            return json.dumps(review(text))
        return json.dumps({'extracted_triples': [], 'uncertain_aspects': []})
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    planner.source_identity_mode = 'semantic'
    knowledge = planner.build_knowledge(record, 'image', coarse)
    assert stages[:2] == [SCHEMA, REVIEW_SCHEMA]
    assert planner.calls[0]['contract_repair_retries'] == 0
    assert knowledge['entity_profile']['primary_type'] == 'organization'
    require_identity_grounding(json.loads(json.dumps(knowledge)), record)
    artifact = _stage_artifact('knowledge_modeling', knowledge)['data']
    assert artifact['identity_grounding'] == knowledge['identity_grounding']
    require_identity_grounding(json.loads(json.dumps(artifact)), record)


def test_semantic_identity_retry_reports_the_bad_field_and_preserves_one_total_deadline():
    from mmkgc.stages.semantic import KNOWLEDGE_REQUEST_CONTEXT
    record, coarse, _ = setup("A cofactor for DNA synthesis.", "Folic acid")
    prompts, deadlines = [], []
    def complete(prompt):
        payload = json.loads(prompt.split("INPUT_JSON:\n")[1])
        prompts.append(payload)
        deadlines.append(KNOWLEDGE_REQUEST_CONTEXT.get()["deadline"])
        if payload.get("schema") == SCHEMA:
            quote = "Invented identity evidence." if len(prompts) == 1 else record.description
            return json.dumps({"status": "resolved", "identity_quote": quote, "type_phrase": "cofactor"})
        if payload.get("schema") == REVIEW_SCHEMA:
            return json.dumps(review(record.description))
        return json.dumps({"entity_profile": {"primary_type": "cofactor", "core_identity": "__TARGET__"},
                           "extracted_triples": [], "uncertain_aspects": []})
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    planner.source_identity_mode = "semantic"
    knowledge = planner.build_knowledge(record, "image", coarse)
    require_identity_grounding(knowledge, record)
    assert len(set(deadlines)) == 1
    assert "identity_quote must match" in prompts[1]["validation_errors"]
    assert planner.calls[0]["contract_repair_retries"] == 1
    assert len(planner.calls[0]["attempts"]) == 2


def test_identity_http_requests_use_small_stage_specific_protocol_without_grammar(monkeypatch):
    from io import BytesIO
    from mmkgc.adapters.qwen import QwenConfig, QwenLocalSemanticStagePlanner
    record, coarse, _ = setup()
    requests = []
    def send(req, timeout):
        body = json.loads(req.data)
        requests.append(body)
        data = json.loads(body["messages"][1]["content"].split("INPUT_JSON:\n")[1])
        if data.get("schema") == SCHEMA:
            assert "response_template" not in data
            reply = {"response_template": response()}
        elif data.get("schema") == REVIEW_SCHEMA:
            assert "response_template" not in data
            reply = review(record.description)
        else:
            reply = {"entity_profile": {"primary_type": "large biological molecule", "core_identity": "__TARGET__"},
                     "extracted_triples": [], "uncertain_aspects": []}
        return BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(reply)}}]}).encode())
    monkeypatch.setattr("mmkgc.adapters.qwen.request.urlopen", send)
    planner = QwenLocalSemanticStagePlanner(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"),
                                            source_identity_mode="semantic")
    knowledge = planner.build_knowledge(record, "image", coarse)
    require_identity_grounding(knowledge, record)
    assert [body["max_tokens"] for body in requests[:2]] == [512, 384]
    assert "status, identity_quote and type_phrase" in requests[0]["messages"][0]["content"]
    assert "without verbatim occurrence" in requests[0]["messages"][0]["content"]
    assert "does not need to appear verbatim" in requests[0]["messages"][1]["content"]
    assert "decision, evidence_sentence_ids and reason" in requests[1]["messages"][0]["content"]
    assert "decision, evidence_sentence_ids, reason" in requests[1]["messages"][1]["content"]
    assert all("guided_json" not in body and "response_format" not in body for body in requests)
    assert planner.calls[0]["attempts"][0]["response_normalizations"] == ["response_template_unwrapped"]


def test_compact_identity_review_uses_program_bound_source_sentence_ids():
    from mmkgc.adapters.semantic_identity import REVIEW_SCHEMA
    from mmkgc.adapters.source_review_protocol import sentence_catalog
    text = "Example University provides higher education. It awards degrees."
    _, _, inputs = setup(text, "Example University")
    response_value = response("Example University provides higher education.", "organization")
    review_value = {"decision": "supported", "evidence_sentence_ids": ["s1"],
                    "reason": "The first source sentence identifies the target as a university."}
    result = bind_identity(inputs, response_value, review_value)
    assert result["support_review"]["protocol"] == REVIEW_SCHEMA
    assert result["support_review"]["quotes"] == [sentence_catalog(text)[0]["text"]]
    assert result["support_review"]["evidence_sentence_ids"] == ["s1"]
    revalidate(inputs, result)


def test_compact_identity_review_rejects_unknown_sentence_ids_and_keeps_negative_decisions():
    from mmkgc.adapters.semantic_identity import IdentityReviewProtocolError, IdentitySupportError
    text = "Example University provides higher education."
    _, _, inputs = setup(text, "Example University")
    response_value = response(text, "organization")
    with pytest.raises(IdentityReviewProtocolError, match="supplied sentence IDs"):
        bind_identity(inputs, response_value, {"decision": "supported",
            "evidence_sentence_ids": ["s999"], "reason": "A sentence supports it."})
    with pytest.raises(IdentitySupportError) as error:
        bind_identity(inputs, response_value, {"decision": "insufficient_evidence",
            "evidence_sentence_ids": [], "reason": "The source does not establish the entity type."})
    assert error.value.decision == "insufficient_evidence"
