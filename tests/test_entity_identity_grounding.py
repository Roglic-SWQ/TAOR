"""Stage 1 identity regressions: source heads, target binding and fail-closed flow."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from mmkgc.adapters.entity_identity import (
    SCHEMA, IdentityGroundingError, ground_identity, identity_prompt, normalize_type,
    require_identity_grounding,
)
from mmkgc.adapters.source_text_triples import source_text_task
from mmkgc.data import EntityRecord
from mmkgc.stages.modeling import build_knowledge_input, KnowledgeResponseValidationError
from mmkgc.stages.semantic import StrictJsonStagePlanner


def case(label="P.C._Josser", text="1931 film by Milton Rosmer", coarse=None):
    record = EntityRecord(1, "TARGET_KEY", label, "PRIVATE_GROUND_TRUTH", [],
        {"text": text}, {"text": "PRIVATE_GROUND_TRUTH", "image": "PRIVATE_IMAGE"})
    coarse = coarse or {"selected_relations": []}
    return record, coarse, build_knowledge_input(record, "image", coarse)


def identity(text="1931 film by Milton Rosmer", phrase="film", **updates):
    return {"status": "resolved", "identity_quote": text, "type_phrase": phrase,
            "related_mentions": [], "reason": "", **updates}


def extraction(label="P.C._Josser", kind="film", triples=None):
    return {"entity_profile": {"primary_type": kind, "core_identity": label},
            "extracted_triples": triples or [], "uncertain_aspects": []}


@pytest.mark.parametrize("label,text,phrase,kind", [
    ("P.C._Josser", "1931 film by Milton Rosmer", "film", "film"),
    ("Living_Better_Now", "2010 single by Jamie Foxx", "single", "song"),
    ("King,_Papua_New_Guinea", "village in New Ireland Province, Papua New Guinea", "village", "village"),
    ("Jane", "American film actor", "actor", "person"),
    ("Jane", "American actor and director", "director", "person"),
    ("King", "King is a novel by Jane Smith.", "novel", "book"),
    ("King", "a novel about a king", "novel", "book"),
    ("Jane", "Jane (born 1981) is a British director who made a film.", "director", "person"),
    ("Example XI", "national association football team", "team", "organization"),
    ("Serbo-Croatian", "South Slavic language", "language", "language"),
])
def test_original_description_defines_identity_and_offsets(label, text, phrase, kind):
    _, _, inputs = case(label, text)
    result = ground_identity(inputs, identity(text, phrase))
    assert result["status"] == "resolved"
    assert result["primary_type"] == kind
    assert result["core_identity"] == label
    span = result["identity_evidence"][0]
    assert text[span["char_start"]:span["char_end"]] == text
    assert text[span["type_char_start"]:span["type_char_end"]] == phrase
    assert result["target"] == inputs["entity"]


@pytest.mark.parametrize("label,text,quote,phrase", [
    ("Living_Better_Now", "2010 single by Jamie Foxx, an American singer", "an American singer", "singer"),
    ("P.C._Josser", "1931 film by Milton Rosmer, a director", "a director", "director"),
    ("Jane", "American film actor", "American film actor", "film"),
    ("King", "a novel about a king", "a novel about a king", "king"),
    ("Jane", "Jane directed a film", "Jane directed a film", "film"),
    ("Example", "not a film but a novel", "not a film but a novel", "film"),
    ("Example", "possibly a village", "possibly a village", "village"),
    ("Example", "a film or a village", "a film or a village", "film"),
    ("Example", "a film and a village", "a film and a village", "film"),
    ("King", "King", "King", "King"),
])
def test_related_keywords_negation_and_conflicting_definitions_are_not_identity(label, text, quote, phrase):
    _, _, inputs = case(label, text)
    with pytest.raises(KnowledgeResponseValidationError):
        ground_identity(inputs, identity(quote, phrase))


def test_no_invented_quote_or_type():
    _, _, inputs = case()
    for response in [identity("1931 film by Another Director"), identity(phrase="person")]:
        with pytest.raises(KnowledgeResponseValidationError):
            ground_identity(inputs, response)


def test_definition_mode_also_accepts_formatting_and_ignores_bad_optional_mentions():
    text = "1931 film by Milton Rosmer"
    _, _, inputs = case(text=text)
    result = ground_identity(inputs, {"response_template": {
        "status": "resolved", "identity_quote": "1931 FILM  BY Milton Rosmer", "type_phrase": "FILM",
        "related_mentions": [{"name": "P.C._Josser", "quote": text}, {"name": "Invented", "quote": "not in source"}]}})
    assert result["status"] == "resolved"
    assert result["primary_type"] == "film"
    assert result["related_mentions"] == []
    assert result["identity_evidence"][0]["quote"] == text
    assert result["identity_evidence"][0]["type_phrase"] == "film"


@pytest.mark.parametrize('text,phrase,kind', [
    ('a university', 'organization', 'organization'),
    ('American film actor', 'person', 'person'),
    ('a motion picture', 'movie', 'film'),
])
def test_definition_mode_accepts_canonical_synonyms_absent_from_the_source(text, phrase, kind):
    record, coarse, _ = case('Example', text)
    responses = iter([identity(text, phrase), extraction('Example', kind)])
    planner = StrictJsonStagePlanner(lambda _: json.dumps(next(responses)),
        source_bound_text_extraction=True, source_bound_identity=True)
    knowledge = planner.build_knowledge(record, 'image', coarse)
    assert knowledge['entity_profile']['primary_type'] == kind
    span = knowledge['identity_grounding']['identity_evidence'][0]
    assert span['quote'] == text and span['type_phrase'] == phrase
    assert span['type_char_start'] is None and span['type_char_end'] is None
    require_identity_grounding(json.loads(json.dumps(knowledge)), record)


def test_prompt_excludes_hidden_truth_and_does_not_use_incoming_creator_as_a_type():
    _, _, inputs = case()
    prompt = identity_prompt(inputs)
    assert "PRIVATE_GROUND_TRUTH" not in prompt and "PRIVATE_IMAGE" not in prompt
    payload = json.loads(prompt.split("INPUT_JSON:\n")[1])
    assert payload["schema"] == SCHEMA
    assert {item["primary_type"] for item in payload["definition_candidates"]} == {"film"}


def test_explicit_outgoing_graph_type_conflict_is_preserved_not_silently_overridden():
    coarse = {"selected_relations": [{"relation": "instance of", "direction": "out",
        "neighbor_entities": ["person"], "evidence_triples": ["(P.C._Josser, instance of, person)"]}]}
    _, _, inputs = case(coarse=coarse)
    result = ground_identity(inputs, identity())
    assert result["status"] == "conflict" and result["conflicting_graph_facts"]
    assert result["checks"]["graph_type_conflict"]


def test_pipeline_binds_verified_profile_without_asking_model_to_repeat_it():
    record, coarse, inputs = case()
    valid = {"subject": "Milton Rosmer", "relation": "created", "object": "__TARGET__"}
    responses = iter([identity(related_mentions=[{"name": "Milton Rosmer", "quote": "by Milton Rosmer"}]),
                      extraction("Milton Rosmer", "person", [valid])])
    prompts = []
    def complete(prompt):
        prompts.append(prompt)
        return json.dumps(next(responses))
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    result = planner.build_knowledge(record, "image", coarse)
    require_identity_grounding(result, record)
    assert [call["stage"] for call in planner.calls] == ["stage1_identity", "stage1_knowledge"]
    assert result["entity_profile"]["primary_type"] == "film"
    assert result["entity_profile"]["core_identity"] == record.label
    assert any(f["subject"] == "Milton Rosmer" and f["object"] == record.label for f in result["relation_facts"])
    assert len(prompts) == 2
    assert planner.calls[-1]["contract_repair_retries"] == 0
    assert "omit entity_profile" in prompts[-1]
    assert "identity_lock" in prompts[1]
    assert result["identity_grounding"]["related_mentions"][0]["name"] == "Milton Rosmer"


def test_bad_identity_retries_only_identity_then_uses_original_target_definition():
    record, coarse, _ = case("Living_Better_Now", "2010 single by Jamie Foxx, an American singer")
    responses = iter([identity("an American singer", "singer"),
                      identity(record.existing_modalities["text"], "single"), extraction(record.label, "song")])
    planner = StrictJsonStagePlanner(lambda _: json.dumps(next(responses)),
        source_bound_text_extraction=True, source_bound_identity=True)
    result = planner.build_knowledge(record, "image", coarse)
    call = planner.calls[0]
    assert len(call["attempts"]) == 2 and call["contract_repair_retries"] == 1
    assert "validation_errors" in call["attempts"][1]["prompt"]
    assert result["entity_profile"]["primary_type"] == "song"


def test_failed_identity_stops_before_extraction_and_preserves_original_knowledge():
    record, coarse, inputs = case()
    prompts = []
    def complete(prompt):
        prompts.append(prompt)
        return json.dumps(identity("1931 director", "director"))
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    with pytest.raises(IdentityGroundingError) as caught:
        planner.build_knowledge(record, "image", coarse)
    error = caught.value
    assert len(prompts) == 2 and len(planner.calls) == 1
    assert error.model_call["stage"] == "stage1_identity"
    assert error.identity_grounding["status"] == "insufficient_evidence"
    assert error.knowledge["evidence_catalog"] == inputs["evidence_catalog"]
    assert error.knowledge["entity"]["label"] == record.label


def test_explicit_uncertainty_stays_uncertain_with_bounded_retries():
    record, coarse, _ = case("Mystery", "unrecognized original description")
    planner = StrictJsonStagePlanner(lambda _: json.dumps(identity("", "", status="insufficient_evidence",
        reason="No original type assertion was established.")), source_bound_text_extraction=True, source_bound_identity=True)
    with pytest.raises(IdentityGroundingError) as caught:
        planner.build_knowledge(record, "image", coarse)
    assert len(planner.calls[0]["attempts"]) == 2
    assert caught.value.identity_grounding["reason"] == "No original type assertion was established."


def test_bad_retry_does_not_erase_a_previously_established_conflict():
    record, coarse, _ = case()
    replies = iter([identity("", "", status="conflict", reason="Conflicting original identity assertions."), {}])
    planner = StrictJsonStagePlanner(lambda _: json.dumps(next(replies)),
        source_bound_text_extraction=True, source_bound_identity=True)
    with pytest.raises(IdentityGroundingError) as caught:
        planner.build_knowledge(record, "image", coarse)
    assert caught.value.identity_grounding["status"] == "conflict"
    assert caught.value.identity_grounding["reason"] == "Conflicting original identity assertions."


def test_lock_applies_to_profiles_and_explicit_type_facts_without_losing_related_facts():
    _, _, inputs = case("King", "village in Papua New Guinea")
    inputs["identity_grounding"] = ground_identity(inputs, identity("village in Papua New Guinea", "village"))
    task = source_text_task(inputs)
    assert task.decode(extraction("Another target", "person"))["entity_profile"]["primary_type"] == "village"
    assert task.decode({"extracted_triples": [], "uncertain_aspects": []})["entity_profile"]["core_identity"] == "King"
    with pytest.raises(KnowledgeResponseValidationError) as caught:
        task.decode(extraction("King", "village", [{"subject": "__TARGET__", "relation": "occupation", "object": "king"}]))
    assert caught.value.errors[0]["path"] == "/extracted_triples/0"
    assert task.decode(extraction("King", "village"))["entity_profile"]["primary_type"] == "village"


def test_work_cannot_become_the_actor_in_the_original_known_bad_extraction():
    _, _, inputs = case()
    inputs["identity_grounding"] = ground_identity(inputs, identity())
    task = source_text_task(inputs)
    with pytest.raises(KnowledgeResponseValidationError) as caught:
        task.decode(extraction(triples=[{"subject": "__TARGET__", "relation": "acted in",
                                        "object": "1931 film by Milton Rosmer"}]))
    assert caught.value.errors[0]["code"] == "identity_type_conflict"
    # The original incoming relation and its direction remain valid.
    task.decode(extraction(triples=[{"subject": "Garry Marsh", "relation": "acted in", "object": "__TARGET__"}]))


def test_one_identity_lock_survives_long_text_batching_and_one_total_deadline():
    text = "1931 film by Milton Rosmer. " + "It was released in 1931. " * 40
    record, coarse, _ = case(text=text)
    deadlines, stages = [], []
    def complete(prompt):
        from mmkgc.stages.semantic import KNOWLEDGE_REQUEST_CONTEXT
        context = KNOWLEDGE_REQUEST_CONTEXT.get()
        deadlines.append(context["deadline"]); stages.append(context["call"]["stage"])
        return json.dumps(identity("1931 film by Milton Rosmer", "film") if stages[-1] == "stage1_identity" else extraction())
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True, source_bound_identity=True)
    result = planner.build_knowledge(record, "image", coarse)
    assert stages.count("stage1_identity") == 1 and stages.count("stage1_knowledge") > 1
    assert len(set(deadlines)) == 1
    require_identity_grounding(result, record)
    assert next(s["content"] for s in result["evidence_catalog"] if s["evidence_id"] == "existing:text") == text


def test_gates_block_pending_identity_and_modified_profiles_targets_or_records():
    record, coarse, _ = case()
    responses = iter([identity(), extraction()])
    planner = StrictJsonStagePlanner(lambda _: json.dumps(next(responses)),
        source_bound_text_extraction=True, source_bound_identity=True)
    knowledge = planner.build_knowledge(record, "image", coarse)
    for path, value in [("status", "conflict"), ("core_identity", "Milton Rosmer")]:
        altered = deepcopy(knowledge); altered["identity_grounding"][path] = value
        with pytest.raises(IdentityGroundingError):
            require_identity_grounding(altered, record)
    altered = deepcopy(knowledge); altered["entity_profile"]["primary_type"] = "person"
    with pytest.raises(IdentityGroundingError):
        require_identity_grounding(altered, record)
    altered = deepcopy(knowledge); altered["stage1_v3"]["entity_profile"]["primary_type"] = "person"
    with pytest.raises(IdentityGroundingError):
        require_identity_grounding(altered, record)
    altered = deepcopy(knowledge); altered["stage1_v3"]["entity_profile"]["evidence_refs"] = []
    with pytest.raises(IdentityGroundingError):
        require_identity_grounding(altered, record)
    with pytest.raises(IdentityGroundingError):
        require_identity_grounding(knowledge, replace(record, entity_key="ANOTHER_TARGET"))
    for field in ("identity_evidence", "schema_version"):
        altered = deepcopy(knowledge); altered["identity_grounding"].pop(field)
        with pytest.raises(IdentityGroundingError):
            require_identity_grounding(altered, record)
    altered = deepcopy(knowledge)
    altered["identity_grounding"]["identity_evidence"][0]["char_start"] = 10
    with pytest.raises(IdentityGroundingError):
        require_identity_grounding(altered, record)
    require_identity_grounding({"entity_profile": {"primary_type": "film"}})  # legacy read compatibility


def test_canonical_type_aliases_cover_team_synonyms_without_a_fixed_visual_scheme():
    assert normalize_type("sports_team") == "organization"
    assert normalize_type("national association football team") == "organization"
    assert normalize_type("music_artist") == "person"
    assert normalize_type("arbitrary unsupported phrase") is None


def test_relevance_query_uses_the_grounded_definition_and_preserves_all_facts():
    from mmkgc.adapters.evidence_reranker import rerank_knowledge_relevance
    from test_task_relevance import Scorer
    record, coarse, _ = case()
    replies = iter([identity(), extraction(triples=[{
        "subject": "Milton Rosmer", "relation": "created", "object": "__TARGET__"}])])
    planner = StrictJsonStagePlanner(lambda _: json.dumps(next(replies)),
        source_bound_text_extraction=True, source_bound_identity=True)
    knowledge = planner.build_knowledge(record, "image", coarse)
    scorer = Scorer()
    ranked = rerank_knowledge_relevance(knowledge, scorer, "image")
    query = json.loads(scorer.calls[0]["query"])
    assert query["grounded_identity"] == {"primary_type": "film", "source_quotes": ["1931 film by Milton Rosmer"]}
    assert len(ranked["relation_facts"]) == len(knowledge["relation_facts"])
    assert ranked["identity_grounding"] == knowledge["identity_grounding"]
    invalid = deepcopy(knowledge); invalid["identity_grounding"]["status"] = "conflict"
    with pytest.raises(IdentityGroundingError):
        rerank_knowledge_relevance(invalid, Scorer(), "image")


def test_pipeline_and_direct_entry_points_stop_unresolved_identity_before_dependencies(monkeypatch):
    from types import SimpleNamespace
    from mmkgc.pipeline import MMKGCPipeline, PreparedEntity
    from mmkgc.stages.generation import relation_alternation_generation
    record, coarse, inputs = case()
    knowledge = {"entity": inputs["entity"], "identity_grounding": {"status": "insufficient_evidence"}}
    pipeline = MMKGCPipeline(skip_stage4=True)
    pipeline.knowledge_planner = SimpleNamespace(knowledge_schema="grounded_triples_v2")
    monkeypatch.setattr(pipeline, "_validate_mainline_components", lambda _: None)
    monkeypatch.setattr("mmkgc.pipeline.coarse_relation_filtering", lambda *a, **kw: coarse)
    monkeypatch.setattr("mmkgc.pipeline.knowledge_modeling", lambda *a, **kw: knowledge)
    def forbidden(*a, **kw):
        pytest.fail("Unresolved identity reached a dependent model call")
    monkeypatch.setattr("mmkgc.pipeline.score_knowledge_evidence", forbidden)
    with pytest.raises(IdentityGroundingError):
        pipeline.prepare(record, "image")
    with pytest.raises(IdentityGroundingError):
        pipeline.finish(PreparedEntity(record, "image", coarse, knowledge, {}, {}, []))
    with pytest.raises(IdentityGroundingError):
        relation_alternation_generation(record, "image", knowledge, {}, {}, forbidden, forbidden, forbidden)


def test_success_and_failure_artifacts_keep_the_identity_evidence(tmp_path):
    from mmkgc.io import RunWriter
    from mmkgc.io.writer import _stage_artifact
    record, coarse, _ = case()
    replies = iter([identity(), extraction()])
    planner = StrictJsonStagePlanner(lambda _: json.dumps(next(replies)),
        source_bound_text_extraction=True, source_bound_identity=True)
    knowledge = planner.build_knowledge(record, "image", coarse)
    from mmkgc.stages.modeling import entity_context
    assert entity_context(knowledge)["identity_grounding"] == knowledge["identity_grounding"]
    artifact = _stage_artifact("knowledge_modeling", knowledge)["data"]
    assert artifact["identity_grounding"] == knowledge["identity_grounding"]
    planner = StrictJsonStagePlanner(lambda _: json.dumps(identity("", "", status="insufficient_evidence", reason="No type evidence")),
        source_bound_text_extraction=True, source_bound_identity=True)
    with pytest.raises(IdentityGroundingError) as caught:
        planner.build_knowledge(record, "image", coarse)
    writer = RunWriter(tmp_path, "failed_identity", {})
    writer.record_failure(record, caught.value)
    writer.write_summary()
    failure = json.loads((writer.run_dir / "failures.json").read_text())[0]
    assert failure["stage"] == "stage1_identity"
    assert failure["identity_grounding"]["status"] == "insufficient_evidence"
    assert failure["preserved_knowledge"]["evidence_catalog"] == caught.value.knowledge["evidence_catalog"]


@pytest.mark.parametrize('mode,phrase', [
    ('definition_grammar', 'museum'), ('definition_grammar', 'building'),
    ('semantic', 'museum'), ('semantic', 'cultural institution'),
])
def test_writer_and_generation_resume_preserve_and_revalidate_identity(tmp_path, monkeypatch, mode, phrase):
    from mmkgc.io import RunWriter
    from mmkgc.io.resume import load_saved_image_run
    from mmkgc.pipeline import PreparedEntity
    from mmkgc.plan_schema import FACT_SELECTION_SCHEMA
    from mmkgc.stages.candidate_planning import apply_fact_selection
    from mmkgc.stages.plan_context import compile_plan_context
    from test_generation_only import pipeline, prepared

    record, coarse, _ = case("Museum", "Museum is a museum. Jane designed Museum.")
    def complete(prompt):
        from mmkgc.adapters.semantic_identity import SCHEMA as SEMANTIC_SCHEMA, REVIEW_SCHEMA, CHECKS
        schema = json.loads(prompt.split('INPUT_JSON:\n')[1])['schema']
        if schema in {SCHEMA, SEMANTIC_SCHEMA}:
            return json.dumps(identity('Museum is a museum.', phrase))
        if schema == REVIEW_SCHEMA:
            return json.dumps({'status': 'supported', 'checks': dict.fromkeys(CHECKS, True),
                'quotes': ['Museum is a museum.'], 'reason': 'The source identifies the target as a museum.'})
        return json.dumps(extraction('Museum', 'building',
            [{'subject': 'Jane', 'relation': 'designed', 'object': '__TARGET__'}]))
    planner = StrictJsonStagePlanner(complete,
        source_bound_text_extraction=True, source_bound_identity=True)
    planner.source_identity_mode = mode
    knowledge = planner.build_knowledge(record, "image", coarse)
    response = {"status": "ready", "selected_fact_ids": [knowledge["relation_facts"][0]["fact_id"]]}
    selection = apply_fact_selection(knowledge, response, "image", 8)
    selection, reasoning = compile_plan_context(knowledge, selection, "image")
    calls = [deepcopy(planner.calls[0]), {"stage": "stage2_selection", "status": "applied",
        "response_text": json.dumps(response), "response_schema_version": FACT_SELECTION_SCHEMA, "max_selected_facts": 8}]
    item = PreparedEntity(record, "image", prepared().coarse, knowledge, selection, reasoning, calls)
    writer = RunWriter(tmp_path, "identity_resume", {})
    engine = pipeline(monkeypatch)
    writer.write_entity(engine.finish(item))
    assert engine.image_prompt_generator.calls[0]["identity_context"]["source_identity"] == knowledge["identity_grounding"]
    root = writer.entities_dir / record.entity_key
    restored, _ = load_saved_image_run(root, record, 3)
    assert restored.knowledge["identity_grounding"] == knowledge["identity_grounding"]
    assert restored.model_calls[0]["stage"] == "stage1_identity"
    require_identity_grounding(restored.knowledge, record)
    path = root / "1_knowledge_modeling.json"
    artifact = json.loads(path.read_text())
    artifact["data"]["identity_grounding"]["identity_evidence"][0]["quote"] = "invented identity"
    path.write_text(json.dumps(artifact))
    with pytest.raises(IdentityGroundingError):
        load_saved_image_run(root, record, 3)
