"""Source support, bounded repairs, provenance separation and saved-proof gates."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.source_fact_validation import (
    CHECKS, REVIEW_SCHEMA, digest, require_source_fact_validation,
)
from mmkgc.data import EntityRecord
from mmkgc.stages.semantic import StrictJsonStagePlanner, KNOWLEDGE_REQUEST_CONTEXT


def setup(text="1931 film by Milton Rosmer", label="P.C. Josser"):
    record = EntityRecord(1, "TARGET", label, "PRIVATE_TRUTH", [], {"text": text},
                          {"text": "PRIVATE_TRUTH", "image": "PRIVATE_IMAGE"})
    coarse = {"selected_relations": [{"relation": "directed", "direction": "in",
        "neighbor_entities": ["Milton Rosmer"], "evidence_triples": [f"(Milton Rosmer, directed, {label})"]}]}
    return record, coarse


def triple(subject="__TARGET__", relation="type", obj="film"):
    return {"subject": subject, "relation": relation, "object": obj}


def extraction(rows, label="P.C. Josser"):
    return {"entity_profile": {"primary_type": "film", "core_identity": label},
            "extracted_triples": rows, "uncertain_aspects": []}


def payload(prompt):
    return json.loads(prompt.split("INPUT_JSON:\n")[1])


def reviews(data, decide=None):
    source_quotes = [item["text"] for item in data["source"].get("sentences", [])]
    result = []
    for item in data["claims"]:
        status, quotes, reason = (decide(item) if decide else
            ("supported", source_quotes, "The original explicitly supports the complete assertion."))
        result.append({"claim_id": item["claim_id"], "status": status,
            "checks": dict.fromkeys(CHECKS, status == "supported"), "quotes": quotes, "reason": reason})
    return {"reviews": result}


def run(record, coarse, complete, **kwargs):
    planner = StrictJsonStagePlanner(complete, source_bound_text_extraction=True,
                                    source_fact_validation=True, **kwargs)
    return planner, planner.build_knowledge(record, "image", coarse)


def text_facts(knowledge):
    return [fact for fact in knowledge["relation_facts"] if "existing:text" in fact["evidence_refs"]]


def test_supported_facts_have_literal_spans_and_independent_review_before_merge():
    record, coarse = setup()
    requests, deadlines = [], []
    def complete(prompt):
        data = payload(prompt); requests.append(data)
        deadlines.append(KNOWLEDGE_REQUEST_CONTEXT.get()["deadline"])
        if data.get("schema") == REVIEW_SCHEMA:
            assert "fact_candidates" not in data and "relevance_score" not in prompt
            assert "PRIVATE_TRUTH" not in prompt and "PRIVATE_IMAGE" not in prompt
            assert "stage0_kg" not in prompt and "directed" not in json.dumps(data)
            return json.dumps(reviews(data))
        return json.dumps(extraction([triple()]))
    planner, result = run(record, coarse, complete)
    require_source_fact_validation(result)
    assert len(set(deadlines)) == 1
    assert len(text_facts(result)) == 1
    proof = result["source_fact_validation"]
    assert proof["sources"][0]["sha256"] == digest(record.existing_modalities["text"])
    span = proof["reviews"][0]["evidence_spans"][0]
    assert record.existing_modalities["text"][span["char_start"]:span["char_end"]] == span["quote"]
    assert [call["stage"] for call in planner.calls] == ["stage1_source_fact_review", "stage1_knowledge"]


def test_compact_reviews_select_program_numbered_source_sentences():
    record, coarse = setup("P.C. Josser is a film. Milton Rosmer directed it.")
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            sentences = data["source"]["sentences"]
            return json.dumps({"reviews": [{"claim_id": claim["claim_id"], "decision": "supported",
                "evidence_sentence_ids": [sentences[0]["sentence_id"]],
                "reason": "The first source sentence explicitly identifies the target as a film."}
                for claim in data["claims"]]})
        return json.dumps(extraction([triple()]))
    _, result = run(record, coarse, complete)
    proof = result["source_fact_validation"]["reviews"][0]
    assert proof["review_protocol"] == REVIEW_SCHEMA
    assert proof["evidence_sentence_ids"] == ["s1"]
    assert proof["evidence_spans"][0]["quote"] == "P.C. Josser is a film."
    require_source_fact_validation(result)


def test_legacy_check_list_is_losslessly_normalized_without_changing_verdict():
    record, coarse = setup()
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") != REVIEW_SCHEMA:
            return json.dumps(extraction([triple()]))
        value = reviews(data)
        for item in value['reviews']:
            item['checks'] = [{'check': key, 'result': result,
                               'quote': record.existing_modalities['text']}
                              for key, result in item['checks'].items()]
        return json.dumps(value)
    _, result = run(record, coarse, complete)
    proof = result['source_fact_validation']['reviews'][0]
    assert proof['status'] == 'supported'
    assert proof['checks'] == dict.fromkeys(CHECKS, True)
    assert proof['review_normalization'] == 'legacy_check_list_to_boolean_object'
    require_source_fact_validation(result)


@pytest.mark.parametrize("text,bad,status,reason", [
    ("1931 film by Milton Rosmer", triple(relation="acted in", obj="1931 film by Milton Rosmer"),
     "contradicted", "A film is not the actor in this definition."),
    ("Milton Rosmer directed P.C. Josser.", triple(relation="directed", obj="Milton Rosmer"),
     "not_supported", "Subject and object roles are reversed."),
    ("P.C. Josser was not released in 1931.", triple(relation="released in", obj="1931"),
     "contradicted", "The original explicitly negates the release year."),
    ("P.C. Josser may have been released in 1931.", triple(relation="released in", obj="1931"),
     "not_supported", "The claim loses the original uncertainty."),
    ("1931 film by Milton Rosmer", triple(relation="filmed in", obj="1931"),
     "not_supported", "A year in the definition does not establish a filming date."),
    ("Milton Rosmer was born in London and directed P.C. Josser.", triple(relation="born in", obj="London"),
     "not_supported", "The birthplace belongs to the director, not the film."),
    ("P.C. Josser is associated with Example Studio.", triple(relation="produced by", obj="Example Studio"),
     "not_supported", "Association does not establish production."),
])
def test_existing_source_does_not_admit_distorted_claims(text, bad, status, reason):
    record, coarse = setup(text)
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda _: (status, [text], reason)))
        return json.dumps(extraction([bad]))
    planner, result = run(record, coarse, complete, max_knowledge_repairs=0)
    assert text_facts(result) == []
    assert len(result["relation_facts"]) == 1  # graph provenance survives independently
    assert result["source_extraction"]["rejected_triple_count"] == 1
    assert result["source_fact_validation"]["reviews"][0]["status"] == status
    assert planner.calls[-1]["status"] == "partial"
    require_source_fact_validation(result)


def test_local_repair_freezes_good_fact_and_reviews_only_changed_fact():
    text = "P.C. Josser is a film. Milton Rosmer directed it."
    record, coarse = setup(text)
    bad = triple(relation="directed", obj="Milton Rosmer")
    corrected = triple("Milton Rosmer", "directed", "__TARGET__")
    seen = []
    def complete(prompt):
        data = payload(prompt); seen.append(data)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda item: (
                ("not_supported", [text], "Direction is reversed.") if item["subject"] == record.label
                and item["relation"] == "directed" else ("supported", [text], "The source supports this assertion."))))
        if data.get("repair_kind"):
            assert data["fields_to_replace"] == ["/extracted_triples/1"]
            return json.dumps({"fields": {"/extracted_triples/1": corrected}, "facts": {}})
        return json.dumps(extraction([triple(), bad]))
    planner, result = run(record, coarse, complete)
    assert len(text_facts(result)) == 2
    batches = [data["claims"] for data in seen if data.get("schema") == REVIEW_SCHEMA]
    assert list(map(len, batches)) == [2, 1]
    graph_fact = next(f for f in result["relation_facts"] if f["subject"] == "Milton Rosmer")
    assert "existing:text" in graph_fact["evidence_refs"]
    assert any(ref.startswith("evidence:kg:") for ref in graph_fact["evidence_refs"])
    assert [r["status"] for r in result["source_fact_validation"]["reviews"]].count("supported") == 2
    require_source_fact_validation(result)


@pytest.mark.parametrize("text,row,quotes", [
    ("P.C. Josser was not released in 1931.", triple(relation="was not released in", obj="1931"),
     ["P.C. Josser was not released in 1931."]),
    ("P.C. Josser may have been released in 1931.", triple(relation="may have been released in", obj="1931"),
     ["P.C. Josser may have been released in 1931."]),
    ("P.C. Josser is a film. It was directed by Milton Rosmer.", triple("Milton Rosmer", "directed", "__TARGET__"),
     ["P.C. Josser is a film.", "It was directed by Milton Rosmer."]),
])
def test_qualified_assertions_and_source_supported_pronouns_are_retained(text, row, quotes):
    record, coarse = setup(text)
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda _: ("supported", quotes, "The assertion preserves the source roles and qualifiers.")))
        return json.dumps(extraction([row]))
    _, result = run(record, coarse, complete)
    assert len(text_facts(result)) == 1
    assert len(result["source_fact_validation"]["reviews"][0]["evidence_spans"]) == len(quotes)
    require_source_fact_validation(result)


def test_repeated_invalid_repair_quarantines_only_bad_fact():
    record, coarse = setup()
    bad = triple(relation="filmed in", obj="1931")
    prompts = []
    def complete(prompt):
        data = payload(prompt); prompts.append(data)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda item: ("supported", [record.existing_modalities["text"]], "Explicit type.")
                if item["relation"] == "type" else ("not_supported", [], "No filming date is stated.")))
        if data.get("repair_kind"):
            return json.dumps({"fields": {"/extracted_triples/1": bad}, "facts": {}})
        return json.dumps(extraction([triple(), bad]))
    planner, result = run(record, coarse, complete)
    assert len(prompts) == 3  # extraction, review, one unchanged patch
    assert len(text_facts(result)) == 1
    assert result["source_extraction"]["rejected_triple_count"] == 1
    assert planner.calls[-1]["contract_repair_stopped_reason"] == "unsupported_text_facts_quarantined"


@pytest.mark.parametrize("problem", ["invented_quote", "missing", "duplicate", "foreign_id", "checks", "no_quote", "extra_field"])
def test_malformed_reviews_get_one_retry_then_quarantine(problem):
    record, coarse = setup()
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") != REVIEW_SCHEMA:
            return json.dumps(extraction([triple()]))
        reply = reviews(data)
        item = reply["reviews"][0]
        if problem == "invented_quote": item["quotes"] = ["A fabricated source sentence."]
        elif problem == "missing": reply["reviews"] = []
        elif problem == "duplicate": reply["reviews"] *= 2
        elif problem == "foreign_id": item["claim_id"] = "invented"
        elif problem == "checks": item["checks"]["relation"] = False
        elif problem == "no_quote": item["quotes"] = []
        elif problem == "extra_field": item["confidence"] = 1
        return json.dumps(reply)
    planner, result = run(record, coarse, complete)
    assert text_facts(result) == []
    assert result["source_fact_validation"]["reviews"][0]["status"] == "unverified"
    review = planner.calls[0]
    assert review["status"] == "failed" and len(review["attempts"]) == 2
    assert result["source_fact_validation"]["review_requests"] == 2


def test_unverified_fact_does_not_erase_earlier_successful_review_batch():
    record, coarse = setup("P.C. Josser is a 1931 film by Milton Rosmer with a red title card and no sound.")
    rows = [triple(), triple(relation="year", obj="1931"),
            triple(relation="by", obj="Milton Rosmer"), triple(relation="title card color", obj="red"),
            triple(relation="has sound", obj="no")]
    review_count = 0
    def complete(prompt):
        nonlocal review_count
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            review_count += 1
            return json.dumps(reviews(data)) if review_count == 1 else "{}"
        return json.dumps(extraction(rows))
    _, result = run(record, coarse, complete)
    assert len(text_facts(result)) == 4
    assert result["source_extraction"]["rejected_triple_count"] == 1
    require_source_fact_validation(result)


def test_missing_text_support_is_not_borrowed_from_matching_graph_relation():
    record, coarse = setup("P.C. Josser is a film.")
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            assert "stage0_kg" not in prompt
            return json.dumps(reviews(data, lambda _: ("not_supported", [], "The text never names a director.")))
        return json.dumps(extraction([triple("Milton Rosmer", "directed", "__TARGET__")]))
    _, result = run(record, coarse, complete, max_knowledge_repairs=0)
    assert len(result["relation_facts"]) == 1
    assert "existing:text" not in result["relation_facts"][0]["evidence_refs"]


def test_long_text_batches_bind_quotes_to_full_original_source():
    text = "P.C. Josser is a film. " + "Milton Rosmer directed P.C. Josser. " * 50
    record, coarse = setup(text)
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda _: ("supported", ["P.C. Josser is a film."], "Opening definition.")))
        return json.dumps(extraction([triple()]))
    planner, result = run(record, coarse, complete)
    assert len([c for c in planner.calls if c["stage"] == "stage1_knowledge"]) > 1
    assert len(text_facts(result)) == 1
    assert result["source_fact_validation"]["sources"] == [{"evidence_id": "existing:text", "sha256": digest(text)}]
    require_source_fact_validation(result)


def test_source_resplitting_cannot_bypass_semantic_review():
    record, coarse = setup("P.C. Josser is a film. " + "Milton Rosmer directed P.C. Josser. " * 8)
    first = True
    def complete(prompt):
        nonlocal first
        data = payload(prompt)
        if first:
            first = False
            return '{"entity_profile":'
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda _: ("not_supported", [], "No filming date is established.")))
        return json.dumps(extraction([triple(relation="filmed in", obj="1931")]))
    planner, result = run(record, coarse, complete, max_knowledge_repairs=0)
    assert text_facts(result) == []
    assert any(call.get("source_recovery", {}).get("status") == "partial" for call in planner.calls)
    assert result['source_extraction']['status'] == 'partial'
    require_source_fact_validation(result)


def test_repeated_quotes_point_to_the_original_span_of_each_reviewed_batch():
    sentence = "P.C. Josser is a film. "
    record, coarse = setup(sentence * 70)
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda _: ("supported", [sentence.strip()], "Explicit definition in this chunk.")))
        return json.dumps(extraction([triple()]))
    planner, result = run(record, coarse, complete)
    reviewed_calls = [call for call in planner.calls if call["stage"] == "stage1_knowledge"
                      and call['source_fact_validation']['review_requests']]
    batches = [call['text_extraction_batch'] for call in reviewed_calls]
    spans = [review['evidence_spans'][0] for call in reviewed_calls
             for review in call['source_fact_validation']['reviews']]
    assert len(batches) == len(spans) == 1
    assert all(batch["source_char_start"] <= span["char_start"] < span["char_end"] <= batch["source_char_end"]
               for batch, span in zip(batches, spans))
    assert result['source_fact_validation']['review_cache_hits'] > 0
    assert all(review['evidence_spans'][0] == spans[0]
               for review in result['source_fact_validation']['reviews'])
    require_source_fact_validation(result)


def test_review_deadline_quarantines_facts_without_overlapping_retry(monkeypatch):
    record, coarse = setup()
    now, deadlines = [0.0], []
    monkeypatch.setattr("mmkgc.stages.semantic.time.perf_counter", lambda: now[0])
    def complete(prompt):
        data = payload(prompt); deadlines.append(KNOWLEDGE_REQUEST_CONTEXT.get()["deadline"])
        if data.get("schema") == REVIEW_SCHEMA:
            now[0] = 2.0
            return json.dumps(reviews(data))
        return json.dumps(extraction([triple()]))
    planner, result = run(record, coarse, complete, knowledge_stage_timeout_seconds=1)
    assert deadlines == [1.0, 1.0]
    assert text_facts(result) == [] and len(planner.calls) == 2
    assert result["source_fact_validation"]["reviews"][0]["status"] == "unverified"


@pytest.mark.parametrize("supported", [True, False])
def test_rows_preserved_during_format_recovery_also_require_source_support(supported):
    record, coarse = setup("P.C. Josser is a film. " + "Milton Rosmer directed P.C. Josser. " * 8)
    phase = ["initial"]
    def complete(prompt):
        data = payload(prompt)
        if data.get("schema") == REVIEW_SCHEMA:
            return json.dumps(reviews(data, lambda _: (
                ("supported", ["P.C. Josser is a film."], "The source defines the film.") if supported
                else ("not_supported", [], "This assertion is not established."))))
        if data.get("repair_kind"):
            phase[0] = "recovery"
            return "{}"  # malformed patch forces resplitting
        if phase[0] == "initial":
            return json.dumps(extraction([triple(), {**triple(), "extra": "invalid"}]))
        return json.dumps(extraction([]))  # children omit the previously valid row
    planner, result = run(record, coarse, complete)
    assert len(text_facts(result)) == int(supported)
    recovery = next(call["source_recovery"] for call in planner.calls if "source_recovery" in call)
    assert recovery["preserved_valid_rows"] == int(supported)
    require_source_fact_validation(result)


def test_empty_extraction_makes_no_review_request_and_keeps_graph_facts():
    record, coarse = setup()
    planner, result = run(record, coarse, lambda _: json.dumps(extraction([])))
    assert len(planner.calls) == 1
    assert result["source_fact_validation"]["review_requests"] == 0
    assert len(result["relation_facts"]) == 1
    require_source_fact_validation(result)


def test_transport_failure_leaves_claim_unverified():
    record, coarse = setup()
    def complete(prompt):
        if payload(prompt).get("schema") == REVIEW_SCHEMA:
            raise ConnectionError("Review connection failed")
        return json.dumps(extraction([triple()]))
    planner, result = run(record, coarse, complete)
    assert text_facts(result) == []
    assert len(planner.calls[0]["attempts"]) == 1
    assert result["source_fact_validation"]["reviews"][0]["status"] == "unverified"


def valid_knowledge():
    record, coarse = setup()
    def complete(prompt):
        data = payload(prompt)
        return json.dumps(reviews(data) if data.get("schema") == REVIEW_SCHEMA else extraction([triple()]))
    planner, knowledge = run(record, coarse, complete)
    return record, coarse, planner, knowledge


@pytest.mark.parametrize("mutation", ["triple", "source", "span", "hash", "target", "checks", "missing", "status", "unknown_ref", "lost_ref"])
def test_saved_validation_cannot_be_reused_after_fact_or_source_changes(mutation):
    _, _, _, original = valid_knowledge()
    knowledge = deepcopy(original)
    proof = knowledge["source_fact_validation"]; review = proof["reviews"][0]
    if mutation == "triple": text_facts(knowledge)[0]["object"] = "person"
    elif mutation == "source": next(e for e in knowledge["evidence_catalog"] if e["evidence_id"] == "existing:text")["content"] = "Changed source."
    elif mutation == "span": review["evidence_spans"][0]["char_start"] += 1
    elif mutation == "hash": review["claim_sha256"] = "invalid"
    elif mutation == "target": proof["target"]["label"] = "Another entity"
    elif mutation == "checks": review["checks"]["qualifiers"] = False
    elif mutation == "missing": proof["reviews"] = []
    elif mutation == "status": review["status"] = "not_supported"
    elif mutation == "unknown_ref": text_facts(knowledge)[0]["evidence_refs"] = ["invented:source"]
    elif mutation == "lost_ref": text_facts(knowledge)[0]["evidence_refs"] = []
    with pytest.raises(ValueError, match="source fact validation"):
        require_source_fact_validation(knowledge)
    from mmkgc.stages.candidate_planning import planning_facts
    with pytest.raises(ValueError, match="source fact validation"):
        planning_facts(knowledge)
    from mmkgc.adapters.entity_identity import require_identity_grounding
    with pytest.raises(ValueError, match="source fact validation"):
        require_identity_grounding(knowledge)
    require_source_fact_validation({})  # legacy read compatibility


def test_validation_is_saved_and_rechecked_on_generation_resume(tmp_path, monkeypatch):
    from mmkgc.io import RunWriter
    from mmkgc.io.resume import load_saved_image_run
    from mmkgc.pipeline import PreparedEntity, _semantic_model_calls
    from mmkgc.stages.candidate_planning import apply_fact_selection
    from mmkgc.stages.plan_context import compile_plan_context
    from mmkgc.plan_schema import FACT_SELECTION_SCHEMA
    from test_generation_only import pipeline, prepared

    record, coarse, planner, knowledge = valid_knowledge()
    response = {"status": "ready", "selected_fact_ids": [knowledge["relation_facts"][0]["fact_id"]]}
    selection, reasoning = compile_plan_context(knowledge, apply_fact_selection(knowledge, response, "image", 8), "image")
    calls = _semantic_model_calls(planner, start_index=0) + [{"stage": "stage2_selection", "status": "applied",
        "response_text": json.dumps(response), "response_schema_version": FACT_SELECTION_SCHEMA, "max_selected_facts": 8}]
    item = PreparedEntity(record, "image", prepared().coarse, knowledge, selection, reasoning, calls)
    writer = RunWriter(tmp_path, "source_support", {})
    writer.write_entity(pipeline(monkeypatch).finish(item))
    root = writer.entities_dir / record.entity_key
    restored, _ = load_saved_image_run(root, record, 3)
    assert restored.knowledge["source_fact_validation"] == knowledge["source_fact_validation"]
    assert restored.model_calls[0]["stage"] == "stage1_source_fact_review"
    assert restored.model_calls[0]["reviews"]
    path = root / "1_knowledge_modeling.json"
    artifact = json.loads(path.read_text())
    artifact["data"]["source_fact_validation"]["reviews"][0]["evidence_spans"][0]["quote"] = "invented"
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="source fact validation"):
        load_saved_image_run(root, record, 3)
