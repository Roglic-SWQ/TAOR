"""Regression cases recovered from the 2026-11-17 text completion failures."""
from copy import deepcopy
from dataclasses import replace
import json

import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalTextGenerator
from mmkgc.stages.text_presentation import (
    TEXT_PRESENTATION_POLICY, normalize_text_plan, normalize_sentence_pattern,
    validate_text_plan, validate_text_realization, text_plan_catalog,
)
from mmkgc.text_completion.adapters import TextCompletionKnowledgePlanner
from mmkgc.text_completion.cache import ValidatedTextCache
from mmkgc.text_completion.context_budget import TextContextBudget, TextContextOverflow, compact_stage1_prompt
from mmkgc.stages.modeling import build_knowledge_input, apply_knowledge_response
from mmkgc.stages.coarse import coarse_relation_filtering
from mmkgc.stages.triples import build_triple_prompt
from test_image_knowledge import fixture, transport
from test_stage1_multi_image import scene, response
from test_text_completion_stage1_json import run
from test_text_plan_reuse import install
from test_text_duplicates import check, NEW, OLD


FACTS = [{"fact_id": "rf:1", "subject": "Ángel Pérez (footballer)", "relation": "playsFor", "object": "Club X"},
         {"fact_id": "rf:2", "subject": "Ángel Pérez (footballer)", "relation": "playsFor", "object": "Club Y"}]


def test_plan_three_fields_resolve_program_anchors_and_all_fact_aliases():
    proposed = {"opening_anchor_id": "a1", "fact_groups": [["F1", "F2"]], "sentence_pattern": "Subject-Verb-Object"}
    before = deepcopy(proposed)
    value = normalize_text_plan(proposed, FACTS)
    assert value == {"opening_anchor_id": "A1", "fact_groups": [["rf:1", "rf:2"]], "sentence_pattern": "active"}
    assert proposed == before
    audit = validate_text_plan(value, FACTS, [value])
    assert audit["repeated_plan_indices"] == [0] and audit["advisory"]
    assert validate_text_realization("Ángel Pérez is a footballer.", value, FACTS)["opening_subject_realized"]
    assert not validate_text_realization("Club X has a player.", value, FACTS)["opening_subject_realized"]


@pytest.mark.parametrize("groups", [[["F1"]], [["F1", "F1", "F2"]], [["F1", "F99"]]])
def test_plan_never_fills_missing_or_unknown_fact_ids(groups):
    with pytest.raises(ValueError):
        normalize_text_plan({"opening_anchor_id": "A1", "fact_groups": groups, "sentence_pattern": "active"}, FACTS)


def test_opening_anchor_must_be_supported_by_first_group():
    with pytest.raises(ValueError, match="first fact group"):
        normalize_text_plan({"opening_anchor_id": "A3", "fact_groups": [["F1"], ["F2"]], "sentence_pattern": "active"}, FACTS)


@pytest.mark.parametrize("name,expected", [("SVO", "active"), ("Subject + Verb + Object", "active"),
    ("Two simple clauses", "active"), ("relative_clause", "relative_clause"), ("An appositive clause", "apposition")])
def test_explicit_grammar_synonyms_are_not_rejected(name, expected):
    assert normalize_sentence_pattern(name) == expected


def test_no_modality_sources_preserve_graph_without_a_model_extraction(tmp_path, monkeypatch):
    entity, _ = scene(tmp_path, 1)
    entity = replace(entity, existing_modalities={}, image_paths=[])
    requests = transport(monkeypatch, [])
    client = TextCompletionKnowledgePlanner(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"), dataset_root=tmp_path)
    value = run(client, entity)
    assert requests == [] and len(value["relation_facts"]) > 0
    assert all(fact["fact_id"].startswith("rf:") for fact in value["relation_facts"])
    assert client.calls[-1]["policy"] == "no_modality_source_empty_extraction_v1"


def test_compact_prompt_keeps_source_observation_and_leaves_inputs_unchanged(tmp_path):
    entity, _ = fixture(tmp_path)
    inputs = build_knowledge_input(entity, "text", coarse_relation_filtering(entity, "text", catalogue_only=True))
    inputs["evidence_catalog"].append({"evidence_id": "existing:example", "source": "existing_modality", "content": "UNIQUE_SOURCE_OBSERVATION"})
    inputs["existing_modalities"]["image_summary"] = "UNIQUE_SOURCE_OBSERVATION"
    original = deepcopy(inputs)
    prompt = compact_stage1_prompt(build_triple_prompt(inputs))
    payload = json.loads(prompt.split("INPUT_JSON:\n")[1])
    assert "UNIQUE_SOURCE_OBSERVATION" in prompt and "image_summary" not in payload["existing_modalities"]
    assert inputs == original


def test_context_budget_counts_original_image_pixels_and_reserves_repairs(tmp_path):
    from mmkgc.adapters.image_knowledge import load_source_images
    from mmkgc.adapters.media_knowledge import SourceMedia
    entity, _ = fixture(tmp_path)
    sources = [SourceMedia("image", metadata, image=image) for image, metadata in load_source_images(entity, tmp_path)]
    budget = TextContextBudget(max_context=2048)
    audit = budget.estimate("Brief prompt", sources)
    assert audit["image_tokens"] > 0
    assert budget.output_limit(audit) <= 2048 - audit["estimated_input_tokens"] - budget.repair_reserve
    with pytest.raises(TextContextOverflow):
        budget.output_limit({"estimated_input_tokens": 1800, "max_context": 2048})


def test_overflow_splits_batches_preserving_originals_and_full_graph(tmp_path, monkeypatch):
    entity, _ = scene(tmp_path, 3)
    client = TextCompletionKnowledgePlanner(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"), dataset_root=tmp_path,
                                          cache=ValidatedTextCache(tmp_path / "cache"))
    original = client.context_budget.estimate
    def estimate(prompt, sources):
        value = original(prompt, sources)
        if len(sources) > 1:
            value["estimated_input_tokens"] = client.context_budget.max_context
        return value
    monkeypatch.setattr(client.context_budget, "estimate", estimate)
    # All three captions are cached/retained; every extraction sees its own original.
    requests = transport(monkeypatch, ["A red brick wall."] * 3 + [json.dumps(response([i])) for i in range(1, 4)])
    value = run(client, entity)
    assert len(requests) == 6
    extractions = requests[3:]
    assert all(sum(part.get("type") == "image_url" for part in body["messages"][-1]["content"]) == 1 for body in extractions)
    refs = {ref for fact in value["relation_facts"] for ref in fact["evidence_refs"]}
    assert all(f"existing:image:{i:03d}:original" in refs for i in range(1, 4))
    assert any(fact["fact_id"].startswith("rf:") for fact in value["relation_facts"])
    assert any(call["status"] == "image_source_isolation" for call in client.calls)
    calls = [call for call in client.calls if call.get("stage") == "stage1_knowledge" and call.get("status") == "applied"]
    assert len(calls) == 3
    assert all(len(call["media_input_metadata"]) == 1 for call in calls)


def test_duplicate_review_repairs_format_without_regenerating_body(monkeypatch):
    verdict = {"comparisons": [{"previous_index": 0, "decision": "distinct", "reason": "The actor leads the opening clause.",
        "aspect": "subject", "current_quote": "Actor Z starred", "previous_quote": "Director Y directed"}]}
    requests = install(monkeypatch, ['{"comparisons":', verdict])
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    value = generator.review_text_duplicates(NEW, [OLD], analysis=check(NEW, [OLD]), source_facts=[],
        entity_label="Film X", remaining_request_budget=2, sampling_seed=4)
    assert value == verdict and len(requests) == 2
    for body in requests:
        payload = json.loads(body["messages"][-1]["content"].split("INPUT_JSON:\n")[1])
        assert payload["current_text"] == NEW and payload["pairs"] == [{"previous_index": 0, "previous_text": OLD}]
        assert "local_check" not in str(payload)
    call = generator.consume_last_call("Q1", "text_002")
    assert len(call["sampling_attempts"]) == 2 and call["format_repair_requests"] == 1
