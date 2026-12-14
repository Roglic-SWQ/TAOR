"""Compact prompts retain factual scope without anchoring independent samples."""
from copy import deepcopy
import json

import pytest

from mmkgc.generation_prompts import build_generation_prompt, generation_payload
from mmkgc.adapters.qwen import QwenConfig, QwenLocalTextGenerator
from mmkgc.stages.text_presentation import TEXT_PRESENTATION_POLICY
from test_text_plan_reuse import install


def decoded(prompt):
    return json.loads(prompt.split("INPUT_JSON:\n", 1)[1])


def test_compact_input_keeps_selected_facts_qualifiers_and_image_scope_only():
    fact = {"fact_id": "f1", "subject": "Film", "relation": "actedIn", "object": "Actor",
            "direction": "in", "qualifiers": {"year": "2013", "uncertain": True},
            "observation_scope": {"kind": "supplied_image", "original_image_refs": ["I1"]},
            "evidence_refs": ["E1"]}
    context = {"source_facts": [fact], "source_evidence": [{"content": "PRIVATE_POSTER_CONTENT"}],
        "identity_context": {"core_identity": "PRIVATE_LONG_IDENTITY"},
        "presentation_context": {"policy_version": TEXT_PRESENTATION_POLICY,
            "previous_candidates": ["PRIVATE_PREVIOUS_BODY"], "duplicate_check": {"private": True}}}
    before = deepcopy(context)
    prompt = build_generation_prompt("text", generation_payload("Film", "film", "actedIn", "", [], context))
    payload = decoded(prompt)
    assert "PRIVATE_" not in prompt
    assert payload["source_facts"] == [{key: value for key, value in fact.items() if key != "evidence_refs"}]
    assert context == before
    assert set(payload) == {"prompt_version", "entity", "source_facts", "generation_step"}


def test_factual_repair_contains_specific_edit_and_previous_body_without_observation_dump():
    feedback = {"previous_content": {"type": "text", "value": "Fernando is a footballer."},
        "operations": [{"action": "add", "expected": "Fernando plays for Equatorial Guinea.",
                        "observed": "", "check_id": "INTERNAL_CHECK"}],
        "observation": {"reason": "PRIVATE_FULL_OBSERVATION"}}
    payload = generation_payload("Fernando", "footballer", "playsFor", "", [],
                                 {"regeneration_feedback": feedback})
    prompt = build_generation_prompt("text", payload)
    edit = decoded(prompt)["edit"]
    assert edit["previous_text"] == "Fernando is a footballer."
    assert edit["changes"] == [{"action": "add", "expected": "Fernando plays for Equatorial Guinea.", "observed": ""}]
    assert "PRIVATE_" not in prompt and "INTERNAL_CHECK" not in prompt


def test_default_adapter_makes_one_sample_without_a_plan_request(monkeypatch):
    calls = install(monkeypatch, ["Museum has a red brick facade."])
    generator = QwenLocalTextGenerator(QwenConfig("test", "http://localhost/v1", "EMPTY",
                                                text_temperature=.5, text_top_p=.85))
    text = generator.generate_with_context("Museum", "museum", "facade", "", [], context={
        "source_facts": [{"claim": "Museum has a red brick facade."}],
        "presentation_context": {"policy_version": TEXT_PRESENTATION_POLICY,
            "remaining_request_budget": 1, "sampling_seed": 42}})
    assert text == "Museum has a red brick facade."
    assert len(calls) == 1 and calls[0]["seed"] == 42 and calls[0]["temperature"] == .5
    assert calls[0]["top_p"] == .85
    audit = generator.consume_last_call("Q0", "text_001")
    assert audit["generation_steps"] == ["text_describe"] and "text_plan" not in decoded(audit["prompt"])


def test_default_adapter_records_truncation_and_does_not_accept_it(monkeypatch):
    install(monkeypatch, [("Museum has a", "length")])
    generator = QwenLocalTextGenerator(QwenConfig("test", "http://localhost/v1", "EMPTY"))
    with pytest.raises(ValueError, match="truncated"):
        generator.generate_with_context("Museum", "museum", "facade", "", [], context={
            "presentation_context": {"policy_version": TEXT_PRESENTATION_POLICY,
                "remaining_request_budget": 1, "sampling_seed": 42}})
    assert generator.consume_last_call("Q0", "text_001")["status"] == "failed"


def test_unchanged_repair_is_not_cached_as_a_completed_edit(monkeypatch, tmp_path):
    from mmkgc.text_completion.runtime import CachedTextRepairGenerator
    from mmkgc.text_completion.cache import ValidatedTextCache
    calls = install(monkeypatch, ["MUSEUM HAS A RED BRICK FACADE!", "Museum has a red brick facade."])
    cache = ValidatedTextCache(tmp_path / "cache")
    generator = CachedTextRepairGenerator(QwenConfig("test", "http://localhost/v1", "EMPTY"), cache=cache)
    context = {"regeneration_feedback": {"previous_content": {
        "type": "text", "value": "Museum has a red brick facade."}, "operations": [{
            "action": "add", "expected": "Museum has an arched entrance."}]}}
    for _ in range(2):
        generator.generate_with_context("Museum", "museum", "entrance", "", [], context=context)
        assert generator.consume_last_call("Q0", "text_safe_001")["repair_status"] == "unchanged"
    assert len(calls) == 2 and not list((tmp_path / "cache").glob("text_repairs/*.json"))
