"""Sequential accepted history, compact plans, body-only rewrites and bounded replans."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalTextGenerator
from mmkgc.generation_prompts import build_generation_prompt, generation_payload
from mmkgc.stages.generation import relation_alternation_generation
from mmkgc.stages.text_presentation import (
    TEXT_PRESENTATION_POLICY, TextPresentationValidationError,
    compact_text_plan, validate_text_plan, validate_text_realization,
    normalize_text_plan,
)
from test_shared_fact_selection import selected, target
from test_text_presentation import FIRST, SECOND, THIRD, plan


def opening_plan(subject="Museum", order=None, structure="One coordinated sentence", groups=None):
    value = plan(order)
    value.update(opening_subject=subject, sentence_structure=structure,
                 fact_groups=groups or [value["fact_order"]])
    return value


def normalized(plan):
    facts = [{"fact_id": "rf:2", "subject": "Museum", "object": "red brick"},
             {"fact_id": "rf:3", "subject": "Museum", "object": "arch"}]
    return normalize_text_plan(plan, facts)


def install(monkeypatch, replies):
    captured = []
    iterator = iter(replies)
    class Response:
        def __init__(self, value): self.value = value
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            value, finish = self.value if isinstance(self.value, tuple) else (self.value, "stop")
            text = json.dumps(value) if isinstance(value, dict) else value
            return json.dumps({"choices": [{"finish_reason": finish, "message": {"content": text}}]}).encode()
    def send(req, timeout):
        captured.append(json.loads(req.data))
        return Response(next(iterator))
    monkeypatch.setattr("mmkgc.adapters.qwen.request.urlopen", send)
    return captured


def generate(monkeypatch, replies):
    captured = install(monkeypatch, replies)
    knowledge, selection, reasoning = selected("text")
    before = deepcopy((knowledge, selection, reasoning))
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY",
                                               text_temperature=.5, text_top_p=.9, text_use_plan=True))
    output = relation_alternation_generation(target(), "text", knowledge, reasoning, selection,
                                            generator, None, candidate_budget=3)
    assert before == (knowledge, selection, reasoning)
    assert generator.consume_last_call("Q0", "text_003") is None
    return captured, output


def payloads(captured):
    return [json.loads(body["messages"][-1]["content"].split("INPUT_JSON:\n", 1)[1]) for body in captured]


def test_planning_uses_compact_accepted_history_and_no_full_or_rejected_drafts():
    old = opening_plan()
    old["difference_from_previous"] = "PRIVATE_LONG_OLD_EXPLANATION"
    context = {"source_facts": [{"fact_id": "rf:2"}, {"fact_id": "rf:3"}],
        "source_evidence": [{"content": "PRIVATE_LONG_EVIDENCE"}],
        "presentation_context": {"policy_version": TEXT_PRESENTATION_POLICY,
            "previous_candidates": ["PRIVATE_OLD_BODY"], "previous_text_plans": [old],
            "rejected_text_plans": [old], "retained_text_plan": old,
            "rewrite_feedback": {"rejected_texts": ["PRIVATE_REJECTED_BODY"]}}}
    payload = generation_payload("Museum", "museum", "facade", "", [], context)
    payload["generation_step"] = "text_plan"
    before = deepcopy(payload)
    prompt = build_generation_prompt("text", payload)
    compact = json.loads(prompt.split("INPUT_JSON:\n", 1)[1])
    assert "PRIVATE_" not in prompt
    assert compact["source_facts"] == context["source_facts"]
    assert compact["presentation_context"]["previous_text_plans"] == [compact_text_plan(old)]
    assert "difference_from_previous" not in compact["presentation_context"]["previous_text_plans"][0]
    assert "previous_candidates" not in compact["presentation_context"]
    assert payload == before


def test_three_candidates_are_sequential_and_only_bodies_read_accepted_texts(monkeypatch):
    p1 = opening_plan()
    p2 = opening_plan("arch", ["rf:3", "rf:2"], "A relative clause")
    p3 = opening_plan("red brick", structure="Two simple clauses")
    captured, output = generate(monkeypatch, [p1, FIRST, p2, SECOND, p3, THIRD])
    inputs = payloads(captured)
    assert [p["generation_step"] for p in inputs] == ["text_plan", "text_describe"] * 3
    for index in range(3):
        planning, body = inputs[index * 2:index * 2 + 2]
        assert "previous_candidates" not in planning["presentation_context"]
        assert len(planning["presentation_context"]["previous_text_plans"]) == index
        assert "presentation_context" not in body
    candidates = output["relation_alternation_generation"]["text_candidates"]
    assert [candidate["generated_content"]["value"] for candidate in candidates] == [FIRST, SECOND, THIRD]
    assert all(candidate["verification_targets"] == candidates[0]["verification_targets"] for candidate in candidates)
    assert len({body["seed"] for body in captured}) == 6
    assert output["relation_alternation_generation"]["text_presentation_search"]["requests"] == len(captured)


def test_first_body_duplicate_reuses_its_valid_plan_without_another_plan_request(monkeypatch):
    p1 = opening_plan()
    p2 = opening_plan(structure="One relative clause")
    p3 = opening_plan("red brick", structure="Two simple clauses")
    rewritten = "Museum's facade consists of red brick, while an arch marks its entrance."
    captured, output = generate(monkeypatch, [p1, FIRST, p2, FIRST, rewritten, p3, THIRD])
    inputs = payloads(captured)
    assert [p["generation_step"] for p in inputs][2:5] == ["text_plan", "text_describe", "text_describe"]
    assert inputs[3]["text_plan"] == inputs[4]["text_plan"] == normalized(p2)
    assert inputs[4]["rewrite"]["previous_text"] == FIRST
    assert "presentation_context" not in inputs[4]
    calls = [call for call in output["model_calls"] if call.get("candidate_id") == "text_002"]
    assert calls[-1]["text_plan_reused"] is True and calls[-1]["plan_calls"] == []
    assert calls[-1]["generation_steps"] == ["text_describe"]
    assert len(calls[-1]["sampling_attempts"]) == 1
    payload = output["relation_alternation_generation"]
    assert payload["text_candidates"][1]["metadata"]["text_body_rewrites"] == 1
    assert payload["text_presentation_search"]["requests"] == len(captured) == 7


def test_two_body_failures_then_replan_and_rejected_plan_stays_out_of_accepted_history(monkeypatch):
    p1 = opening_plan()
    p2 = opening_plan(structure="One relative clause")
    replacement = opening_plan("arch", ["rf:3", "rf:2"], "A relative clause")
    p3 = opening_plan("red brick", structure="Two simple clauses")
    captured, output = generate(monkeypatch, [p1, FIRST, p2, FIRST, FIRST, replacement, SECOND, p3, THIRD])
    inputs = payloads(captured)
    assert [p["generation_step"] for p in inputs][2:7] == [
        "text_plan", "text_describe", "text_describe", "text_plan", "text_describe"]
    replan = inputs[5]["presentation_context"]
    assert replan["rejected_text_plans"] == [compact_text_plan(normalized(p2))]
    assert replan["previous_text_plans"] == [compact_text_plan(normalized(p1))]
    assert replan["replanning_reason"] == "same_words"
    assert inputs[7]["presentation_context"]["previous_text_plans"] == [
        compact_text_plan(normalized(p1)), compact_text_plan(normalized(replacement))]
    assert output["relation_alternation_generation"]["text_candidates"][1]["metadata"]["text_replans"] == 1
    assert output["relation_alternation_generation"]["text_presentation_search"]["requests"] == len(captured) == 9


def test_body_with_different_opening_reaches_actual_expression_checks(monkeypatch):
    p1 = opening_plan()
    p2 = opening_plan("arch", ["rf:3", "rf:2"], "A relative clause")
    p3 = opening_plan("red brick", structure="Two simple clauses")
    captured, output = generate(monkeypatch, [p1, FIRST, p2, SECOND, p3, THIRD])
    inputs = payloads(captured)
    assert inputs[3]["generation_step"] == "text_describe" and inputs[3]["text_plan"] == normalized(p2)
    assert output["relation_alternation_generation"]["text_presentation_search"]["shortfall"] == 0


def test_abandoned_plan_is_advisory_and_a_different_body_still_passes(monkeypatch):
    p1 = opening_plan()
    abandoned = opening_plan(structure="One relative clause")
    replacement = opening_plan("arch", ["rf:3", "rf:2"], "A relative clause")
    p3 = opening_plan("red brick", structure="Two simple clauses")
    captured, output = generate(monkeypatch, [
        p1, FIRST, abandoned, FIRST, FIRST, abandoned, SECOND, p3, THIRD])
    inputs = payloads(captured)
    assert inputs[5]["generation_step"] == "text_plan" and inputs[6]["generation_step"] == "text_describe"
    assert inputs[5]["presentation_context"]["rejected_text_plans"] == [compact_text_plan(normalized(abandoned))]
    assert "previous_candidates" not in inputs[5]["presentation_context"]
    candidates = output["relation_alternation_generation"]["text_candidates"]
    assert candidates[1]["metadata"]["text_plan"] == normalized(abandoned)
    search = output["relation_alternation_generation"]["text_presentation_search"]
    assert search["requests"] == len(captured) == 9


def test_persistent_duplicates_stop_with_real_shortfall_and_bounded_requests(monkeypatch):
    plans = [opening_plan(), opening_plan(structure="A relative clause"),
        opening_plan(groups=[["rf:2"], ["rf:3"]], structure="Two coordinated clauses"),
        opening_plan(structure="An appositive clause"),
        opening_plan(groups=[["rf:2"], ["rf:3"]], structure="Two simple clauses")]
    replies = [plans[0], FIRST,
        plans[1], FIRST, FIRST, plans[2], FIRST,
        plans[3], FIRST, FIRST, plans[4], FIRST]
    captured, output = generate(monkeypatch, replies)
    payload = output["relation_alternation_generation"]
    assert len(payload["text_candidates"]) == 1
    assert payload["text_presentation_search"]["status"] == "diversity_shortfall"
    assert payload["text_presentation_search"]["shortfall"] == 2
    assert payload["text_presentation_search"]["requests"] == len(captured) == 12
    assert len(captured) <= payload["text_presentation_search"]["request_budget"] == 18


@pytest.mark.parametrize("field,value", [
    ("sentence_structure", "Use different words naturally"),
    ("opening_subject", "A different opening"),
    ("sentence_structure", "Museum features a facade and an entrance"),
    ("opening_subject", "Unknown Person"),
    ("fact_groups", [["rf:2"], ["rf:2"]]),
])
def test_specific_plan_choices_are_required_without_changing_fact_scope(field, value):
    facts = [{"fact_id": "rf:2", "subject": "Museum", "relation": "facade material", "object": "red brick"},
             {"fact_id": "rf:3", "subject": "Museum", "relation": "entrance shape", "object": "arch"}]
    proposed = opening_plan()
    proposed[field] = value
    with pytest.raises(TextPresentationValidationError):
        validate_text_plan(proposed, facts, [])


def test_same_plan_is_advisory_and_cannot_itself_prove_body_diversity():
    proposed = opening_plan()
    proposed["difference_from_previous"] = "This is entirely different."
    audit = validate_text_plan(proposed, [{"fact_id": "rf:2"}, {"fact_id": "rf:3"}], [compact_text_plan(plan())])
    assert audit["repeated_plan_indices"] == [0] and audit["advisory"]


def test_retained_plan_can_use_the_last_single_request_in_the_budget(monkeypatch):
    captured = install(monkeypatch, [FIRST])
    context = {"source_facts": [{"fact_id": "rf:2"}, {"fact_id": "rf:3"}],
        "presentation_context": {"policy_version": TEXT_PRESENTATION_POLICY,
            "remaining_request_budget": 1, "sampling_seed": 7, "retained_text_plan": opening_plan()}}
    before = deepcopy(context)
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY", text_use_plan=True))
    assert generator.generate_with_context("Museum", "museum", "facade", "", [], context=context) == FIRST
    assert len(captured) == 1 and payloads(captured)[0]["generation_step"] == "text_describe"
    assert context == before
    call = generator.consume_last_call("Q0", "text_001")
    assert call["text_plan_reused"] and len(call["sampling_attempts"]) == 1


def test_opening_check_allows_an_article_but_does_not_claim_full_semantic_verification():
    assert validate_text_realization("The Museum has a facade.", opening_plan())["opening_subject_realized"]
    result = validate_text_realization("Red brick forms the facade of Museum.", opening_plan())
    assert not result["opening_subject_realized"] and result["advisory"]
