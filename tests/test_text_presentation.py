"""Text diversity changes expressions while retaining the common evidence scope."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalTextGenerator, load_qwen_config
from mmkgc.io.writer import RunWriter
from mmkgc.pipeline import MMKGCPipeline, PreparedEntity
from mmkgc.ranking.context import candidate_ranking_context
from mmkgc.stages.generation import relation_alternation_generation
from mmkgc.stages.text_presentation import (
    TEXT_PRESENTATION_POLICY, duplicate_text, validate_text_plan, TextPresentationValidationError,
)
from test_shared_fact_selection import selected, target

FIRST = "Museum has a red brick facade and an arched entrance."
SECOND = "An arch forms the entrance to Museum, whose facade is made of red brick."
THIRD = "Red brick defines Museum's facade; visitors enter through an arch."


class Texts:
    uses_structured_prompts = True
    max_concurrency = 4
    def __init__(self, replies):
        self.replies, self.inputs = iter(replies), []
    def generate_with_context(self, *args, context):
        self.inputs.append(deepcopy(context))
        return next(self.replies)


def generate(replies):
    knowledge, selection, reasoning = selected("text")
    before = deepcopy((knowledge, selection, reasoning))
    generator = Texts(replies)
    result = relation_alternation_generation(target(), "text", knowledge, reasoning, selection,
                                            generator, None, candidate_budget=3)
    assert before == (knowledge, selection, reasoning)
    return generator, result


@pytest.mark.parametrize("copy", [FIRST.upper(), FIRST.replace(".", "!"), "Text 2: " + FIRST,
    FIRST + " It is a building."])
def test_exact_copies_and_generic_padding_are_rejected(copy):
    assert duplicate_text(copy, [FIRST]) is not None


def test_shared_facts_do_not_make_a_restructured_description_a_copy():
    assert duplicate_text(SECOND, [FIRST]) is None
    assert duplicate_text(THIRD, [FIRST, SECOND]) is None


def test_duplicate_rewrite_keeps_scope_and_history_of_accepted_texts_only():
    generator, result = generate([FIRST, FIRST, THIRD, SECOND])
    candidates = result["relation_alternation_generation"]["text_candidates"]
    assert [c["generated_content"]["value"] for c in candidates] == [FIRST, SECOND, THIRD]
    assert candidates[1]["metadata"]["presentation_rewrites"] == 1
    assert all(c["source_fact_refs"] == candidates[0]["source_fact_refs"] for c in candidates)
    assert all(c["verification_targets"] == candidates[0]["verification_targets"] for c in candidates)
    assert all(item["presentation_context"]["previous_candidates"] == [] for item in generator.inputs)
    assert all(not item["presentation_context"]["rewrite_feedback"] for item in generator.inputs[:3])
    assert generator.inputs[-1]["presentation_context"]["rewrite_feedback"]["rejected_texts"] == [FIRST]
    seeds = [c["presentation_context"]["sampling_seed"] for c in generator.inputs]
    assert len(set(seeds)) == len(seeds)
    search = result["relation_alternation_generation"]["text_presentation_search"]
    assert search["requests"] == 4 and search["duplicate_rewrites"] == 1 and search["shortfall"] == 0


def test_exhausted_rewrites_do_not_copy_text_into_missing_slots():
    generator, result = generate([FIRST] * 7)
    payload = result["relation_alternation_generation"]
    assert len(generator.inputs) == 7 and len(payload["text_candidates"]) == 1
    assert payload["text_presentation_search"]["status"] == "diversity_shortfall"
    assert payload["text_presentation_search"]["shortfall"] == 2
    assert len(result["model_calls"]) == 7
    assert sum(c["presentation_disposition"] == "duplicate_skipped" for c in result["model_calls"]) == 2


def plan(order=None):
    return {"opening_fact_id": (order or ["rf:2", "rf:3"])[0],
            "opening_subject": "Museum", "fact_groups": [order or ["rf:2", "rf:3"]],
            "fact_order": order or ["rf:2", "rf:3"], "organization": "Lead with facade material",
            "sentence_structure": "One coordinated sentence", "difference_from_previous": ""}


@pytest.mark.parametrize("problem", ["missing", "extra", "repeat"])
def test_plan_cannot_change_the_fact_scope(problem):
    facts = [{"fact_id": "rf:2"}, {"fact_id": "rf:3"}]
    proposed = plan(); previous = []
    if problem == "missing": proposed["fact_order"] = ["rf:2"]
    if problem == "extra": proposed["fact_order"].append("rf:99")
    if problem == "repeat": proposed["fact_order"] = ["rf:2", "rf:2", "rf:3"]
    with pytest.raises(TextPresentationValidationError): validate_text_plan(proposed, facts, previous)


def test_adapter_plans_then_writes_and_records_all_sampling_requests(monkeypatch):
    requests = []
    replies = iter([json.dumps(plan()), FIRST])
    class Response:
        def __init__(self, value): self.value = value
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": self.value}}]}).encode()
    def send(req, timeout):
        requests.append(json.loads(req.data))
        return Response(next(replies))
    monkeypatch.setattr("mmkgc.adapters.qwen.request.urlopen", send)
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "secret",
        temperature=0, text_temperature=.5, text_top_p=.9, text_use_plan=True))
    context = {"source_facts": [{"fact_id": "rf:2"}, {"fact_id": "rf:3"}],
               "presentation_context": {"policy_version": TEXT_PRESENTATION_POLICY,
                 "remaining_request_budget": 6, "sampling_seed": 321, "previous_candidates": []}}
    assert generator.generate_with_context("Museum", "museum", "facade", "", [], context=context) == FIRST
    call = generator.consume_last_call("Q0", "text_001")
    assert len(requests) == 2 and [r["seed"] for r in requests] == [321, 322]
    assert all(r["temperature"] == .5 and r["top_p"] == .9 for r in requests)
    from mmkgc.stages.text_presentation import normalize_text_plan
    assert call["text_plan"] == normalize_text_plan(plan(), context["source_facts"]) and len(call["sampling_attempts"]) == 2
    assert generator.consume_last_call("Q0", "text_001") is None
    actual = json.loads(requests[1]["messages"][1]["content"].split("INPUT_JSON:\n")[1])
    assert actual["text_plan"] == call["text_plan"] and actual["source_facts"] == context["source_facts"]
    assert "text_plan" not in context


def test_invalid_plans_consume_budget_and_do_not_escape_as_candidate_text(monkeypatch):
    requests = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()
    def send(req, timeout):
        requests.append(json.loads(req.data))
        return Response()
    monkeypatch.setattr("mmkgc.adapters.qwen.request.urlopen", send)
    knowledge, selection, reasoning = selected("text")
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "secret", text_use_plan=True))
    result = relation_alternation_generation(target(), "text", knowledge, reasoning, selection,
                                            generator, None, candidate_budget=3)
    payload = result["relation_alternation_generation"]
    assert payload["text_candidates"] == []
    assert len(requests) == payload["text_presentation_search"]["requests"]
    assert 0 < len(requests) <= payload["text_presentation_search"]["request_budget"] == 18
    assert payload["text_presentation_search"]["shortfall"] == 3
    assert all(1 <= len(call["sampling_attempts"]) <= 2 for call in result["model_calls"])


def test_wire_config_preserves_independent_text_and_image_sampling(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("lmm:\n  model_name: Qwen/test\n  base_url: http://localhost/v1\n  api_key: EMPTY\n"
                    "inference:\n  temperature: 0\n  text_temperature: 0.5\n  text_top_p: 0.85\n"
                    "  image_prompt_temperature: 0.3\n")
    config = load_qwen_config(path)
    assert config.temperature == 0 and config.text_temperature == .5 and config.text_top_p == .85
    assert config.image_prompt_temperature == .3


def test_no_evidence_does_not_attempt_writing_plans():
    from mmkgc.stages.candidate_planning import apply_fact_selection
    from mmkgc.stages.plan_context import compile_plan_context
    knowledge, _, _ = selected("text")
    selection = apply_fact_selection(knowledge, {"status": "insufficient_evidence", "selected_fact_ids": []}, "text", 8)
    selection, reasoning = compile_plan_context(knowledge, selection, "text")
    generator = Texts([])
    result = relation_alternation_generation(target(), "text", knowledge, reasoning, selection,
                                            generator, None, candidate_budget=3)
    assert generator.inputs == []
    assert result["relation_alternation_generation"]["text_presentation_search"]["status"] == "insufficient_evidence"


def test_shortfall_is_saved_and_only_real_candidates_reach_ranking(tmp_path):
    knowledge, selection, reasoning = selected("text")
    calls = []
    class Ranker:
        def rank(self, context):
            calls.append(context)
            assert len(context.text_candidates) == 1
            candidate_ranking_context(context, context.text_candidates[0])
            return {"ranking_status": "completed", "text_ranking": {"best_candidate_id": "text_001",
                    "ranked_candidates": [], "rejected_candidates": []}}
    pipeline = MMKGCPipeline(candidate_budget=3, text_generator=Texts([FIRST] * 7), ranking_engine=Ranker())
    result = pipeline.finish(PreparedEntity(target(), "text", {}, knowledge, selection, reasoning, []))
    assert len(calls) == 1
    assert result["final"]["generation_status"] == "diversity_shortfall"
    writer = RunWriter(tmp_path, "shortfall", {})
    writer.write_entity(result)
    saved = json.loads((writer.entities_dir / "Q0/3_relation_alternation_generation.json").read_text())["data"]
    assert saved["text_presentation_search"]["shortfall"] == 2
    assert len(saved["text_candidates"]) == 1
    assert len((writer.entities_dir / "Q0/model_calls.jsonl").read_text().splitlines()) == 7


@pytest.mark.parametrize("options", [{"text_temperature": -1}, {"text_temperature": float("nan")},
                                      {"text_top_p": 0}, {"text_top_p": True}])
def test_bad_sampling_settings_are_rejected(options):
    with pytest.raises(ValueError): QwenConfig("Qwen/test", "http://localhost/v1", "secret", **options)
