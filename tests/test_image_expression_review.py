"""Expression improvements bind visual goals to original sources and actual pixels."""

import json
from types import SimpleNamespace

from jsonschema import Draft202012Validator
import pytest

from mmkgc.ranking.contracts import freeze_value
from mmkgc.ranking.image_expression_review import validate_expression_plan
from mmkgc.ranking.image_input import ImageInput
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniJudgeParseError, GPT4OMiniRankingJudge
from test_fact_observation import png


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete_multimodal_structured(self, prompt, image, schema):
        Draft202012Validator.check_schema(schema)
        self.calls.append((prompt, image, schema))
        return json.dumps(next(self.responses))


def fixture():
    target = {"check_id": "color", "fact_id": "f:color", "claim": "The tower has a red facade.",
              "evidence_refs": ["source:color"]}
    fact = {"fact_id": "f:color", "claim": target["claim"], "evidence_refs": target["evidence_refs"],
            "evidence_triples": ["(Tower, exterior color, red)"]}
    image = ImageInput.from_bytes(entity_key="tower", candidate_id="image_001", image_bytes=png())
    context = SimpleNamespace(entity_key="tower", entity_label="Tower",
                              relation_facts=freeze_value([fact]), supported_facts=freeze_value([fact]),
                              generated_image_inputs={"image_001": image})
    candidate = {"candidate_id": "image_001", "positive_prompt": "Untrusted blue tower in the city.",
                 "verification_targets": [target],
                 "observation": {"fact_checks": [{**target, "status": "unverifiable"}]},
                 "judge_rubrics": {"fact_expression_checks": [{"check_id": "color", "status": "not_expressed",
                                                              "reason": "The facade is hidden."}]}}
    plan = {"check_id": "color", "fact_id": "f:color", "expected": target["claim"],
            "evidence_refs": ["source:color"], "source_quote": "The tower has a red facade.",
            "visual_detail": "red facade", "visual_edit": "Frame the tower to show its red facade clearly.",
            "reason": "The source-backed facade is hidden.", "before_status": "missing", "confidence": .95}
    return context, candidate, plan, image


def test_one_plan_binds_frozen_sources_and_inspects_original_pixels():
    context, candidate, plan, image = fixture()
    client = Client({"plan": plan, "skip_reason": ""})
    result = GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert result["plan"] == plan
    assert len(client.calls) == 1
    assert client.calls[0][1] == image.as_data_url()
    request = json.loads(client.calls[0][0].split("INPUT_JSON:\n", 1)[1])
    assert request["ELIGIBLE_TARGETS"][0]["source_texts"] == [plan["source_quote"], "(Tower, exterior color, red)"]
    assert "identity" not in {row["check_id"] for row in request["ELIGIBLE_TARGETS"]}
    assert candidate["observation"]["fact_checks"][0]["status"] == "unverifiable"


@pytest.mark.parametrize("mutation", [
    {"source_quote": "Untrusted blue tower in the city.", "visual_detail": "blue tower"},
    {"visual_detail": "red facade with gold windows"},
    {"evidence_refs": ["source:another-fact"]},
    {"fact_id": "f:another-fact"},
    {"expected": "The neighboring building is red."},
    {"check_id": "identity"},
    {"confidence": True},
    {"before_status": "unverifiable"},
])
def test_invalid_source_goal_or_identity_plan_retries_once_then_fails(mutation):
    context, candidate, plan, _ = fixture()
    plan.update(mutation)
    client = Client({"plan": plan, "skip_reason": ""}, {"plan": plan, "skip_reason": ""})
    with pytest.raises(GPT4OMiniJudgeParseError):
        GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert len(client.calls) == 2


def test_cannot_return_multiple_goals_and_schema_repair_is_bounded():
    context, candidate, plan, _ = fixture()
    client = Client({"plan": [plan, plan], "skip_reason": ""}, {"plan": plan, "skip_reason": ""})
    result = GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert result["plan"] == plan and result["contract_repair_retries"] == 1
    assert len(client.calls) == 2


@pytest.mark.parametrize("status,skip", [("background_only", "background_only"),
                                         ("expressed", "no_expression_gap"),
                                         ("conflicting", "no_expression_gap")])
def test_background_or_nongap_never_calls_model(status, skip):
    context, candidate, _, _ = fixture()
    candidate["judge_rubrics"]["fact_expression_checks"][0]["status"] = status
    client = Client()
    result = GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert result["plan"] is None and result["skip_reason"] == skip
    assert client.calls == []


def test_sourceless_fact_never_uses_generated_prompt_as_evidence():
    context, candidate, _, _ = fixture()
    context.relation_facts = context.supported_facts = ()
    client = Client()
    result = GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert result["skip_reason"] == "no_source_visual_detail" and client.calls == []


@pytest.mark.parametrize("skip", ["uncertain_plan", "entity_scope_conflict", "no_source_visual_detail"])
def test_reviewer_can_abstain_even_when_gap_exists(skip):
    context, candidate, _, _ = fixture()
    client = Client({"plan": None, "skip_reason": skip})
    result = GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert result["plan"] is None and result["skip_reason"] == skip


def test_bare_team_relation_does_not_authorize_invented_uniform_colors():
    context, candidate, plan, _ = fixture()
    claim = "(Player, playsFor, Club A)"
    fact = {"fact_id": "f:color", "claim": claim, "evidence_refs": ["source:color"]}
    context.relation_facts = context.supported_facts = freeze_value([fact])
    candidate["verification_targets"][0]["claim"] = claim
    plan.update(expected=claim, source_quote=claim, visual_detail="blue-and-white jersey")
    with pytest.raises(ValueError, match="do not invent visual attributes"):
        validate_expression_plan(context, candidate, plan)
    client = Client({"plan": None, "skip_reason": "no_source_visual_detail"})
    result = GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)
    assert result["plan"] is None
    assert "does not establish uniform colors" in client.calls[0][0]


def result_fixture():
    context, candidate, plan, _ = fixture()
    candidate["candidate_id"] = "image_safe_001"
    candidate["expression_target"] = plan
    image = ImageInput.from_bytes(entity_key="tower", candidate_id="image_safe_001", image_bytes=png())
    context.generated_image_inputs = {"image_safe_001": image}
    check = {"check_id": "color", "status": "expressed", "observed": "The facade is visibly red.",
             "evidence": ["pixel: A red facade fills the central image."], "confidence": .97,
             "reason": "The complete requested physical detail is visible."}
    return context, candidate, check, image


@pytest.mark.parametrize("status", ["expressed", "missing", "uncertain"])
def test_result_review_attaches_new_pixels_and_does_not_certify_historical_identity(status):
    context, candidate, check, image = result_fixture()
    check["status"] = status
    client = Client({"check": check})
    result = GPT4OMiniRankingJudge(client).review_image_expression_result(context, candidate)
    assert result["check"] == check
    assert client.calls[0][1] == image.as_data_url()
    assert "whole historical relation or exact real-world identity" in client.calls[0][0]
    assert candidate["observation"]["fact_checks"][0]["status"] == "unverifiable"


@pytest.mark.parametrize("mutation", [{"check_id": "another-goal"}, {"evidence": ["context: red facade"]},
                                      {"confidence": float("nan")}, {"status": "supported"}])
def test_invalid_pixel_review_cannot_silently_pass(mutation):
    context, candidate, check, _ = result_fixture()
    check.update(mutation)
    client = Client({"check": check}, {"check": check})
    with pytest.raises(GPT4OMiniJudgeParseError):
        GPT4OMiniRankingJudge(client).review_image_expression_result(context, candidate)
    assert len(client.calls) == 2


def test_missing_pixels_skip_planning_and_fail_result_review_without_model_calls():
    context, candidate, _, _ = fixture()
    context.generated_image_inputs = {}
    client = Client()
    assert GPT4OMiniRankingJudge(client).review_image_expression(context, candidate)["plan"] is None
    context, candidate, _, _ = result_fixture()
    context.generated_image_inputs = {}
    with pytest.raises(ValueError, match="requires current candidate pixels"):
        GPT4OMiniRankingJudge(client).review_image_expression_result(context, candidate)
    assert client.calls == []


def test_foreign_candidate_pixels_are_rejected():
    context, candidate, _, _ = fixture()
    context.generated_image_inputs["image_001"] = ImageInput.from_bytes(
        entity_key="neighbor", candidate_id="image_001", image_bytes=png())
    with pytest.raises(ValueError, match="current entity and candidate"):
        GPT4OMiniRankingJudge(Client()).review_image_expression(context, candidate)
