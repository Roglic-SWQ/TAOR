"""Image expression is the sole factual score; evidence still routes repairs."""
from copy import deepcopy
import json

from jsonschema import Draft202012Validator
import pytest

from mmkgc.ranking import image_fact_expression as expression
from mmkgc.ranking import image_judge_contract as strict
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
from mmkgc.ranking.engine import ModelFusionRankingEngine
from mmkgc.io.writer import _compact_stage4_candidate
from mmkgc.observation import repair_operations
from test_image_judge_observations import sample, Client


def payload_for(status="unverifiable", verified=None, score=2, expressed="partially_expressed"):
    context, candidate, payload, image = sample(status, verified)
    payload["protocol_version"] = expression.PROTOCOL_VERSION
    payload["scores"].pop("verified_fact_consistency")
    payload["scores"][expression.EXPRESSION_KEY] = {
        "score": score, "reason": "The source-backed red facade is partly visible; exact identity is not verified.",
        "evidence_refs": ["v1"]}
    payload["fact_expression_checks"] = [{
        "check_id": "color", "status": expressed,
        "evidence_refs": ["v1"] if expressed in ("expressed", "partially_expressed", "conflicting") else [],
        "context_refs": ["fact:1"] if expressed in ("expressed", "partially_expressed", "conflicting") else [],
        "reason": "Only the source-backed color aspect is conveyed; identity remains unverified."}]
    return context, candidate, payload, image


def judge(payload, *, context=None, candidate=None, image=None):
    default_context, default_candidate, _, default_image = sample()
    client = Client(payload)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True, use_image_fact_expression=True).judge_image(
        context or default_context, candidate or default_candidate, image_input=image or default_image)
    return result, client


def test_partial_expression_scores_without_a_separate_verification_score():
    context, candidate, payload, image = payload_for()
    Draft202012Validator.check_schema(expression.response_schema(candidate["verification_targets"]))
    result, client = judge(payload, context=context, candidate=candidate, image=image)
    details = result.score.details
    assert details["rubric_scores"][expression.EXPRESSION_KEY]["score"] == 2
    assert "verified_fact_consistency" not in details["rubric_scores"]
    assert "strict_fact_verification" not in details
    assert "fact_score_resolution" not in details
    assert set(details["rubric_scores"]) == set(expression.DIMENSIONS)
    assert set(details["rubric_aggregation"]["caps"]) == {"entity_semantics", expression.EXPRESSION_KEY}
    assert result.observation["fact_checks"][0]["status"] == "unverifiable"
    assert repair_operations(result.observation) == []
    assert result.score.normalized_score == pytest.approx(.5)
    request = json.loads(client.calls[0][0].split("INPUT_JSON:\n", 1)[1])
    assert request["protocol_version"] == expression.PROTOCOL_VERSION
    assert expression.EXPRESSION_KEY in request["response_schema"]["properties"]["scores"]["required"]
    assert set(request["response_schema"]["properties"]["scores"]["properties"]) == set(expression.DIMENSIONS)
    assert "STRICT SCORE V" not in client.calls[0][0]
    assert client.calls[0][1] == image.as_data_url()


@pytest.mark.parametrize("value", [0, 1, 2, 3, 4])
def test_model_expression_values_affect_ranking_without_automatic_strict_support(value):
    context, candidate, payload, image = payload_for(score=value,
        expressed="not_expressed" if value == 0 else "expressed" if value == 4 else "partially_expressed")
    result, _ = judge(payload)
    assert result.score.details["fact_expression_resolution"]["model_score"] == value
    assert "strict_fact_verification" not in result.score.details
    assert result.score.normalized_score == pytest.approx(min(value / 4, .75))
    assert result.score.details["rubric_aggregation"]["semantic_mean"] == .75


@pytest.mark.parametrize("values,expected", [
    ((4, 4, 1, 1), .5),  # High X removes its cap; it does not raise the E/C/U mean.
    ((4, 2, 4, 4), .5),
    ((1, 4, 4, 4), .25),
    ((4, 0, 4, 4), 0.),
])
def test_original_mean_and_replacement_X_cap_control_the_fused_result(values, expected):
    entity, factual, coverage, usability = values
    _, _, payload, _ = payload_for(score=factual,
        expressed="not_expressed" if factual == 0 else "expressed" if factual == 4 else "partially_expressed")
    for key, value in zip(expression.DIMENSIONS, values):
        payload["scores"][key]["score"] = value
    result, _ = judge(payload)
    aggregation = result.score.details["rubric_aggregation"]
    assert aggregation["semantic_mean"] == pytest.approx((entity + coverage + usability) / 12)
    assert tuple(aggregation["dimensions"]) == expression.MEAN_DIMENSIONS
    assert tuple(aggregation["scored_dimensions"]) == expression.DIMENSIONS
    assert result.score.normalized_score == pytest.approx(expected)
    item = {"hard_gate": {"decision": "pass"}, "ranking_reason": "",
            "model_scores": {"clip": 1., "blip_itm": 1., "gpt4omini_judge": result.score.normalized_score},
            "judge_rubrics": result.score.details}
    object.__new__(ModelFusionRankingEngine)._finalize_single_item("image", item)
    assert item["final_score"] == pytest.approx(min(.5 + .5 * expected, entity / 4, factual / 4))


def test_expression_cap_applies_to_judge_and_fused_candidate_without_V():
    context, candidate, payload, image = payload_for("contradicted", 1, 1, "conflicting")
    # A supported fragment and another contradiction are both represented in X;
    # X itself caps both Judge and fused scores, with no separate V number.
    target = deepcopy(candidate["verification_targets"][0]); target.update(check_id="detail", fact_id="rf:2")
    candidate["verification_targets"].append(target)
    check = deepcopy(payload["observation"]["fact_checks"][0]); check.update(check_id="detail", status="supported")
    payload["observation"]["fact_checks"].append(check)
    row = deepcopy(payload["fact_expression_checks"][0]); row.update(check_id="detail", status="expressed")
    payload["fact_expression_checks"].append(row)
    result, _ = judge(payload, candidate=candidate)
    assert result.score.normalized_score == pytest.approx(.25)
    assert result.score.details["fact_expression_resolution"]["confirmed_conflict"] is True
    assert set(result.score.details["rubric_aggregation"]["caps"]) == {"entity_semantics", expression.EXPRESSION_KEY}
    item = {"hard_gate": {"decision": "pass"}, "ranking_reason": "",
            "model_scores": {"clip": 1., "blip_itm": 1., "gpt4omini_judge": result.score.normalized_score},
            "judge_rubrics": result.score.details}
    object.__new__(ModelFusionRankingEngine)._finalize_single_item("image", item)
    assert item["final_score"] == pytest.approx(.25)
    assert "replace" in {op["action"] for op in repair_operations(result.observation)}


def test_partly_wrong_compound_can_score_expression_without_inventing_support():
    _, _, payload, _ = payload_for("contradicted", 2, 2, "conflicting")
    result, _ = judge(payload)
    assert result.score.details["rubric_scores"][expression.EXPRESSION_KEY]["score"] == 2
    assert result.observation["fact_checks"][0]["status"] == "contradicted"
    assert result.score.normalized_score == pytest.approx(.5)


def test_zero_expression_does_not_mean_a_confirmed_conflict_or_auto_repair():
    _, _, payload, _ = payload_for(score=0, expressed="background_only")
    result, _ = judge(payload)
    assert result.score.details["fact_expression_resolution"]["confirmed_conflict"] is False
    assert "strict_fact_verification" not in result.score.details
    assert repair_operations(result.observation) == []
    assert result.score.normalized_score == 0
    assert result.gate.decision == "pass"


def test_supported_check_does_not_force_expression_to_four():
    _, _, payload, _ = payload_for("supported", 4, 2, "partially_expressed")
    result, _ = judge(payload)
    assert result.score.details["rubric_scores"][expression.EXPRESSION_KEY]["score"] == 2
    assert result.score.normalized_score == pytest.approx(.5)


def test_removed_verification_score_is_rejected_instead_of_silently_ignored():
    _, candidate, payload, _ = payload_for()
    _, _, legacy, _ = sample("unverifiable", None)
    payload["scores"]["verified_fact_consistency"] = legacy["scores"]["verified_fact_consistency"]
    with pytest.raises(strict.ImageJudgmentValidationError):
        expression.normalize(payload, candidate["verification_targets"])


def test_expression_path_never_calls_the_legacy_verification_score_normalizer(monkeypatch):
    def unexpected_verification_score(*args, **kwargs):
        pytest.fail("The X-only path must not synthesize or validate V")
    monkeypatch.setattr(strict, "normalize", unexpected_verification_score)
    _, _, payload, _ = payload_for()
    result, _ = judge(payload)
    assert result.score.details["rubric_scores"][expression.EXPRESSION_KEY]["score"] == 2


@pytest.mark.parametrize("kind", ["fact", "additional", "unresolved_repair"])
def test_confirmed_conflicts_still_forbid_perfect_expression(kind):
    _, candidate, payload, _ = payload_for("supported", 4, 4, "expressed")
    repair_targets = []
    if kind == "fact":
        payload["observation"]["fact_checks"][0]["status"] = "contradicted"
        payload["observation"]["fact_checks"][0]["context_refs"] = ["fact:1"]
        payload["fact_expression_checks"][0]["status"] = "conflicting"
    elif kind == "additional":
        payload["observation"]["unsupported_claims"] = [{"claim": "A conflicting extra color claim.",
            "evidence_refs": ["v1"], "context_refs": ["fact:1"], "confidence": .95,
            "reason": "The visible assertion conflicts with the supplied color evidence."}]
    else:
        repair_targets = [{"issue_id": "old:1", "claim": "A blue facade.", "evidence_refs": ["fact:1"]}]
        payload["observation"]["repair_checks"] = [{"issue_id": "old:1", "status": "unresolved",
            "observed": "The wrong facade color remains.", "evidence_refs": ["v1"], "confidence": .95,
            "reason": "The old confirmed contradiction remains visible."}]
    with pytest.raises(strict.ImageJudgmentValidationError, match="no confirmed conflict"):
        expression.normalize(payload, candidate["verification_targets"], repair_targets)
    payload["scores"][expression.EXPRESSION_KEY]["score"] = 2
    normalized, trace, targets = expression.normalize(payload, candidate["verification_targets"], repair_targets)
    details = expression.parse_payload(normalized)
    assert trace["fact_expression_resolution"]["confirmed_conflict"] is True
    assert details["rubric_aggregation"]["normalized_score"] == pytest.approx(.5)


@pytest.mark.parametrize("entity_score", [0, 1])
def test_entity_gate_and_cap_remain(entity_score):
    _, _, payload, _ = payload_for(score=3)
    payload["scores"]["entity_semantics"]["score"] = entity_score
    result, _ = judge(payload)
    assert result.score.normalized_score <= entity_score / 4
    assert result.gate.decision == ("reject" if entity_score == 0 else "pass")


def test_no_fact_targets_scores_zero_expression_without_fabricating_checks():
    _, candidate, payload, _ = payload_for(score=0, expressed="not_expressed")
    candidate["verification_targets"] = []
    payload["observation"]["fact_checks"] = []
    payload["fact_expression_checks"] = []
    result, _ = judge(payload, candidate=candidate)
    assert result.score.details["rubric_scores"][expression.EXPRESSION_KEY]["score"] == 0
    assert result.observation["fact_checks"] == []
    assert "verified_fact_consistency" not in result.score.details["rubric_scores"]


@pytest.mark.parametrize("problem", ["null", "no_positive_expression", "unrelated_pixels", "borrowed_source", "unknown_check", "hidden_conflict", "identity_only_full_score"])
def test_invalid_expression_requires_model_correction(problem):
    _, candidate, payload, _ = payload_for()
    if problem == "null":
        payload["scores"][expression.EXPRESSION_KEY]["score"] = None
    elif problem == "no_positive_expression":
        payload["fact_expression_checks"][0]["status"] = "background_only"
    elif problem == "unrelated_pixels":
        payload["visual_observations"].append({"id": "v2", "description": "The image has sharp edges."})
        payload["scores"][expression.EXPRESSION_KEY]["evidence_refs"] = ["v2"]
    elif problem == "borrowed_source":
        payload["fact_expression_checks"][0]["context_refs"] = ["other:fact"]
    elif problem == "unknown_check":
        payload["fact_expression_checks"][0]["check_id"] = "invented"
    elif problem == "hidden_conflict":
        _, candidate, payload, _ = payload_for("contradicted", 1, 1, "partially_expressed")
    else:
        candidate["verification_targets"][0]["fact_id"] = None
        payload["scores"][expression.EXPRESSION_KEY]["score"] = 3
    with pytest.raises(strict.ImageJudgmentValidationError):
        expression.normalize(payload, candidate["verification_targets"])


def test_corrective_request_keeps_image_and_does_not_fill_score():
    context, candidate, fixed, image = payload_for()
    invalid = deepcopy(fixed); invalid["scores"][expression.EXPRESSION_KEY]["score"] = None
    client = Client(invalid, fixed)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True, use_image_fact_expression=True).judge_image(
        context, candidate, image_input=image)
    assert len(client.calls) == 2
    assert all(call[1] == image.as_data_url() for call in client.calls)
    assert "Give numeric fact_expression_consistency" in client.calls[1][0]
    assert result.score.details["fact_expression_resolution"]["model_score"] == 2


def test_unavailable_pixels_still_fail_and_are_never_filled():
    context, candidate, payload, image = payload_for(score=None, expressed="not_expressed")
    payload["assessment_status"] = "unavailable"
    payload["visual_observations"] = []
    for item in payload["scores"].values():
        item.update(score=None, evidence_refs=[])
    with pytest.raises(strict.ImageAssessmentUnavailable):
        expression.normalize(payload, candidate["verification_targets"])


def test_trace_survives_real_engine_and_compact_writer():
    from test_judge_rubrics import fixture, setup, png
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.stages.plan_context import ranking_knowledge
    from mmkgc.ranking.profiles import Stage4Profile, LocalScorerConfig, GPT4OMiniJudgeConfig
    from pathlib import Path
    from test_image_judge_observations import as_observation_payload
    record, _, knowledge, _, reasoning, _ = setup("image")
    _, candidate, old = fixture("image")
    payload = as_observation_payload(old, candidate["verification_targets"])
    payload["protocol_version"] = expression.PROTOCOL_VERSION
    payload["scores"].pop("verified_fact_consistency")
    payload["scores"][expression.EXPRESSION_KEY] = {
        "score": 3, "reason": "Several factual attributes are visible.", "evidence_refs": ["v1"]}
    payload["fact_expression_checks"] = [{"check_id": t["check_id"], "status": "expressed",
        "evidence_refs": ["v1"], "context_refs": t["evidence_refs"], "reason": "The supplied attribute is visible."}
        for t in candidate["verification_targets"]]
    context = build_ranking_context(record.entity_key, record.label, "image", {},
        ranking_knowledge(knowledge, reasoning), reasoning,
        {"relation_alternation_generation": {"image_candidates": [candidate]}},
        {"image_001": {"image_bytes": png()}})
    off = LocalScorerConfig(False, False, None, None)
    profile = Stage4Profile("test", off, off, off, off, GPT4OMiniJudgeConfig(True, Path("unused"), 30))
    engine = ModelFusionRankingEngine(profile=profile, scorers={
        "gpt4omini_judge": GPT4OMiniRankingJudge(Client(payload), use_rubrics=True, use_image_fact_expression=True)})
    ranked = engine.rank(context)["image_ranking"]["ranked_candidates"][0]
    compact = _compact_stage4_candidate(ranked, rank=1, fallback_modality="image")
    trace = compact["judge_rubrics"]
    assert trace["image_score_semantics"] == expression.SCORE_SEMANTICS
    assert trace["fact_expression_resolution"]["model_score"] == 3
    assert "strict_fact_verification" not in trace
    assert "fact_score_resolution" not in trace
    assert "verified_fact_consistency" not in trace["rubric_scores"]
    assert set(trace["rubric_aggregation"]["caps"]) == {"entity_semantics", expression.EXPRESSION_KEY}
    assert expression.EXPRESSION_KEY in trace["rubric_scores"]
    assert trace["fact_expression_checks"] == payload["fact_expression_checks"]
