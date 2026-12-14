"""Regression cases for failed scores and unsupported visual judgments."""
from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from mmkgc.ranking import image_judge_contract as contract
from mmkgc.ranking.image_input import ImageInput
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge, GPT4OMiniJudgeParseError
from mmkgc.observation import bind_observation, repair_operations


def sample(status="supported", fact_score=4):
    targets = [{"check_id": "color", "fact_id": "rf:1", "claim": "The facade is red.",
                "requirement": "should_include", "verification_mode": "assess",
                "evidence_refs": ["fact:1"], "subject": "Tower", "relation": "color",
                "object": "red", "direction": "out"}]
    payload = {
        "protocol_version": contract.PROTOCOL_VERSION, "assessment_status": "assessed",
        "assessment_reason": "The attached image is readable.",
        "visual_observations": [{"id": "v1", "description": "A red tower facade is visible in the center."}],
        "observation": {"fact_checks": [{
            "check_id": "color", "verification": {
                "method": "unverifiable" if status == "unverifiable" else "visual_content",
                "required_evidence": "A clear view of the facade's color.",
                "view_sufficient": status not in ("uncertain", "unverifiable"),
                "visibility_reason": "The whole facade is visible." if status not in ("uncertain", "unverifiable")
                                     else "The relevant facade is outside the crop."},
            "status": status, "observed": "A red facade." if status == "supported" else "The facade cannot be checked.",
            "evidence_refs": [] if status == "unverifiable" else ["v1"],
            "context_refs": ["fact:1"] if status == "contradicted" else [],
            "confidence": .95, "reason": "Judged using the supplied color fact and visible region."}],
            "unsupported_claims": []},
        "scores": {name: {"score": fact_score if name == "verified_fact_consistency" else 3,
                         "reason": "Based on the visible facade.", "evidence_refs": ["v1"]}
                   for name in contract.DIMENSIONS},
        "unverified_additions": [], "repair_suggestions": []}
    payload["scores"]["verified_fact_consistency"].update(
        applicability="unassessable" if fact_score is None else "assessable",
        assessed_check_ids=["color"] if fact_score is not None and status in {"supported", "contradicted"} else [],
        evidence_refs=[] if fact_score is None else ["v1"])
    candidate = {"candidate_id": "image_001", "verification_targets": targets}
    context = SimpleNamespace(entity_key="Q1", entity_label="Tower",
                              to_prompt_payload=lambda: {"evidence": "The facade is red."})
    png = BytesIO()
    Image.new("RGB", (32, 32), "red").save(png, format="PNG")
    image = ImageInput.from_bytes(entity_key="Q1", candidate_id="image_001", image_bytes=png.getvalue())
    return context, candidate, payload, image


class Client:
    def __init__(self, *payloads):
        self.payloads = iter(payloads)
        self.calls = []

    def complete_multimodal_structured(self, prompt, image, schema):
        self.calls.append((prompt, image, schema))
        value = next(self.payloads)
        return value if isinstance(value, str) else json.dumps(value)


def run(payloads, *, candidate=None):
    context, default_candidate, _, image = sample()
    client = Client(*payloads)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_image(
        context, candidate or default_candidate, image_input=image)
    return result, client


@pytest.mark.parametrize("status", ["unverifiable", "uncertain", "missing"])
def test_model_null_and_reason_are_preserved_without_code_substitution(status):
    _, _, payload, _ = sample(status, None)
    reason = "This view provides no assessable factual assertion; missing content only affects coverage."
    payload["scores"]["verified_fact_consistency"]["reason"] = reason
    original = deepcopy(payload)
    result, client = run([payload])
    assert len(client.calls) == 1
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] is None
    assert "verified_fact_consistency" not in result.score.details["rubric_aggregation"]["caps"]
    trace = result.score.details["fact_score_resolution"]
    assert trace["owner"] == "model_applicability_and_numeric_score"
    assert trace["applicability"] == "unassessable"
    assert list(trace["assessed_check_ids"]) == []
    assert trace["model_score"] is None
    assert trace["final_score"] is None
    assert trace["model_reason"] == reason
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["reason"] == reason
    assert payload == original
    assert not result.observation["repair_needed"]


@pytest.mark.parametrize("proposal", range(5))
def test_numeric_F_without_assessable_facts_requires_model_correction(proposal):
    _, _, invalid, image = sample("unverifiable", proposal)
    _, _, fixed, _ = sample("unverifiable", None)
    result, client = run([invalid, fixed])
    assert len(client.calls) == 2
    assert "/scores/verified_fact_consistency/applicability" in client.calls[1][0]
    assert "YOU decide F applicability" in client.calls[1][0]
    assert all(call[1] == image.as_data_url() for call in client.calls)
    assert result.score.details["fact_score_resolution"]["model_score"] is None
    assert result.score.details["fact_score_resolution"]["final_score"] is None


@pytest.mark.parametrize("proposal", range(5))
def test_all_applicable_numeric_F_values_are_model_owned(proposal):
    _, _, payload, _ = sample("supported" if proposal == 4 else "contradicted", proposal)
    if proposal < 4:
        payload["visual_observations"][0]["description"] = "The entire facade is blue."
        payload["observation"]["fact_checks"][0]["observed"] = "The entire facade is blue."
    result, _ = run([payload])
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] == proposal
    assert result.score.details["fact_score_resolution"]["model_score"] == proposal
    assert result.score.details["fact_score_resolution"]["assessable"] is True
    assert list(result.score.details["fact_score_resolution"]["assessed_check_ids"]) == ["color"]


def test_code_requests_model_correction_instead_of_automatically_assigning_F4():
    _, _, invalid, _ = sample("supported", 1)
    fixed = deepcopy(invalid)
    fixed["scores"]["verified_fact_consistency"]["score"] = 4
    result, client = run([invalid, fixed])
    assert len(client.calls) == 2
    assert "require the MODEL to give 4" in client.calls[1][0]
    assert result.score.details["validation_attempts"][0]["error"]
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] == 4


def test_applicable_F_null_is_invalid_rather_than_automatically_scored():
    _, candidate, payload, _ = sample()
    payload["scores"]["verified_fact_consistency"]["score"] = None
    with pytest.raises(contract.ImageJudgmentValidationError, match="verified_fact_consistency"):
        contract.normalize(payload, candidate["verification_targets"])


def test_model_cannot_declare_null_while_reporting_a_directly_supported_fact():
    _, candidate, payload, _ = sample("supported", None)
    with pytest.raises(contract.ImageJudgmentValidationError) as exc:
        contract.normalize(payload, candidate["verification_targets"])
    assert any("/applicability" in error for error in exc.value.errors)
    assert any("/assessed_check_ids" in error for error in exc.value.errors)


@pytest.mark.parametrize("ids", [[], ["unknown"], ["color", "color"]])
def test_assessed_check_ids_must_match_the_actual_checks(ids):
    _, candidate, payload, _ = sample()
    payload["scores"]["verified_fact_consistency"]["assessed_check_ids"] = ids
    with pytest.raises(contract.ImageJudgmentValidationError, match="assessed_check_ids"):
        contract.normalize(payload, candidate["verification_targets"])


@pytest.mark.parametrize("applicability,score", [("assessable", None), ("unassessable", 4)])
def test_schema_rejects_applicability_and_score_type_mismatch(applicability, score):
    _, candidate, payload, _ = sample("unverifiable", None)
    payload["scores"]["verified_fact_consistency"].update(applicability=applicability, score=score)
    with pytest.raises(contract.ImageJudgmentValidationError, match="verified_fact_consistency"):
        contract.normalize(payload, candidate["verification_targets"])


def test_no_fact_targets_preserves_model_null_without_inventing_checks():
    _, candidate, payload, _ = sample("unverifiable", None)
    candidate["verification_targets"] = []
    payload["observation"]["fact_checks"] = []
    result, client = run([payload], candidate=candidate)
    assert len(client.calls) == 1
    assert result.observation["fact_checks"] == []
    assert result.score.details["fact_score_resolution"]["final_score"] is None


def test_supported_and_missing_checks_require_ids_and_sufficient_view():
    _, candidate, payload, _ = sample("missing", None)
    payload["observation"]["fact_checks"][0]["verification"]["view_sufficient"] = False
    with pytest.raises(contract.ImageJudgmentValidationError, match="sufficient visibility"):
        contract.normalize(payload, candidate["verification_targets"])
    # An honest limited-view judgment is valid and creates no factual penalty.
    payload["observation"]["fact_checks"][0]["status"] = "uncertain"
    normalized, trace, _ = contract.normalize(payload, candidate["verification_targets"])
    assert normalized["scores"]["verified_fact_consistency"]["score"] is None
    assert trace["fact_verification"][0]["verification"]["view_sufficient"] is False


def test_complete_view_missing_is_coverage_only_and_cannot_create_F_penalty():
    _, _, payload, _ = sample("missing", None)
    result, _ = run([payload])
    assert result.observation["missing_facts"]
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] is None
    assert repair_operations(result.observation) == []


def test_model_selects_method_even_when_stage1_hinted_unverifiable():
    _, candidate, payload, _ = sample()
    candidate["verification_targets"][0]["verification_mode"] = "unverifiable"
    payload["observation"]["fact_checks"][0]["verification"]["method"] = "visible_text"
    payload["visual_observations"][0]["description"] = 'A sign visibly reads "red facade".'
    result, client = run([payload], candidate=candidate)
    assert result.observation["fact_checks"][0]["verification_mode"] == "direct"
    prompt_input = json.loads(client.calls[0][0].split("INPUT_JSON:\n", 1)[1])
    assert prompt_input["CHECK_TARGETS"][0]["verification_mode"] == "assess"
    assert candidate["verification_targets"][0]["verification_mode"] == "unverifiable"


@pytest.mark.parametrize("problem", ["unknown_reference", "duplicate_observation", "fake_prefix", "context_as_pixels", "prompt_as_pixels", "prompt_as_source"])
def test_invalid_evidence_is_rejected_without_automatic_filling(problem):
    _, candidate, payload, _ = sample()
    if problem == "unknown_reference":
        payload["scores"]["entity_semantics"]["evidence_refs"] = ["v99"]
    elif problem == "duplicate_observation":
        payload["visual_observations"].append(deepcopy(payload["visual_observations"][0]))
    elif problem == "fake_prefix":
        payload["visual_observations"][0]["description"] = "text: copied from input"
    elif problem == "context_as_pixels":
        payload["observation"]["fact_checks"][0]["evidence_refs"] = ["fact:1"]
    elif problem == "prompt_as_pixels":
        payload["observation"]["fact_checks"][0]["evidence_refs"] = ["GENERATION_CONTEXT"]
    else:
        payload["observation"]["fact_checks"][0]["context_refs"] = ["positive_prompt"]
    with pytest.raises(contract.ImageJudgmentValidationError):
        contract.normalize(payload, candidate["verification_targets"])


@pytest.mark.parametrize("prefix", ["prompt:", "positive_prompt:", "negative_prompt:", "generation_context:", "GENERATION_PROMPT:"])
def test_generation_prompt_provenance_cannot_be_encoded_as_a_pixel_observation(prefix):
    _, candidate, payload, _ = sample()
    payload["visual_observations"][0]["description"] = prefix + " a red facade was requested"
    with pytest.raises(contract.ImageJudgmentValidationError, match="actual visible content"):
        contract.normalize(payload, candidate["verification_targets"])


def test_prompt_context_is_separate_and_does_not_make_an_unverifiable_fact_assessable():
    context, candidate, payload, image = sample("unverifiable", None)
    candidate.update(positive_prompt="Tower built in 1847, a red facade.", negative_prompt="blue facade")
    payload["scores"]["verified_fact_consistency"]["evidence_refs"] = []
    before = deepcopy(candidate)
    client = Client(payload)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_image(context, candidate, image_input=image)
    assert len(client.calls) == 1
    request = json.loads(client.calls[0][0].split("INPUT_JSON:\n", 1)[1])
    assert request["GENERATION_CONTEXT"]["positive_prompt"] == candidate["positive_prompt"]
    assert request["GENERATION_CONTEXT"]["negative_prompt"] == "blue facade"
    assert request["GENERATION_CONTEXT"]["role"] == "generation_intent_only"
    assert request["GENERATION_CONTEXT"]["is_factual_evidence"] is False
    assert "1847" not in json.dumps(request["EVIDENCE_BUNDLE"])
    assert "1847" not in json.dumps(result.score.details["visual_observations"])
    assert result.score.details["fact_score_resolution"]["assessable"] is False
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] is None
    assert result.score.details["generation_context"]["available"] is True
    assert result.score.details["generation_context"]["version"] == contract.FACT_CONTEXT_VERSION
    assert candidate == before


def test_visible_conflict_is_not_overridden_by_a_correct_generation_prompt():
    context, candidate, payload, image = sample("contradicted", 1)
    candidate["positive_prompt"] = "Tower with a red facade."
    payload["visual_observations"][0]["description"] = "The entire facade is blue."
    payload["observation"]["fact_checks"][0]["observed"] = "The entire facade is blue."
    client = Client(payload)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_image(context, candidate, image_input=image)
    assert result.score.details["fact_score_resolution"]["model_score"] == 1
    assert result.score.details["fact_score_resolution"]["final_score"] == 1
    assert result.observation["fact_checks"][0]["status"] == "contradicted"
    assert "blue" in result.score.details["rubric_scores"]["verified_fact_consistency"]["evidence"][0]


def test_supported_identity_alone_requires_model_numeric_F_even_when_relations_unverifiable():
    context, candidate, invalid, image = sample("unverifiable", None)
    identity = {"check_id": "constraint:image:identity", "fact_id": None, "claim": "Tower",
                "requirement": "must_include", "verification_mode": "assess",
                "evidence_refs": ["fact:1"]}
    candidate["verification_targets"].insert(0, identity)
    candidate["positive_prompt"] = "The Tower logo."
    invalid["visual_observations"].append({"id": "v2", "description": 'The emblem visibly reads "Tower".'})
    invalid["observation"]["fact_checks"].insert(0, {
        "check_id": identity["check_id"], "verification": {"method": "visible_text",
            "required_evidence": "Visible Tower identity lettering", "view_sufficient": True,
            "visibility_reason": "The identity lettering is legible."},
        "status": "supported", "observed": 'The emblem visibly reads "Tower".',
        "evidence_refs": ["v2"], "context_refs": ["fact:1"], "confidence": .9,
        "reason": "Visible lettering supports the supplied identity."})
    invalid["scores"]["verified_fact_consistency"]["evidence_refs"] = []
    fixed = deepcopy(invalid)
    fixed["scores"]["verified_fact_consistency"].update(score=4, applicability="assessable",
        assessed_check_ids=[identity["check_id"]],
        evidence_refs=["v2"], reason="Directly supported identity and no confirmed conflict.")
    client = Client(invalid, fixed)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_image(context,candidate,image_input=image)
    assert len(client.calls) == 2
    assert result.score.details["fact_score_resolution"]["final_score"] == 4
    assert list(result.score.details["rubric_scores"]["verified_fact_consistency"]["evidence"]) == ['pixel: The emblem visibly reads "Tower".']
    assert result.observation["fact_checks"][1]["status"] == "unverifiable"


@pytest.mark.parametrize("positive", [None, "", "  ", 123])
def test_missing_actual_prompt_does_not_fall_back_to_description_or_filename(positive):
    from mmkgc.ranking.scorers.gpt4omini_judge import build_image_judge_prompt
    context, candidate, _, image = sample()
    candidate.update(positive_prompt=positive, prompt_or_instruction="PRIVATE_INSTRUCTION",
                     generated_content={"type": "image", "value": "EXPECTED_DESCRIPTION", "image_path": "private.png"},
                     metadata={"image_description": "DRAFT_DESCRIPTION"})
    prompt = build_image_judge_prompt(context, candidate, image_input=image, use_rubrics=True)
    request = json.loads(prompt.split("INPUT_JSON:\n", 1)[1])
    assert "GENERATION_CONTEXT" not in request
    assert not any(x in prompt for x in ["PRIVATE_INSTRUCTION", "EXPECTED_DESCRIPTION", "private.png", "DRAFT_DESCRIPTION"])


def test_actual_image_prompt_survives_context_without_entering_KG_or_visual_reference():
    from mmkgc.ranking.context import build_ranking_context, build_visual_constraint_text
    from mmkgc.ranking.scorers.gpt4omini_judge import build_image_judge_prompt
    _, candidate, _, image = sample()
    candidate.update(target_modality="image", positive_prompt="PRIVATE_IMAGE_INTENT with a red facade.",
                     negative_prompt="PRIVATE_EXCLUSION", prompt_or_instruction="PRIVATE_INSTRUCTION",
                     generated_content={"type": "image", "value": "PRIVATE_DRAFT", "image_path": "/private.png"})
    context = build_ranking_context("Q1", "Tower", "image", {}, {}, {},
        {"relation_alternation_generation": {"image_candidates": [candidate]}},
        {"image_001": image})
    actual = context.image_candidates[0]
    assert actual["positive_prompt"] == candidate["positive_prompt"]
    assert actual["negative_prompt"] == candidate["negative_prompt"]
    prompt = build_image_judge_prompt(context, actual, image_input=image, use_rubrics=True)
    request = json.loads(prompt.split("INPUT_JSON:\n", 1)[1])
    assert request["GENERATION_CONTEXT"]["positive_prompt"] == candidate["positive_prompt"]
    assert "PRIVATE_IMAGE_INTENT" not in json.dumps(request["EVIDENCE_BUNDLE"])
    assert "PRIVATE_IMAGE_INTENT" not in build_visual_constraint_text(context, actual)
    assert "PRIVATE_EXCLUSION" not in build_visual_constraint_text(context, actual)
    assert not any(s in prompt for s in ["PRIVATE_DRAFT", "PRIVATE_INSTRUCTION", "/private.png"])


def test_text_candidate_still_excludes_generation_prompt():
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.ranking.scorers.gpt4omini_judge import build_text_judge_prompt
    candidate = {"candidate_id": "text_001", "target_modality": "text",
                 "positive_prompt": "PRIVATE_TEXT_INSTRUCTION", "negative_prompt": "PRIVATE_EXCLUSION",
                 "generated_content": {"type": "text", "value": "A red tower."}}
    context = build_ranking_context("Q1", "Tower", "text", {}, {}, {},
        {"relation_alternation_generation": {"text_candidates": [candidate]}}, {})
    actual = context.text_candidates[0]
    assert "positive_prompt" not in actual
    assert "negative_prompt" not in actual
    prompt = build_text_judge_prompt(context, actual, use_rubrics=True)
    assert "PRIVATE_TEXT_INSTRUCTION" not in prompt
    assert "PRIVATE_EXCLUSION" not in prompt
    assert "GENERATION_CONTEXT" not in prompt


def test_zero_E_requires_evidence_and_all_invalid_dimension_paths_are_reported():
    _, candidate, payload, _ = sample("unverifiable", None)
    for name in ("entity_semantics", "visual_semantic_coverage"):
        payload["scores"][name].update(score=0, evidence_refs=[])
    with pytest.raises(contract.ImageJudgmentValidationError) as exc:
        contract.normalize(payload, candidate["verification_targets"])
    assert any("/scores/entity_semantics" in e for e in exc.value.errors)
    assert any("/scores/visual_semantic_coverage" in e for e in exc.value.errors)


def test_appearance_alone_and_zero_confidence_cannot_confirm_facts():
    _, candidate, payload, _ = sample()
    payload["observation"]["fact_checks"][0]["verification"]["method"] = "appearance_only"
    with pytest.raises(contract.ImageJudgmentValidationError, match="appearance"):
        contract.normalize(payload, candidate["verification_targets"])
    payload["observation"]["fact_checks"][0]["verification"]["method"] = "visual_content"
    payload["observation"]["fact_checks"][0]["confidence"] = 0
    with pytest.raises(contract.ImageJudgmentValidationError, match="zero confidence"):
        contract.normalize(payload, candidate["verification_targets"])


def test_contradiction_requires_source_for_that_check():
    _, candidate, payload, _ = sample("contradicted", 2)
    payload["observation"]["fact_checks"][0]["context_refs"] = []
    with pytest.raises(contract.ImageJudgmentValidationError, match="conflicting fact"):
        contract.normalize(payload, candidate["verification_targets"])


def test_whitespace_only_repeat_is_detected_and_keeps_same_attached_pixels():
    _, _, invalid, image = sample("supported", 1)
    with pytest.raises(GPT4OMiniJudgeParseError) as exc:
        run([json.dumps(invalid), json.dumps(invalid, indent=2)])
    assert exc.value.details["contract_repair_stopped_reason"] == "repeated_invalid_response"
    assert len(exc.value.details["validation_attempts"]) == 2


def test_targeted_correction_can_reobserve_and_change_score_without_new_image():
    _, _, invalid, image = sample("supported", 4)
    invalid["scores"]["entity_semantics"]["evidence_refs"] = []
    fixed = deepcopy(invalid)
    fixed["visual_observations"][0]["description"] = "A generic tower facade is visible, with no identifying text."
    fixed["scores"]["entity_semantics"].update(score=1, evidence_refs=["v1"])
    result, client = run([invalid, fixed])
    assert result.score.details["rubric_scores"]["entity_semantics"]["score"] == 1
    assert all(c[1] == image.as_data_url() for c in client.calls)
    assert "You may revise observations" in client.calls[1][0]
    assert "with the same evidence" not in client.calls[1][0]


def test_model_unavailable_is_distinct_from_identity_mismatch():
    _, _, payload, _ = sample("unverifiable", None)
    payload["assessment_status"] = "unavailable"
    payload["assessment_reason"] = "The image pixels could not be read."
    payload["visual_observations"] = []
    for name in contract.DIMENSIONS:
        payload["scores"][name]["evidence_refs"] = []
        if name != "verified_fact_consistency":
            payload["scores"][name]["score"] = None
    with pytest.raises(GPT4OMiniJudgeParseError) as exc:
        run([payload, payload])
    assert exc.value.details["evaluation_status"] == "judge_unavailable"
    assert exc.value.details["assessment_reason"] == "The image pixels could not be read."


def test_extra_conflict_and_unresolved_repair_both_make_F_applicable():
    _, candidate, payload, _ = sample("unverifiable", 2)
    payload["visual_observations"][0]["description"] = "The facade is blue."
    payload["observation"]["unsupported_claims"] = [{
        "claim": "The facade is blue.", "evidence_refs": ["v1"], "context_refs": ["fact:1"],
        "confidence": .95, "reason": "The visible blue facade conflicts with the supplied red facade."}]
    normalized, trace, _ = contract.normalize(payload, candidate["verification_targets"])
    assert trace["fact_score_resolution"]["final_score"] == 2
    assert "context: fact:1" in normalized["observation"]["unsupported_claims"][0]["evidence"]
    payload["observation"]["unsupported_claims"] = []
    repairs = [{"issue_id": "issue:1", "claim": "The facade is blue.", "evidence_refs": ["fact:1"]}]
    payload["observation"]["repair_checks"] = [{
        "issue_id": "issue:1", "status": "unresolved", "observed": "The facade remains blue.",
        "evidence_refs": ["v1"], "confidence": .95, "reason": "The original conflict is still visible."}]
    normalized, trace, _ = contract.normalize(payload, candidate["verification_targets"], repairs)
    bound = bind_observation(normalized["observation"], candidate["verification_targets"], "image", "image_001", repair_targets=repairs)
    assert trace["fact_score_resolution"]["final_score"] == 2
    assert bound["repair_checks"][0]["status"] == "unresolved"


@pytest.mark.parametrize("source", ["extra_conflict", "unresolved_repair"])
def test_model_null_cannot_hide_a_confirmed_conflict_outside_fact_checks(source):
    _, candidate, payload, _ = sample("unverifiable", None)
    repairs = []
    if source == "extra_conflict":
        payload["observation"]["unsupported_claims"] = [{
            "claim": "The facade is blue.", "evidence_refs": ["v1"], "context_refs": ["fact:1"],
            "confidence": .95, "reason": "The visible facade conflicts with the supplied red facade."}]
    else:
        repairs = [{"issue_id": "issue:1", "claim": "The facade is blue.", "evidence_refs": ["fact:1"]}]
        payload["observation"]["repair_checks"] = [{
            "issue_id": "issue:1", "status": "unresolved", "observed": "The facade remains blue.",
            "evidence_refs": ["v1"], "confidence": .95, "reason": "The original conflict remains."}]
    payload["visual_observations"][0]["description"] = "The facade is blue."
    with pytest.raises(contract.ImageJudgmentValidationError, match="applicability"):
        contract.normalize(payload, candidate["verification_targets"], repairs)
    assert payload["scores"]["verified_fact_consistency"]["score"] is None


def test_F_evidence_must_come_from_assessable_checks_not_image_quality():
    _, candidate, payload, _ = sample()
    payload["visual_observations"].append({"id": "v2", "description": "The background is blurred."})
    payload["scores"]["verified_fact_consistency"]["evidence_refs"] = ["v2"]
    with pytest.raises(contract.ImageJudgmentValidationError, match="unrelated visual quality"):
        contract.normalize(payload, candidate["verification_targets"])


def test_image_judgment_trace_survives_engine_and_output_writer():
    from test_fact_observation import setup, png
    from test_judge_rubrics import fixture, Client as ExistingFixtureClient
    from mmkgc.io.writer import _compact_stage4_candidate
    from mmkgc.ranking.context import build_ranking_context
    from mmkgc.ranking.engine import ModelFusionRankingEngine
    from mmkgc.ranking.profiles import GPT4OMiniJudgeConfig, LocalScorerConfig, Stage4Profile
    from mmkgc.stages.plan_context import ranking_knowledge
    from pathlib import Path

    record, _, knowledge, _, reasoning, _ = setup("image")
    _, candidate, payload = fixture("image")
    candidate["positive_prompt"] = "Actual input: red tower with a roof clock."
    context = build_ranking_context(record.entity_key, record.label, "image", {},
        ranking_knowledge(knowledge, reasoning), reasoning,
        {"relation_alternation_generation": {"image_candidates": [candidate]}},
        {"image_001": {"image_bytes": png()}})
    off = LocalScorerConfig(False, False, None, None)
    profile = Stage4Profile("test", off, off, off, off, GPT4OMiniJudgeConfig(True, Path("unused"), 30))
    engine = ModelFusionRankingEngine(profile=profile, scorers={
        "gpt4omini_judge": GPT4OMiniRankingJudge(ExistingFixtureClient(payload), use_rubrics=True)})
    result = engine.rank(context)
    item = result["image_ranking"]["ranked_candidates"][0]
    compact = _compact_stage4_candidate(item, rank=1, fallback_modality="image")
    trace = compact["judge_rubrics"]
    assert trace["protocol_version"] == contract.PROTOCOL_VERSION
    assert trace["visual_observations"]
    assert trace["fact_verification"][0]["verification"]["required_evidence"]
    assert trace["fact_score_resolution"]["model_score"] == 4
    assert trace["fact_score_resolution"]["final_score"] == 4
    assert trace["fact_score_resolution"]["owner"] == "model_applicability_and_numeric_score"
    assert trace["fact_score_resolution"]["applicability"] == "assessable"
    assert trace["fact_score_resolution"]["assessed_check_ids"]
    assert trace["generation_context"]["positive_prompt"] == candidate["positive_prompt"]
    assert trace["generation_context"]["is_factual_evidence"] is False


def test_request_schema_matches_valid_model_owned_observation_response():
    _, candidate, payload, _ = sample()
    schema = contract.response_schema(candidate["verification_targets"])
    Draft202012Validator.check_schema(schema)
    assert not list(Draft202012Validator(schema).iter_errors(payload))


@pytest.mark.parametrize("status", ["supported", "contradicted", "missing"])
def test_request_schema_prevents_decisive_checks_without_visible_evidence(status):
    _, candidate, payload, _ = sample(status, 2 if status == "contradicted" else 4)
    schema = contract.response_schema(candidate["verification_targets"])
    check = payload["observation"]["fact_checks"][0]
    check["verification"]["view_sufficient"] = False
    assert list(Draft202012Validator(schema).iter_errors(payload))
    check["verification"]["view_sufficient"] = True
    check["evidence_refs"] = []
    assert list(Draft202012Validator(schema).iter_errors(payload))


def test_request_schema_distinguishes_fact_ids_from_supplied_evidence_ids():
    _, candidate, payload, _ = sample("contradicted", 2)
    schema = contract.response_schema(candidate["verification_targets"])
    payload["observation"]["fact_checks"][0]["context_refs"] = ["rf:1"]
    assert list(Draft202012Validator(schema).iter_errors(payload))
    with pytest.raises(contract.ImageJudgmentValidationError, match="context_refs"):
        contract.normalize(payload, candidate["verification_targets"])
    payload["observation"]["fact_checks"][0]["context_refs"] = ["fact:1"]
    assert not list(Draft202012Validator(schema).iter_errors(payload))


def test_unavailable_response_gets_one_reobservation_of_the_same_image():
    _, _, unavailable, image = sample("unverifiable", None)
    unavailable["assessment_status"] = "unavailable"
    unavailable["visual_observations"] = []
    for name, dimension in unavailable["scores"].items():
        dimension["evidence_refs"] = []
        if name != "verified_fact_consistency":
            dimension["score"] = None
    _, _, assessed, _ = sample()
    result, client = run([unavailable, assessed])
    assert len(client.calls) == 2
    assert "IMAGE_REOBSERVATION" in client.calls[1][0]
    assert all(call[1] == image.as_data_url() for call in client.calls)
    assert result.score.details["rubric_scores"]["entity_semantics"]["score"] == 3
    assert result.score.details["validation_attempts"][0]["assessment_status"] == "unavailable"


def as_observation_payload(legacy, targets):
    """Adapt old TEST fixtures to the production wire format, never used at runtime."""
    payload = deepcopy(legacy)
    observations = []
    by_text = {}

    def refs(evidence):
        result = []
        for text in evidence:
            if not text.startswith("pixel:"):
                continue
            description = text[len("pixel:"):].strip()
            if description not in by_text:
                oid = "v" + str(len(observations) + 1)
                observations.append({"id": oid, "description": description})
                by_text[description] = oid
            result.append(by_text[description])
        return result

    trusted = {t["check_id"]: t for t in targets}
    for item in payload["scores"].values():
        item["evidence_refs"] = refs(item.pop("evidence"))
    for check in payload["observation"]["fact_checks"]:
        mode = check.pop("verification_mode")
        check["verification"] = {
            "method": "visual_content" if mode == "direct" else mode,
            "required_evidence": "Visible content supporting this particular supplied assertion.",
            "view_sufficient": mode == "direct", "visibility_reason": "The relevant region is visible."}
        check["evidence_refs"] = refs(check.pop("evidence"))
        check["context_refs"] = trusted[check["check_id"]]["evidence_refs"] if check["status"] == "contradicted" else []
    for claim in payload["observation"]["unsupported_claims"]:
        ev = claim.pop("evidence")
        claim["evidence_refs"] = refs(ev)
        claim["context_refs"] = [x[len("context:"):].strip() for x in ev if x.startswith("context:")]
    for check in payload["observation"].get("repair_checks", []):
        check["evidence_refs"] = refs(check.pop("evidence"))
    for claim in payload["unverified_additions"]:
        claim["evidence_refs"] = refs(claim.pop("evidence"))
    fact_refs = [ref for check in payload["observation"]["fact_checks"]
                 if check["status"] in {"supported", "contradicted"} for ref in check["evidence_refs"]]
    fact_refs += [ref for claim in payload["observation"]["unsupported_claims"] for ref in claim["evidence_refs"]]
    fact_refs += [ref for check in payload["observation"].get("repair_checks", [])
                  if check["status"] == "unresolved" for ref in check["evidence_refs"]]
    if fact_refs:
        payload["scores"]["verified_fact_consistency"]["evidence_refs"] = list(dict.fromkeys(fact_refs))
    fact = payload["scores"]["verified_fact_consistency"]
    fact["applicability"] = "unassessable" if fact["score"] is None else "assessable"
    fact["assessed_check_ids"] = [check["check_id"] for check in payload["observation"]["fact_checks"]
                                  if check["status"] in {"supported", "contradicted"}
                                  and check["verification"]["method"] in {"visual_content", "visible_text"}]
    if fact["score"] is None:
        fact["evidence_refs"] = []
    payload.update(protocol_version=contract.PROTOCOL_VERSION, assessment_status="assessed",
                   assessment_reason="The attached test image is readable.", visual_observations=observations)
    return payload


@pytest.mark.parametrize("sanitize", [False, True])
def test_retired_reference_metadata_does_not_attach_or_read_external_images(tmp_path, sanitize):
    context, candidate, payload, image = sample()
    path = tmp_path / "missing_reference.png"
    candidate["metadata"] = {"image_reference": {"status": "ready", "reference_scope": {
        "borrow": ["red facade"], "ignore": ["tourists"], "uncertain": []},
        "references": [{"entity_key": "Q1", "local_path": str(path),
                        "sha256": "retired-reference-hash"}]}}
    if sanitize:
        from mmkgc.ranking.context import _sanitize_candidate
        candidate = _sanitize_candidate(candidate, "image")
        assert "image_reference" not in candidate.get("metadata", {})
    client = Client(payload)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_image(context, candidate, image_input=image)
    prompt, attachment, _ = client.calls[0]
    request = json.loads(prompt.split("INPUT_JSON:\n", 1)[1])
    assert len(client.calls) == 1
    assert attachment == image.as_data_url()
    assert "REFERENCE_IMAGE" not in request
    assert "REFERENCE_JUDGING_RULES" not in request
    assert "reference_context" not in result.score.details
    assert not path.exists()
