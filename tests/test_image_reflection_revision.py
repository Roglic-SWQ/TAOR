"""Regressions for dropped goals, local image preservation and noisy independent judges."""
from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalImagePromptGenerator
from mmkgc.adapters.sdxl import SDXLConfig, SDXLImageGenerator
from mmkgc.image_edit_contract import expression_prompt_contract, validate_expression_prompt
from mmkgc.observation import repair_is_eligible, repair_outcomes
from mmkgc.ranking.image_expression_review import validate_edit_region
from mmkgc.ranking.image_reflection_review import (
    VERSION, DIMENSIONS, goals_for, preservation_for, review_image_reflection,
)
from mmkgc.ranking.image_input import ImageInput
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge, GPT4OMiniJudgeParseError
from mmkgc.stages.image_expression import expression_acceptance, review_image_reflection_candidates
from test_image_expression_reflection import revision_fixture
from test_image_expression_review import Client, fixture
from test_fact_observation import png, ranked


def feedback(detail="1932", edit='Add a clearly readable "1932" publication-year line.'):
    return {"reflection_kind": "expression", "expression_target": {
        "check_id": "year", "visual_detail": detail, "visual_edit": edit,
        "source_quote": f"The publication year is {detail}."}, "preserve": ["existing title"]}


@pytest.mark.parametrize("prompt", [
    "An old book title page with a clear title.",
    "A book published in 1932, natural lighting.",
    "A clearly legible title page of a book published in 1932.",
])
def test_year_goal_cannot_be_omitted_or_reduced_to_background_metadata(prompt):
    with pytest.raises(ValueError, match="expression"):
        validate_expression_prompt(prompt, feedback())


def test_exact_printed_wording_passes_and_source_cannot_be_changed():
    audit = validate_expression_prompt('A title page with a readable printed year "1932" beneath the title.', feedback())
    assert audit["status"] == "passed"
    assert audit["required_details"] == ["1932"]
    bad = feedback();bad["expression_target"]["source_quote"] = "Published in 1933."
    with pytest.raises(ValueError, match="source-bound"):
        expression_prompt_contract(bad)


def test_image_encoder_budget_rejects_a_goal_that_would_be_silently_truncated(monkeypatch):
    import mmkgc.image_edit_contract as contract
    class Tokenizer:
        model_max_length = 77
        def encode(self, prompt, **_):return list(range(91 if "verbose" in prompt else 35))
    monkeypatch.setattr(contract, "_image_tokenizer", lambda _: Tokenizer())
    with pytest.raises(ValueError, match="SDXL tokenizer limit 77"):
        contract.validate_image_token_budget('A verbose long biography followed by "1932".', ["test-tokenizer"])
    assert contract.validate_image_token_budget('Readable year "1932" on a book page.', ["test-tokenizer"])[0]["token_count"] == 35


def test_qwen_shortens_again_when_the_encoder_would_drop_the_goal(monkeypatch):
    import mmkgc.image_edit_contract as contract
    class Tokenizer:
        model_max_length = 77
        def encode(self, prompt, **_):return list(range(91 if "verbose" in prompt else 35))
    monkeypatch.setattr(contract, "_image_tokenizer", lambda _: Tokenizer())
    generator = QwenLocalImagePromptGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    context = {"fact_format": "grounded_triples_v2", "regeneration_feedback": feedback(),
               "image_prompt_tokenizer_dirs": ["test-tokenizer"]}
    replies = iter(['A verbose book description with readable year "1932".', 'Readable year "1932" below a book title.'])
    requests = []
    def request(prompt, **kwargs):
        requests.append(prompt)
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "positive_prompt": next(replies), "used_text_cues": [], "omitted_risky_details": []})}}]}, 1
    monkeypatch.setattr(generator, "_request_json", request)
    result = generator.generate_with_context("Book", "book", "published in", "", [], context=context)
    assert len(requests) == 2 and "SDXL tokenizer limit 77" in requests[1]
    assert result["image_prompt_token_validation"][0]["token_count"] == 35


def test_qwen_rewrites_dropped_goal_before_returning_a_prompt(monkeypatch):
    generator = QwenLocalImagePromptGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    context = {"fact_format": "grounded_triples_v2", "regeneration_feedback": feedback()}
    replies = iter(["A realistic book cover with natural lighting.",
                    'A book title page with a readable printed year "1932" below the existing title.'])
    requests = []
    def request(prompt, **kwargs):
        requests.append(prompt)
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "positive_prompt": next(replies), "used_text_cues": [], "omitted_risky_details": []})}}]}, 1
    monkeypatch.setattr(generator, "_request_json", request)
    result = generator.generate_with_context("Book", "book", "published in", "", [], context=context)
    assert len(requests) == 2
    assert "expression_prompt_contract" in requests[0] and "1932" in requests[1]
    assert "not to request readable labels" not in requests[0]
    assert result["expression_prompt_validation"]["status"] == "passed"
    call = generator.consume_last_call("book", "image_safe_001")
    assert call["metadata"]["contract_repair_retries"] == 1


def paired_fixture(original=None, revised=None):
    if original is None:
        original, revised = revision_fixture()
    def row():
        return {"evidence_before": ["pixel: The original shows a roof clock, but the red facade is hidden."],
                "evidence_after": ["pixel: The revised shows the same clock and a clear red facade."],
                "confidence": .95, "reason": "Both images were compared using the same visible criteria."}
    payload = {
        "goals": [{**row(), "issue_id": goal["issue_id"], "before_status": "missing", "after_status": "expressed"}
                  for goal in goals_for(original, revised)],
        "preservation_checks": [{**row(), "check_id": target["check_id"], "status": "preserved"}
                                for target in preservation_for(original)],
        "quality_checks": [{**row(), "dimension": dim, "status": "unchanged"} for dim in DIMENSIONS]}
    revised["image_reflection_comparison_required"] = True
    revised["image_reflection_review"] = {"version": VERSION, "source_candidate_id": original["candidate_id"],
        "candidate_id": revised["candidate_id"], "comparison": payload}
    return original, revised, payload


def test_paired_pixels_can_resolve_independent_score_and_expression_jitter_without_promoting_facts():
    original, revised, payload = paired_fixture()
    revised["judge_rubrics"]["rubric_scores"]["visual_usability"]["score"] = 3  # independent score: 4 -> 3
    revised["judge_rubrics"]["fact_expression_checks"][2]["status"] = "background_only"
    before = deepcopy(revised["observation"])
    assert expression_acceptance(original, revised)["eligible"]
    assert revised["observation"] == before
    assert revised["observation"]["fact_checks"][1]["status"] == "unverifiable"


@pytest.mark.parametrize("bad", ["goal_missing", "goal_uncertain", "goal_already_present", "lost", "quality_regressed", "low_confidence", "wrong_candidate", "duplicate", "not_pixels", "changed_source"])
def test_higher_score_cannot_bypass_paired_evidence_and_scope(bad):
    original, revised, payload = paired_fixture()
    revised["final_score"] = .99
    if bad.startswith("goal_"):
        payload["goals"][0]["after_status" if bad != "goal_already_present" else "before_status"] = {
            "goal_missing": "missing", "goal_uncertain": "uncertain", "goal_already_present": "expressed"}[bad]
    elif bad == "lost":payload["preservation_checks"][0]["status"] = "lost"
    elif bad == "quality_regressed":payload["quality_checks"][0]["status"] = "regressed"
    elif bad == "low_confidence":payload["goals"][0]["confidence"] = .5
    elif bad == "wrong_candidate":revised["image_reflection_review"]["source_candidate_id"] = "another-image"
    elif bad == "duplicate":payload["quality_checks"][1] = deepcopy(payload["quality_checks"][0])
    elif bad == "not_pixels":payload["goals"][0]["evidence_after"] = ["prompt: red facade"]
    else:revised["observation"]["fact_checks"][1]["evidence_refs"] = ["another-source"]
    assert not expression_acceptance(original, revised)["eligible"]


def test_failed_pair_review_cannot_fall_back_to_an_independent_approval():
    original, revised, _ = paired_fixture()
    def unavailable(*_):raise TimeoutError("service unavailable")
    calls = review_image_reflection_candidates(ranked(original), ranked(revised), unavailable)
    assert len(calls) == 1 and calls[0]["status"] == "failed"
    assert expression_acceptance(original, revised)["skip_reason"] == "paired_review_unavailable"


def test_pair_review_sends_two_distinct_images_in_order_and_excludes_other_entity_inputs():
    context, source, plan, image = fixture()
    original, revised, payload = paired_fixture()
    context.entity_key = image.entity_key
    first = ImageInput.from_bytes(entity_key=context.entity_key, candidate_id=original["candidate_id"], image_bytes=png())
    second = ImageInput.from_bytes(entity_key=context.entity_key, candidate_id=revised["candidate_id"], image_bytes=png())
    context.generated_image_inputs = {first.candidate_id: first, second.candidate_id: second}
    client = Client(payload)
    result = review_image_reflection(GPT4OMiniRankingJudge(client), context, original, revised)
    assert result["version"] == VERSION
    assert client.calls[0][1] == [first.as_data_url(), second.as_data_url()]
    assert "SAME whole-claim standard" in client.calls[0][0]
    Draft202012Validator.check_schema(client.calls[0][2])


def test_pair_transport_failure_retains_the_original_diagnostic():
    context, _, _, image = fixture()
    original, revised, _ = paired_fixture()
    context.entity_key = image.entity_key
    context.generated_image_inputs = {c["candidate_id"]: ImageInput.from_bytes(
        entity_key=context.entity_key, candidate_id=c["candidate_id"], image_bytes=png()) for c in (original, revised)}
    class Unavailable:
        def complete_multimodal_structured(self, *args):raise TimeoutError("unavailable")
    judge = GPT4OMiniRankingJudge(Unavailable(), max_retries=0)
    with pytest.raises(TimeoutError) as error:
        review_image_reflection(judge, context, original, revised)
    assert error.value.gpt4omini_judge_diagnostic["image_candidate_ids"] == [original["candidate_id"], revised["candidate_id"]]


def test_pair_prefix_repair_explains_the_exact_wire_error():
    context, _, _, image = fixture()
    original, revised, good = paired_fixture()
    context.entity_key = image.entity_key
    context.generated_image_inputs = {c["candidate_id"]: ImageInput.from_bytes(
        entity_key=context.entity_key, candidate_id=c["candidate_id"], image_bytes=png()) for c in (original, revised)}
    bad = deepcopy(good)
    bad["goals"][0]["evidence_after"] = ["The red facade is visible."]
    client = Client(bad, good)
    result = review_image_reflection(GPT4OMiniRankingJudge(client), context, original, revised)
    assert result["contract_repair_retries"] == 1
    assert "literal prefix 'pixel:'" in client.calls[1][0]
    assert client.calls[0][2]["properties"]["goals"]["items"]["properties"]["evidence_after"]["items"]["pattern"].startswith("^pixel:")


def test_optional_edit_region_survives_source_validation_and_ranking_context():
    from mmkgc.ranking.image_expression_review import validate_expression_plan
    from mmkgc.ranking.context import build_ranking_context
    from test_fact_observation import setup
    from test_image_expression_reflection import expression_plan, candidate_fixture
    context, candidate, plan, _ = fixture()
    plan["edit_region"] = [.1, .2, .5, .8]
    assert validate_expression_plan(context, candidate, plan)["edit_region"] == plan["edit_region"]
    _, _, knowledge, _, reasoning, _ = setup()
    candidate = candidate_fixture()
    candidate["expression_target"] = {**expression_plan(candidate), "edit_region": plan["edit_region"]}
    context = build_ranking_context("Q1", "Example Tower", "image", {}, knowledge, reasoning,
        {"relation_alternation_generation": {"image_candidates": [candidate]}}, {})
    assert list(context.image_candidates[0]["expression_target"]["edit_region"]) == plan["edit_region"]


def test_stage4_artifact_keeps_visual_acceptance_distinct_from_strict_fact_outcomes():
    from mmkgc.io.writer import _compact_stage4_candidate
    original, revised, payload = paired_fixture()
    compact = _compact_stage4_candidate(revised, rank=1, fallback_modality="image")
    assert compact["image_reflection_review"]["comparison"] == payload
    assert compact["image_reflection_comparison_required"]


def test_stage3_uses_original_bytes_for_reflection_edits():
    from mmkgc.adapters import GeneratedImageArtifact
    from mmkgc.stages.generation import build_stage3_feedback, safer_relation_alternation_generation
    from test_fact_observation import setup, observed_candidate
    record, _, knowledge, selection, reasoning, targets = setup()
    original = observed_candidate(targets, status="contradicted")
    original["positive_prompt"] = "A red tower with a roof clock."
    feedback = build_stage3_feedback(ranked(original), attempt=1, generation={"image_candidates": [original]})
    feedback["candidate_feedback"][0].update(repair_route="resample", previous_prompt=original["positive_prompt"], previous_candidate=original)
    class EditOnly:
        def edit(self, entity_key, candidate_id, prompt, negative, **kwargs):
            assert kwargs["original_image_bytes"] == png()
            assert kwargs["source_candidate_id"] == original["candidate_id"]
            return GeneratedImageArtifact(entity_key, candidate_id, "generated_images/fixed.png", "generated_images/fixed.json", png(), {}, {})
        def generate(self, *_):pytest.fail("Reflection must use original pixels when edit is supported")
    result = safer_relation_alternation_generation(record, "image", knowledge, reasoning, selection,
        None, None, EditOnly(), 1, failed_ranking=ranked(original), stage3_feedback=feedback,
        source_image_bytes={original["candidate_id"]: png()})
    assert len(result["generated_image_artifacts"]) == 1


def test_visual_error_repair_can_pass_without_certifying_the_full_historical_relation():
    original, revised = revision_fixture()
    revised.pop("reflection_kind");revised.pop("expression_target")
    original["observation"]["modality"] = revised["observation"]["modality"] = "image"
    original["observation"]["fact_checks"][1].update(status="contradicted", verification_mode="direct", confidence=.95,
        observed="Wrong artist name is printed.")
    original, revised, payload = paired_fixture(original, revised)
    payload["goals"][0]["before_status"] = "conflicting"
    # Both images lack the year: the initial 'supported' whole-claim judgment was unjustified.
    revised["observation"]["fact_checks"][0].update(status="unverifiable", verification_mode="unverifiable")
    payload["preservation_checks"][0]["status"] = "prior_judgment_unsupported"
    assert repair_outcomes(original, revised)[0]["status"] == "uncertain"
    assert repair_is_eligible(original, revised)
    assert revised["observation"]["fact_checks"][1]["status"] == "unverifiable"
    payload["goals"][0]["after_status"] = "uncertain"
    assert not repair_is_eligible(original, revised)


def test_region_edit_preserves_every_pixel_outside_the_region_and_uses_original_input(tmp_path):
    original = Image.new("RGB", (16, 16), "red")
    buf = BytesIO();original.save(buf, format="PNG")
    calls = []
    def edit_pipeline(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (16, 16), "blue")])
    generator = SDXLImageGenerator(SDXLConfig(tmp_path, width=16, height=16, device="cpu"),
        pipeline_factory=lambda _: object(), edit_pipeline_factory=lambda _: edit_pipeline)
    result = generator.edit("book", "image_safe_001", "A clear printed year.", "",
        original_image_bytes=buf.getvalue(), source_candidate_id="image_001", edit_region=[.25, .25, .75, .75])
    with Image.open(BytesIO(result.image_bytes)) as image:
        for x in range(16):
            for y in range(16):
                assert image.getpixel((x, y)) == ((0, 0, 255) if 4 <= x < 12 and 4 <= y < 12 else (255, 0, 0))
    assert calls[0]["image"].getpixel((0, 0)) == (255, 0, 0)
    assert result.metadata["outside_edit_region_preserved"]
    assert result.metadata["source_candidate_id"] == "image_001"


@pytest.mark.parametrize("region", [[0, 0, 2, 1], [0, .5, 0, .8], [False, 0, .5, .5], [0, 0, .5], [0, 0, float("nan"), 1]])
def test_invalid_edit_region_cannot_reach_generation(region):
    with pytest.raises(ValueError, match="edit_region"):
        validate_edit_region(region)
