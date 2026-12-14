"""Expression improvements remain bounded and cannot certify unknown facts."""
from copy import deepcopy

import pytest

from mmkgc.adapters import GeneratedImageArtifact
from mmkgc.io.writer import _compact_stage3_candidate, _compact_stage4_candidate
from mmkgc.pipeline import MMKGCPipeline, PreparedEntity, _merge_reflection_ranking
from mmkgc.ranking.context import build_ranking_context
from mmkgc.ranking.engine import _plain
from mmkgc.stages.generation import build_stage3_feedback
from mmkgc.stages.image_expression import (
    add_expression_feedback, expression_acceptance, expression_gaps,
    review_expression_candidates,
)
from test_fact_observation import observed_candidate, png, ranked, setup


def candidate_fixture(*, candidate_id="image_001", improved=False, targets=None):
    if targets is None:
        *_, targets = setup()
    candidate = observed_candidate(targets, status="supported", candidate_id=candidate_id)
    candidate["positive_prompt"] = "A tower with a roof clock."
    expressions = []
    for check in candidate["observation"]["fact_checks"]:
        goal = check.get("fact_id") == "rf:0001"
        if goal:
            check.update(status="unverifiable", verification_mode="unverifiable")
        expressions.append({
            "check_id": check["check_id"],
            "status": ("partially_expressed" if improved else "not_expressed") if goal else
                "background_only" if check["status"] == "unverifiable" else "expressed",
            "evidence_refs": ["v1"] if improved or not goal else [],
            "context_refs": check["evidence_refs"],
            "reason": "The source-backed exterior detail is visible." if improved else "The detail is absent.",
        })
    candidate["observation"].update(repair_needed=False, violated_facts=[], missing_facts=[])
    candidate["judge_rubrics"] = {
        "fact_expression_checks": expressions,
        "visual_observations": [{"id": "v1", "description": "A tower with a roof clock and red exterior."}],
        "rubric_scores": {key: {"score": score} for key, score in zip(
            ("entity_semantics", "fact_expression_consistency", "visual_semantic_coverage", "visual_usability"),
            (3, 2 if improved else 1, 3 if improved else 2, 4))},
    }
    candidate["final_score"] = .4 if improved else .25
    return candidate


def expression_plan(candidate):
    target = next(c for c in candidate["observation"]["fact_checks"] if c["fact_id"] == "rf:0001")
    return {"check_id": target["check_id"], "fact_id": target["fact_id"],
            "expected": target["expected"], "evidence_refs": deepcopy(target["evidence_refs"]),
            "source_quote": target["expected"], "visual_detail": "red",
            "visual_edit": "Make the source-backed red exterior clearly visible; retain the roof clock.",
            "reason": "The visible exterior does not show the supplied color.",
            "before_status": "missing", "confidence": .95}


def expression_review(candidate):
    return {"check": {"check_id": candidate["expression_target"]["check_id"], "status": "expressed",
                      "observed": "A red exterior is clearly visible.", "evidence": ["pixel: red exterior"],
                      "confidence": .95, "reason": "The concrete visual goal is now expressed."},
            "model_name": "test-judge"}


def revision_fixture():
    original = candidate_fixture()
    revised = candidate_fixture(candidate_id="image_safe_001", improved=True)
    revised.update(source_candidate_id=original["candidate_id"], reflection_kind="expression",
                   expression_target=expression_plan(original))
    revised["expression_review"] = expression_review(revised)
    return original, revised


def base_feedback(candidate):
    generation = {"image_candidates": [deepcopy(candidate)]}
    return generation, build_stage3_feedback(ranked(candidate), attempt=1, generation=generation)


def test_selected_candidate_gets_one_target_and_inputs_remain_unchanged():
    selected = candidate_fixture()
    other = candidate_fixture(candidate_id="image_002")
    ranking = ranked(selected)
    ranking["image_ranking"]["ranked_candidates"].append(other)
    generation, feedback = base_feedback(selected)
    generation["image_candidates"].append(deepcopy(other))
    snapshot = deepcopy((ranking, generation, feedback))
    seen = []

    def planner(candidate):
        seen.append(candidate["candidate_id"])
        return {"plan": expression_plan(candidate), "model_name": "test-judge"}

    result, calls = add_expression_feedback(ranking, generation, feedback, planner)
    assert seen == [selected["candidate_id"]]
    assert len(result["candidate_feedback"]) == 1
    assert len(result["candidate_feedback"][0]["operations"]) == 1
    assert result["candidate_feedback"][0]["reflection_kind"] == "expression"
    assert result["repair_needed"]
    assert calls[0]["kind"] == "image_expression_plan"
    assert (ranking, generation, feedback) == snapshot


@pytest.mark.parametrize("gap", ["background_only", "identity_only", "no_source"])
def test_non_actionable_gaps_abstain_without_requesting_a_plan(gap):
    candidate = candidate_fixture()
    goal = next(c for c in candidate["judge_rubrics"]["fact_expression_checks"] if c["check_id"].endswith("0001"))
    if gap == "background_only":
        goal["status"] = "background_only"
    elif gap == "identity_only":
        goal["status"] = "expressed"
        candidate["judge_rubrics"]["fact_expression_checks"][0]["status"] = "not_expressed"
    else:
        candidate["observation"]["fact_checks"][1]["evidence_refs"] = []
    generation, feedback = base_feedback(candidate)

    def unexpected(_candidate):
        pytest.fail("No drawable grounded gap exists, so no plan should be requested.")

    result, calls = add_expression_feedback(ranked(candidate), generation, feedback, unexpected)
    assert expression_gaps(candidate) == []
    assert not result["repair_needed"]
    assert calls == []
    assert result["expression_enhancement"]["skip_reason"] == "no_source_backed_expression_gap"


@pytest.mark.parametrize("reason", ["strict_task", "skipped_strict_task", "repeat_round", "prior_revision", "rejected"])
def test_strict_repairs_precede_expression_and_generation_is_bounded(reason):
    candidate = candidate_fixture()
    generation, feedback = base_feedback(candidate)
    if reason == "strict_task":
        feedback["candidate_feedback"] = [{"modality": "image", "candidate_id": "image_001"}]
    elif reason == "skipped_strict_task":
        feedback["skipped_repairs"] = [{"candidate_id": "image_001"}]
    elif reason == "repeat_round":
        feedback["attempt"] = 2
    elif reason == "prior_revision":
        candidate["source_candidate_id"] = "earlier_candidate"
    else:
        candidate["hard_gate"]["decision"] = "reject"

    def unexpected(_candidate):
        pytest.fail("This candidate must not consume an expression planning request.")

    result, calls = add_expression_feedback(ranked(candidate), generation, feedback, unexpected)
    assert result["expression_enhancement"]["status"] == "skipped"
    assert calls == []


@pytest.mark.parametrize("invalid", ["unknown_target", "wrong_source", "changed_fact", "low_confidence", "no_detail"])
def test_invalid_expression_plan_cannot_start_generation(invalid):
    candidate = candidate_fixture()
    generation, feedback = base_feedback(candidate)
    plan = expression_plan(candidate)
    if invalid == "unknown_target":
        plan["check_id"] = "invented"
    elif invalid == "wrong_source":
        plan["evidence_refs"] = ["another-source"]
    elif invalid == "changed_fact":
        plan["expected"] = "The tower is green."
    elif invalid == "low_confidence":
        plan["confidence"] = .79
    else:
        plan["visual_detail"] = ""
    result, calls = add_expression_feedback(ranked(candidate), generation, feedback, lambda _: {"plan": plan})
    assert not result["repair_needed"]
    assert calls[0]["status"] == ("observed" if invalid == "low_confidence" else "failed")
    assert result["expression_enhancement"]["skip_reason"] == (
        "uncertain_plan" if invalid == "low_confidence" else "expression_plan_failed")


@pytest.mark.parametrize("prior_marker", ["source_candidate_id", "reflection_kind"])
def test_resume_cannot_add_another_image_when_the_original_remains_selected(prior_marker):
    candidate = candidate_fixture()
    generation, feedback = base_feedback(candidate)
    previous = candidate_fixture(candidate_id="image_safe_001")
    previous[prior_marker] = "image_001" if prior_marker == "source_candidate_id" else "expression"
    generation["image_candidates"].append(previous)
    ranking = ranked(candidate)
    assert ranking["image_ranking"]["best_candidate_id"] == "image_001"

    def unexpected(_candidate):
        pytest.fail("A prior generated revision has already consumed the entity's single-image budget.")

    result, calls = add_expression_feedback(ranking, generation, feedback, unexpected)
    assert not result["repair_needed"]
    assert result["expression_enhancement"]["skip_reason"] == "expression_budget_exhausted"
    assert calls == []


def test_planner_failure_or_abstention_preserves_the_original_and_skip_reason():
    candidate = candidate_fixture()
    generation, feedback = base_feedback(candidate)
    snapshot = deepcopy((candidate, generation, feedback))

    def unavailable(_candidate):
        raise TimeoutError("planner unavailable")

    failed, calls = add_expression_feedback(ranked(candidate), generation, feedback, unavailable)
    assert not failed["repair_needed"]
    assert failed["expression_enhancement"]["skip_reason"] == "expression_plan_failed"
    assert calls[0]["status"] == "failed"
    skipped, calls = add_expression_feedback(ranked(candidate), generation, feedback,
        lambda _: {"plan": None, "skip_reason": "no_source_visual_detail"})
    assert skipped["expression_enhancement"]["skip_reason"] == "no_source_visual_detail"
    assert calls[0]["status"] == "observed"
    assert (candidate, generation, feedback) == snapshot


def test_visual_improvement_can_be_accepted_with_strict_fact_still_unverifiable():
    original, revised = revision_fixture()
    assert original["observation"]["fact_checks"][1]["status"] == "unverifiable"
    assert revised["observation"]["fact_checks"][1]["status"] == "unverifiable"
    result = expression_acceptance(original, revised)
    assert result["eligible"]
    assert result["outcomes"][0]["status"] == "improved"
    assert result["outcomes"][0]["before_status"] == "missing"
    assert result["outcomes"][0]["after_status"] == "expressed"
    merged = _merge_reflection_ranking(ranked(original), ranked(revised))
    assert merged["image_ranking"]["best_candidate_id"] == "image_safe_001"
    assert revised["expression_eligible"] is True
    assert "repair_outcomes" not in revised and "repair_eligible" not in revised


@pytest.mark.parametrize("change", ["uncertain", "missing", "low_confidence", "no_pixels", "wrong_target"])
def test_higher_quality_without_confirmed_target_improvement_retains_original(change):
    original, revised = revision_fixture()
    revised["final_score"] = .99
    check = revised["expression_review"]["check"]
    if change in {"uncertain", "missing"}:
        check["status"] = change
    elif change == "low_confidence":
        check["confidence"] = .79
    elif change == "no_pixels":
        check["evidence"] = ["prompt: make the exterior red"]
    else:
        check["check_id"] = "another-target"
    result = expression_acceptance(original, revised)
    assert not result["eligible"]
    merged = _merge_reflection_ranking(ranked(original), ranked(revised))
    assert merged["image_ranking"]["best_candidate_id"] == "image_001"
    assert revised["expression_eligible"] is False


@pytest.mark.parametrize("change", ["source", "claim", "confirmed_conflict", "verified_loss", "expressed_loss",
                                    "missing_checks", "missing_evidence", "unknown_evidence"])
def test_new_visual_content_cannot_change_sources_or_lose_existing_content(change):
    original, revised = revision_fixture()
    facts = revised["observation"]["fact_checks"]
    expressions = revised["judge_rubrics"]["fact_expression_checks"]
    if change == "source":
        facts[2]["evidence_refs"] = ["wrong-source"]
    elif change == "claim":
        facts[2]["expected"] = "a changed roof feature"
    elif change == "confirmed_conflict":
        facts[1].update(status="contradicted", verification_mode="direct", confidence=.95)
    elif change == "verified_loss":
        facts[2].update(status="unverifiable", verification_mode="unverifiable")
    elif change == "expressed_loss":
        expressions[2]["status"] = "not_expressed"
    elif change == "missing_checks":
        expressions.pop()
    elif change == "missing_evidence":
        expressions[1]["evidence_refs"] = []
    else:
        expressions[1]["evidence_refs"] = ["invented-observation"]
    result = expression_acceptance(original, revised)
    assert not result["eligible"]


@pytest.mark.parametrize("dimension", ["entity_semantics", "fact_expression_consistency",
                                       "visual_semantic_coverage", "visual_usability"])
def test_target_improvement_cannot_hide_global_quality_regression(dimension):
    original, revised = revision_fixture()
    revised["judge_rubrics"]["rubric_scores"][dimension]["score"] = 0
    assert not expression_acceptance(original, revised)["eligible"]


@pytest.mark.parametrize("field,old,new", [
    ("assertion_scope", "entity", "supplied_image"),
    ("observation_scope", {"kind": "supplied_image", "image_refs": ["image:1"]},
                          {"kind": "supplied_image", "image_refs": ["image:2"]}),
    ("image_observation", {"image_ref": "image:1", "subject": "tower"},
                          {"image_ref": "image:1", "subject": "neighbor"}),
])
def test_visual_improvement_cannot_change_assertion_or_image_scope(field, old, new):
    original, revised = revision_fixture()
    original["observation"]["fact_checks"][1][field] = old
    revised["observation"]["fact_checks"][1][field] = new
    result = expression_acceptance(original, revised)
    assert not result["eligible"]
    assert result["skip_reason"] == "fact_targets_changed"


def test_stage3_persists_expression_target_for_saved_run_audits():
    _, revised = revision_fixture()
    compact, _ = _compact_stage3_candidate(revised)
    assert compact["reflection_kind"] == "expression"
    assert compact["expression_target"] == revised["expression_target"]
    revised["expression_target"]["visual_edit"] = "changed after exporting"
    assert compact["expression_target"]["visual_edit"] != revised["expression_target"]["visual_edit"]


@pytest.mark.parametrize("invalid", ["private_field", "empty_refs", "nan_confidence", "bad_baseline"])
def test_ranking_context_rejects_malformed_expression_plan_before_transport(invalid):
    _, _, knowledge, _, reasoning, _ = setup()
    _, revised = revision_fixture()
    plan = revised["expression_target"]
    if invalid == "private_field":
        plan["ground_truth"] = "PRIVATE_TARGET"
    elif invalid == "empty_refs":
        plan["evidence_refs"] = []
    elif invalid == "nan_confidence":
        plan["confidence"] = float("nan")
    else:
        plan["before_status"] = "already_expressed"
    with pytest.raises(ValueError):
        build_ranking_context("Q1", "Example Tower", "image", {}, knowledge, reasoning,
            {"relation_alternation_generation": {"image_candidates": [revised]}}, {})


def test_result_review_is_once_per_candidate_and_failure_keeps_original():
    original, revised = revision_fixture()
    revised.pop("expression_review")
    ranking = ranked(revised)
    ranking["image_ranking"]["rejected_candidates"] = [revised]
    seen = []

    def unavailable(candidate):
        seen.append(candidate["candidate_id"])
        raise TimeoutError("result judge unavailable")

    calls = review_expression_candidates(ranking, unavailable)
    assert seen == ["image_safe_001"]
    assert len(calls) == 1 and calls[0]["status"] == "failed"
    merged = _merge_reflection_ranking(ranked(original), ranking)
    assert merged["image_ranking"]["best_candidate_id"] == "image_001"
    assert revised["expression_review"]["skip_reason"] == "expression_review_failed"


@pytest.mark.parametrize("review_failed", [False, True])
def test_pipeline_generates_only_one_expression_candidate_and_retains_audit(review_failed):
    record, coarse, knowledge, selection, reasoning, _ = setup()

    class Prompt:
        def __init__(self):
            self.calls = []

        def generate_with_context(self, *_args, context):
            self.calls.append(deepcopy(context))
            return {"positive_prompt": "A tower with a red exterior and a roof clock.",
                    "used_text_cues": [], "omitted_risky_details": []}

    class Images:
        def __init__(self):
            self.ids = []

        def generate(self, entity_key, candidate_id, prompt, negative_prompt):
            self.ids.append(candidate_id)
            return GeneratedImageArtifact(entity_key, candidate_id, f"generated_images/{candidate_id}.png",
                f"generated_images/{candidate_id}.json", png(), {"width": 8, "height": 8}, {})

    class Ranker:
        def __init__(self):
            self.rank_calls = self.plan_calls = self.result_calls = 0

        def rank(self, context):
            self.rank_calls += 1
            candidates = []
            for frozen in context.image_candidates:
                candidate = _plain(frozen)
                evaluated = candidate_fixture(candidate_id=candidate["candidate_id"],
                    targets=candidate["verification_targets"], improved=self.rank_calls == 2)
                evaluated = {**candidate, **evaluated}
                candidates.append(evaluated)
            return {"ranking_status": "completed", "image_ranking": {
                "ranked_candidates": candidates, "best_candidate_id": candidates[0]["candidate_id"],
                "rejected_candidates": []}}

        def review_image_expression(self, context, candidate):
            self.plan_calls += 1
            assert context.generated_image_inputs[candidate["candidate_id"]]
            return {"plan": expression_plan(candidate), "model_name": "test-judge"}

        def review_image_expression_result(self, context, candidate):
            self.result_calls += 1
            assert context.generated_image_inputs[candidate["candidate_id"]]
            if review_failed:
                raise TimeoutError("expression result unavailable")
            return expression_review(candidate)

    prompts, images, ranker = Prompt(), Images(), Ranker()
    pipeline = MMKGCPipeline(candidate_budget=2, ranking_engine=ranker, image_prompt_generator=prompts,
                            image_generator=images)
    result = pipeline.finish(PreparedEntity(record, "image", coarse, knowledge, selection, reasoning, []))
    assert (ranker.rank_calls, ranker.plan_calls, ranker.result_calls) == (2, 1, 1)
    assert images.ids == ["image_001", "image_002", "image_safe_001"]
    assert len(prompts.calls) == 3
    artifact = next(a for a in result["generated_image_artifacts"] if a.candidate_id == "image_safe_001")
    assert artifact.metadata["reflection_kind"] == "expression"
    assert artifact.metadata["expression_target"]["visual_detail"] == "red"
    assert prompts.calls[-1]["regeneration_feedback"]["reflection_kind"] == "expression"
    assert prompts.calls[-1]["regeneration_feedback"]["expression_target"]["visual_detail"] == "red"
    assert result["final"]["best_image_candidate_id"] == ("image_001" if review_failed else "image_safe_001")
    ranking = result["kg_aware_candidate_consistency_ranking"]
    revised = next(c for c in ranking["image_ranking"]["ranked_candidates"] if c["candidate_id"] == "image_safe_001")
    compact = _compact_stage4_candidate(revised, rank=1, fallback_modality="image")
    assert compact["reflection_kind"] == "expression"
    assert compact["expression_eligible"] is (not review_failed)
    assert compact["expression_outcomes"][0]["status"] == ("not_improved" if review_failed else "improved")
    assert len(ranking["stage3_regeneration"]["feedback"]["candidate_feedback"]) == 1
    assert revised["observation"]["fact_checks"][1]["status"] == "unverifiable"


@pytest.mark.parametrize("opaque_transport", [False, True])
def test_engine_expression_reviews_resolve_pixels_and_keep_same_fact_scope(opaque_transport):
    from pathlib import Path
    from mmkgc.ranking.engine import ModelFusionRankingEngine
    from mmkgc.ranking.image_input import ImageInput
    from mmkgc.ranking.profiles import Stage4Profile, LocalScorerConfig, GPT4OMiniJudgeConfig
    from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
    from test_image_expression_review import Client

    _, _, knowledge, _, reasoning, _ = setup()
    original, revised = revision_fixture()
    plan = expression_plan(original)
    client = Client({"plan": plan, "skip_reason": ""}, {"check": expression_review(revised)["check"]})
    off = LocalScorerConfig(False, False, None, None)
    engine = ModelFusionRankingEngine(
        profile=Stage4Profile("expression", off, off, off, off, GPT4OMiniJudgeConfig(True, Path("unused"), 30)),
        scorers={"gpt4omini_judge": GPT4OMiniRankingJudge(client, use_rubrics=True)})

    for candidate, method in ((original, engine.review_image_expression),
                              (revised, engine.review_image_expression_result)):
        pixels = ImageInput.from_bytes(entity_key="Q1", candidate_id=candidate["candidate_id"], image_bytes=png())
        value = {"image_bytes": png()} if opaque_transport else pixels
        context = build_ranking_context("Q1", "Example Tower", "image", {}, knowledge, reasoning,
            {"relation_alternation_generation": {"image_candidates": [candidate]}}, {candidate["candidate_id"]: value})
        result = method(context, candidate)
        assert result.get("plan", {}).get("check_id", result.get("check", {}).get("check_id")) == plan["check_id"]
        assert client.calls[-1][1] == pixels.as_data_url()
