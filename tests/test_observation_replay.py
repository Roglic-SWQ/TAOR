"""Saved-selection replay observes pixels without local scoring or new fusion."""
from copy import deepcopy
from pathlib import Path

import pytest

from mmkgc.ranking.context import build_ranking_context
from mmkgc.ranking.contracts import GateResult, ScoreResult
from mmkgc.ranking.engine import ModelFusionRankingEngine
from mmkgc.ranking.image_input import ImageInput
from mmkgc.ranking.observation_replay import SavedSelectionObservationEngine
from mmkgc.ranking.profiles import Stage4Profile, LocalScorerConfig, GPT4OMiniJudgeConfig
from mmkgc.ranking.scorers.gpt4omini_judge import ImageJudgeResult
from test_fact_observation import png, setup
from test_image_expression_reflection import candidate_fixture


class Judge:
    def __init__(self, reject=None):
        self.calls = []
        self.reject = reject

    def judge_image(self, context, candidate, *, image_input):
        self.calls.append((candidate["candidate_id"], image_input))
        assert image_input.candidate_id == candidate["candidate_id"]
        # A fresh score intentionally opposes the historical selection.
        value = .99 if candidate["candidate_id"] == "image_001" else .01
        return ImageJudgeResult(
            score=ScoreResult(value * 100, value, "scored", "fresh-judge"),
            gate=GateResult("reject" if candidate["candidate_id"] == self.reject else "pass", "fresh-judge"),
            observation={"candidate_id": candidate["candidate_id"], "fact_checks": []})


def fixture(*, reject=None):
    off = LocalScorerConfig(False, False, None, None)
    judge = Judge(reject)
    profile = Stage4Profile("observation", off, off, off, off,
                            GPT4OMiniJudgeConfig(True, Path("unused"), 30))
    base = ModelFusionRankingEngine(profile=profile, scorers={"gpt4omini_judge": judge})
    selections = {"Q1": {"best_candidate_id": "image_002", "scores": {"image_001": .2, "image_002": .3}}}
    return SavedSelectionObservationEngine(base_engine=base, saved_selections=selections), judge, base


def context_for(candidates, *, entity_key="Q1"):
    _, _, knowledge, _, reasoning, _ = setup()
    pixels = {c["candidate_id"]: ImageInput.from_bytes(entity_key=entity_key,
                candidate_id=c["candidate_id"], image_bytes=png()) for c in candidates}
    return build_ranking_context(entity_key, "Example Tower", "image", {}, knowledge, reasoning,
        {"relation_alternation_generation": {"image_candidates": candidates}}, pixels)


def test_fresh_observations_preserve_selection_and_never_run_fusion_or_local_scores(monkeypatch):
    engine, judge, _ = fixture()
    monkeypatch.setattr("mmkgc.ranking.engine.fuse_image_candidate_score",
                        lambda **kwargs: pytest.fail("No new fusion is allowed"))
    candidates = [candidate_fixture(), candidate_fixture(candidate_id="image_002")]
    result = engine.rank(context_for(candidates))
    assert result["image_ranking"]["best_candidate_id"] == "image_002"
    assert set(c for c, _ in judge.calls) == {"image_001", "image_002"}
    items = {c["candidate_id"]: c for c in result["image_ranking"]["ranked_candidates"]}
    assert items["image_001"]["final_score"] == .2
    assert items["image_002"]["final_score"] == .3
    assert items["image_001"]["model_scores"]["gpt4omini_judge"] == .99
    assert "clip" not in items["image_001"]["model_scores"]
    assert "blip_itm" not in items["image_001"]["model_scores"]
    assert items["image_001"]["observation"]["fact_checks"] == []
    assert result["ranking_skipped"] and result["candidate_score_weights"]["image"] == {}
    assert result["score_semantics"] == "prior_selection_score_not_recomputed"


def test_rejected_saved_winner_does_not_select_another_original():
    engine, _, _ = fixture(reject="image_002")
    result = engine.rank(context_for([candidate_fixture(), candidate_fixture(candidate_id="image_002")]))
    assert result["image_ranking"]["best_candidate_id"] is None
    assert result["ranking_status"] == "no_valid_candidate"
    rejected = result["image_ranking"]["rejected_candidates"][0]
    assert rejected["final_score"] == 0 and rejected["prior_selection_score"] == .3


def test_retry_uses_parent_score_and_final_pin_requires_acceptance():
    engine, _, _ = fixture()
    revised = candidate_fixture(candidate_id="image_safe_002")
    revised["source_candidate_id"] = "image_002"
    result = engine.rank(context_for([revised]))
    child = result["image_ranking"]["ranked_candidates"][0]
    assert child["final_score"] == .3
    original = candidate_fixture(candidate_id="image_002")
    result["image_ranking"]["ranked_candidates"].append(original)
    engine.preserve_saved_selection(result, "Q1")
    assert result["image_ranking"]["best_candidate_id"] == "image_002"
    child["expression_eligible"] = True
    engine.preserve_saved_selection(result, "Q1")
    assert result["image_ranking"]["best_candidate_id"] == "image_safe_002"


@pytest.mark.parametrize("case", ["entity", "candidate", "parent"])
def test_missing_saved_binding_fails_before_judge(case):
    engine, judge, _ = fixture()
    candidate = candidate_fixture()
    if case == "candidate":
        candidate["candidate_id"] = "image_003"
    elif case == "parent":
        candidate.update(candidate_id="image_safe_001", source_candidate_id="image_003")
    with pytest.raises(ValueError):
        engine.rank(context_for([candidate], entity_key="unknown" if case == "entity" else "Q1"))
    assert judge.calls == []


def test_local_scorer_profile_cannot_accidentally_enable_scoring():
    from dataclasses import replace
    _, _, base = fixture()
    base.profile = replace(base.profile, clip=LocalScorerConfig(False, True, Path("unused"), "cpu"))
    with pytest.raises(ValueError, match="disabled local scorers"):
        SavedSelectionObservationEngine(base_engine=base, saved_selections={})


def test_selection_input_is_copied_and_bad_scores_rejected():
    engine, _, base = fixture()
    selection = deepcopy(engine.saved_selections)
    other = SavedSelectionObservationEngine(base_engine=base, saved_selections=selection)
    selection["Q1"]["scores"]["image_002"] = .9
    assert other.saved_selections["Q1"]["scores"]["image_002"] == .3
    selection["Q1"]["scores"]["image_002"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        SavedSelectionObservationEngine(base_engine=base, saved_selections=selection)
