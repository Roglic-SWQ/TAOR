"""A controlled retest restores the exact initial candidates, scores and goals."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from mmkgc.ranking.reflection_replay import SavedInitialReflectionEngine, restore_initial_ranking


def fixture():
    target = {"check_id": "identity", "claim": "Book"}
    source = {"candidate_id": "image_001", "verification_targets": [target],
              "positive_prompt": "The original prompt.", "generated_content": {"type": "image", "value": "original"}}
    saved = {"data": {"ranking_status": "completed", "stage3_regeneration": {"attempted": True},
        "image_ranking": {"best_candidate_id": "image_001", "ranked_candidates": [{
            "candidate_id": "image_001", "verification_targets": [target], "final_score": .5,
            "gate": {"decision": "pass", "hard_violation_codes": [], "soft_violation_codes": []},
            "scores": {"components": {"clip": .3, "gpt4omini_judge": .5}}, "generated_content": {"type": "image"}}]}}}
    context = SimpleNamespace(entity_key="book", image_candidates=[source])
    return saved, context


def test_restore_keeps_score_and_full_original_prompt_without_mutating_input():
    saved, context = fixture();before = deepcopy(saved)
    restored = restore_initial_ranking(saved, context)
    candidate = restored["image_ranking"]["ranked_candidates"][0]
    assert candidate["positive_prompt"] == context.image_candidates[0]["positive_prompt"]
    assert candidate["final_score"] == .5
    assert candidate["model_scores"] == {"clip": .3, "gpt4omini_judge": .5, "candidate_score": .5}
    assert candidate["hard_gate"]["decision"] == "pass"
    assert restored["initial_scoring_reused"] and "stage3_regeneration" not in restored
    assert saved == before


@pytest.mark.parametrize("change", ["ids", "facts"])
def test_restore_rejects_different_images_or_facts(change):
    saved, context = fixture()
    if change == "ids":context.image_candidates[0]["candidate_id"] = "image_002"
    else:context.image_candidates[0]["verification_targets"] = []
    with pytest.raises(ValueError):restore_initial_ranking(saved, context)


def test_only_new_reflection_candidates_are_rescored():
    saved, context = fixture()
    calls = []
    class Engine:
        def rank(self, context):
            calls.append(context)
            return {"new": True}
    engine = SavedInitialReflectionEngine(Engine(), {"book": {"initial_ranking": saved}})
    assert engine.rank(context)["initial_scoring_reused"]
    assert calls == []
    context.image_candidates[0]["source_candidate_id"] = "image_001"
    assert engine.rank(context) == {"new": True}
    assert calls == [context]
