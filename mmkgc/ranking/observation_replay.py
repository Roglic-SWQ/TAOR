"""Fresh image observations with a saved selection and no score fusion."""
from __future__ import annotations

from copy import deepcopy
import math

from mmkgc.ranking.engine import ModelFusionRankingEngine


class SavedSelectionObservationEngine(ModelFusionRankingEngine):
    """Use Judge observations for Reflection without choosing new initial winners."""

    score_version = "saved_selection_observation_v1"

    def __init__(self, *, base_engine, saved_selections):
        profile = base_engine.profile
        for name in ("sentence_bert", "bertscore", "clip", "blip_itm"):
            local = getattr(profile, name)
            if local.enabled or local.required:
                raise ValueError("observation-only replay requires disabled local scorers")
        if not profile.gpt4omini_judge.required or "gpt4omini_judge" not in base_engine.scorers:
            raise ValueError("observation-only replay requires the Judge")
        super().__init__(profile=profile, scorers={"gpt4omini_judge": base_engine.scorers["gpt4omini_judge"]})
        self.judge_wait_callback = base_engine.judge_wait_callback
        self.saved_selections = deepcopy(saved_selections)
        for row in self.saved_selections.values():
            if not isinstance(row.get("best_candidate_id"), str) or row["best_candidate_id"] not in row.get("scores", {}):
                raise ValueError("saved selection requires a best candidate and its prior score")
            if any(type(score) not in {int, float} or not math.isfinite(score) or not 0 <= score <= 1
                   for score in row["scores"].values()):
                raise ValueError("saved scores must be finite values between zero and one")
        self._active_selection = None

    def rank(self, context, *, text_repair_bases=None):
        if context.missing_mode != "image":
            raise ValueError("observation-only replay supports images only")
        if self._active_selection is not None:
            raise RuntimeError("observation-only replay calls must be sequential")
        selection = self.saved_selections.get(context.entity_key)
        if selection is None:
            raise ValueError("missing saved image selection: " + context.entity_key)
        for candidate in context.image_candidates:
            parent = candidate.get("source_candidate_id") or candidate["candidate_id"]
            if parent not in selection["scores"]:
                raise ValueError("candidate has no saved selection score: " + parent)
        self._active_selection = selection
        try:
            result = super().rank(context, text_repair_bases=text_repair_bases)
        finally:
            self._active_selection = None
        result.update(ranking_skipped=True, evaluation_mode="fact_observations_and_reflection",
                      score_version=self.score_version, ranker="saved_selection_observation",
                      candidate_score_weights={"text": {}, "image": {}},
                      score_semantics="prior_selection_score_not_recomputed",
                      saved_best_candidate_id=selection["best_candidate_id"])
        section = result["image_ranking"]
        images = section["ranked_candidates"]
        # A retry round contains one generated child. Its eligibility is decided
        # later against the original image, never by the fresh Judge aggregate.
        retry = images and all(row.get("source_candidate_id") for row in images)
        chosen = images[0]["candidate_id"] if retry and len(images) == 1 else selection["best_candidate_id"]
        self._pin_selection(result, chosen)
        return result

    def _apply_image_scores(self, *args, **kwargs):
        return None

    def _finalize_single_item(self, modality, item):
        if modality != "image" or self._active_selection is None:
            raise ValueError("observation-only image finalization requires an active saved selection")
        source = item.get("source_candidate_id") or item["candidate_id"]
        prior = self._active_selection["scores"][source]
        score = prior if item["hard_gate"]["decision"] == "pass" else 0.0
        item.update(prior_selection_score=prior, score_semantics="prior_selection_score_not_recomputed",
                    candidate_score=score, fused_score=score, final_score=score, score=score)
        item["model_scores"]["candidate_score"] = score

    def preserve_saved_selection(self, merged_ranking, entity_key):
        selection = self.saved_selections.get(entity_key)
        if selection is None:
            raise ValueError("missing saved image selection: " + entity_key)
        parent_id = selection["best_candidate_id"]
        children = [row for row in merged_ranking.get("image_ranking", {}).get("ranked_candidates", [])
                    if row.get("source_candidate_id") == parent_id
                    and row.get("hard_gate", {}).get("decision") == "pass"
                    and (row.get("expression_eligible") is True or row.get("repair_eligible") is True)]
        if len(children) > 1:
            raise ValueError("observation-only replay permits at most one accepted replacement")
        chosen = children[0]["candidate_id"] if children else parent_id
        self._pin_selection(merged_ranking, chosen)
        return merged_ranking

    @staticmethod
    def _pin_selection(ranking, chosen):
        section = ranking["image_ranking"]
        items = section["ranked_candidates"]
        candidate = next((row for row in items if row["candidate_id"] == chosen
                          and row.get("hard_gate", {}).get("decision") == "pass"), None)
        section["best_candidate_id"] = candidate["candidate_id"] if candidate else None
        section["top_5_candidates"] = [candidate] if candidate else []
        items.sort(key=lambda row: (row["candidate_id"] != chosen,
                                   row.get("hard_gate", {}).get("decision") != "pass", row["candidate_id"]))
        if candidate is None:
            ranking["ranking_status"] = "evaluation_failed" if ranking.get("evaluation_failures") else "no_valid_candidate"

