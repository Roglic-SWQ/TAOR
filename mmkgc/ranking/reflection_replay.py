"""Replay saved initial image judgments and goals, scoring only new reflections."""
from __future__ import annotations

from copy import deepcopy


def restore_initial_ranking(saved, context):
    """Rehydrate writer output using the matching original Stage 3 candidates."""
    from mmkgc.ranking.engine import _plain
    data = deepcopy(saved.get("data", saved))
    section = data["image_ranking"]
    sources = {r["candidate_id"]: _plain(r) for r in context.image_candidates}
    rows = section.get("ranked_candidates", [])
    if set(sources) != {r["candidate_id"] for r in rows}:
        raise ValueError("Saved initial ranking must match every original candidate exactly")
    for row in rows:
        source = sources[row["candidate_id"]]
        if source.get("verification_targets") != row.get("verification_targets"):
            raise ValueError("Saved initial scoring facts differ from the original generation")
        scores, gate = row.get("scores") or {}, row.get("gate") or {}
        row.update({key: value for key, value in source.items() if key not in row})
        row["generated_content"] = source["generated_content"]
        row["positive_prompt"] = source["positive_prompt"]
        row["hard_gate"] = {"decision": gate["decision"], "source": gate.get("source", "saved"),
            "hard_violations": gate.get("hard_violation_codes", []),
            "soft_violations": gate.get("soft_violation_codes", []), "confidence": gate.get("confidence", 0)}
        row["model_scores"] = {**scores.get("components", {}), "candidate_score": row["final_score"]}
        row["candidate_score"] = row["final_score"]
        row["ranking_reason"] = "Reused saved initial judgment for controlled Reflection retest."
    section["top_5_candidates"] = [r for r in rows if r["hard_gate"]["decision"] == "pass"][:5]
    section["rejected_candidates"] = [r for r in rows if r["hard_gate"]["decision"] != "pass"]
    data.pop("stage3_regeneration", None)
    data.update(initial_scoring_reused=True, ranking_model_calls=[])
    return data


class SavedInitialReflectionEngine:
    def __init__(self, base_engine, saved):
        self.base_engine = base_engine
        self.saved = deepcopy(saved)

    def __getattr__(self, name):
        return getattr(self.base_engine, name)

    def rank(self, context, **kwargs):
        if any(row.get("source_candidate_id") for row in context.image_candidates):
            return self.base_engine.rank(context, **kwargs)
        return restore_initial_ranking(self.saved[context.entity_key]["initial_ranking"], context)

    def review_image_expression(self, context, candidate):
        from mmkgc.ranking.image_expression_review import validate_expression_plan
        from mmkgc.ranking.image_reflection_review import review_image_edit_region
        plan = deepcopy(self.saved[context.entity_key].get("expression_target"))
        if not plan:
            raise ValueError("The saved reflection does not contain an expression goal")
        plan = validate_expression_plan(context, candidate, plan)
        pixels = self.base_engine._image_input_for(context, candidate)
        judge = self.base_engine.scorers["gpt4omini_judge"]
        localization = review_image_edit_region(judge, pixels, plan)
        if localization.get("region") is not None:
            plan["edit_region"] = localization["region"]
        return {"plan": plan, "skip_reason": "", "model_name": judge.model_name,
                "saved_goal_reused": True, "localization": localization}
