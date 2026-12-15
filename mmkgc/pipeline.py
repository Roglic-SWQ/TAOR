"""End-to-end MMKGC pipeline orchestration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mmkgc.adapters import (
    ImageGenerator,
    ImagePromptGenerator,
    TextGenerator,
)
from mmkgc.data import EntityRecord
from mmkgc.ranking.context import build_ranking_context
from mmkgc.ranking.image_input import ImageInput, ImageInputError
from mmkgc.stages import (
    build_stage3_feedback,
    coarse_relation_filtering,
    knowledge_modeling,
    relation_alternation_generation,
    safer_relation_alternation_generation,
)
from mmkgc.stages.semantic import StageSemanticPlanner
from mmkgc.adapters.evidence_reranker import score_knowledge_evidence, rerank_knowledge_relevance
from mmkgc.stages.triples import TRIPLE_SCHEMAS
from mmkgc.stages.plan_context import compile_plan_context, ranking_knowledge
from mmkgc.observation import observation_priority, repair_is_eligible, repair_outcomes, REFLECTION_POLICY
from mmkgc.stages.generation import route_image_repairs
from mmkgc.stages.image_expression import (
    add_expression_feedback, expression_acceptance, review_expression_candidates, review_image_reflection_candidates,
)
from mmkgc.stages.image_text_edit import (add_text_edit_feedback, verify_text_edit_candidates,
                                         text_verified_scoring_payload)


@dataclass(frozen=True)
class PreparedEntity:
    """Stage 0-2 results and owned call records, ready for candidate generation."""

    record: EntityRecord
    missing_mode: str
    coarse: dict[str, Any]
    knowledge: dict[str, Any]
    selection: dict[str, Any]
    reasoning: dict[str, Any]
    model_calls: list[dict[str, Any]]


class MMKGCPipeline:
    """Run the five-stage MMKGC mainline with injectable adapters."""

    @classmethod
    def from_default_mainline(cls, **kwargs) -> "MMKGCPipeline":
        from mmkgc.defaults import build_default_mainline_pipeline

        return build_default_mainline_pipeline(**kwargs)

    def __init__(
        self,
        candidate_budget: int | None = None,
        text_generator: TextGenerator | None = None,
        image_prompt_generator: ImagePromptGenerator | None = None,
        image_generator: ImageGenerator | None = None,
        *,
        ranking_engine: Any | None = None,
        semantic_planner: StageSemanticPlanner | None = None,
        knowledge_planner: StageSemanticPlanner | None = None,
        evidence_reranker: Any | None = None,
        relation_planner: Any | None = None,
        relevance_fact_budget: int = 64,
        stage4_config: str | Path | None = None,
        dataset_root: str | Path | None = None,
        skip_stage4: bool = False,
        keep_image_models_on_gpu: bool = False,
    ):
        if type(skip_stage4) is not bool:
            raise ValueError("skip_stage4 must be a boolean")
        if type(keep_image_models_on_gpu) is not bool:
            raise ValueError("keep_image_models_on_gpu must be a boolean")
        self.skip_stage4 = skip_stage4
        self.keep_image_models_on_gpu = keep_image_models_on_gpu
        self.candidate_budget = candidate_budget
        self.text_generator = text_generator
        self.image_prompt_generator = image_prompt_generator
        self.image_generator = image_generator
        self.semantic_planner = semantic_planner
        self.knowledge_planner = knowledge_planner if knowledge_planner is not None else semantic_planner
        self.evidence_reranker = evidence_reranker
        self.relation_planner = relation_planner
        configure_recovery = getattr(image_generator, "set_cuda_oom_recovery", None)
        if callable(configure_recovery) and keep_image_models_on_gpu:
            configure_recovery(self._release_resident_reranker)
        if type(relevance_fact_budget) is not int or relevance_fact_budget <= 0:
            raise ValueError("relevance_fact_budget must be a positive integer")
        self.relevance_fact_budget = relevance_fact_budget
        self.stage4_config = Path(stage4_config or "configs/stage4-model-fusion.yaml")
        self.dataset_root = Path(dataset_root).resolve() if dataset_root is not None else None
        self.project_root = Path(__file__).resolve().parents[1]
        self.ranking_engine = ranking_engine
        if self.ranking_engine is None and not self.skip_stage4:
            from mmkgc.ranking import factory

            self.ranking_engine = factory.build_model_fusion_engine(
                self.project_root,
                self.stage4_config,
            )

    def run(self, record: EntityRecord, missing_mode: str) -> dict[str, Any]:
        return self.finish(self.prepare(record, missing_mode))

    def generation_budget(self, missing_mode: str) -> int:
        budget = self.candidate_budget
        if budget is None:
            return 1 if missing_mode == "text" else 3
        if type(budget) is not int or budget <= 0:
            raise ValueError("candidate_budget must be a positive integer")
        return budget

    def prepare(self, record: EntityRecord, missing_mode: str) -> PreparedEntity:
        """Run dependent Stage 0-2 work on the caller thread."""
        if missing_mode not in {"text", "image"}:
            raise ValueError("missing_mode must be one of: text, image")
        self._validate_mainline_components(missing_mode)
        candidate_budget = self.generation_budget(missing_mode)
        semantic_call_start = _semantic_call_count(self.semantic_planner)
        knowledge_call_start = _semantic_call_count(self.knowledge_planner)
        evidence_call_start = len(getattr(self.evidence_reranker, "calls", []))
        relation_call_start = len(getattr(self.relation_planner, "calls", []))
        unified = getattr(self.knowledge_planner, "knowledge_schema", None) in TRIPLE_SCHEMAS
        coarse = coarse_relation_filtering(record, missing_mode, catalogue_only=True) if unified else coarse_relation_filtering(record, missing_mode)
        if not unified:
            coarse = self.semantic_planner.refine_coarse(record, missing_mode, coarse)
        try:
            knowledge = knowledge_modeling(record, missing_mode, coarse, planner=self.knowledge_planner)
        except Exception as exc:
            calls = _semantic_model_calls(self.semantic_planner, start_index=semantic_call_start)
            if self.knowledge_planner is not self.semantic_planner:
                calls.extend(_semantic_model_calls(self.knowledge_planner, start_index=knowledge_call_start))
            exc.model_calls = calls
            raise
        from mmkgc.adapters.entity_identity import require_identity_grounding
        require_identity_grounding(knowledge, record)
        handoff = missing_mode == "image" and not self.keep_image_models_on_gpu
        if handoff:
            offload_image = getattr(self.image_generator, "offload_to_cpu", None)
            if callable(offload_image):
                offload_image()
        def rank():
            if knowledge.get("schema_version") in TRIPLE_SCHEMAS:
                return rerank_knowledge_relevance(knowledge, self.evidence_reranker, missing_mode,
                                                 fact_budget=self.relevance_fact_budget)
            return score_knowledge_evidence(knowledge, self.evidence_reranker)

        try:
            retry = False
            try:
                ranked = rank()
            except Exception as exc:
                from mmkgc.adapters.sdxl import is_cuda_oom
                if not (missing_mode == "image" and self.keep_image_models_on_gpu and is_cuda_oom(exc)):
                    raise
                self.keep_image_models_on_gpu = False
                offload_image = getattr(self.image_generator, "offload_to_cpu", None)
                if not callable(offload_image):
                    raise
                offload_image()
                print("GPU residency fallback: reranking exhausted CUDA memory; using stage handoff.", flush=True)
                retry = True
            knowledge = rank() if retry else ranked
        finally:
            if missing_mode == "image" and not self.keep_image_models_on_gpu:
                offload_reranker = getattr(self.evidence_reranker, "offload_to_cpu", None)
                if callable(offload_reranker):
                    offload_reranker()
        selection = self.relation_planner.plan(record, missing_mode, knowledge, candidate_budget)
        selection, reasoning = compile_plan_context(knowledge, selection, missing_mode)
        model_calls = _semantic_model_calls(self.semantic_planner, start_index=semantic_call_start)
        if self.knowledge_planner is not self.semantic_planner:
            model_calls.extend(_semantic_model_calls(self.knowledge_planner, start_index=knowledge_call_start))
        model_calls.extend(getattr(self.evidence_reranker, "calls", [])[evidence_call_start:])
        model_calls.extend(getattr(self.relation_planner, "calls", [])[relation_call_start:])
        return PreparedEntity(record, missing_mode, coarse, knowledge, selection, reasoning, model_calls)

    def _release_resident_reranker(self) -> bool:
        """Retry an SDXL CUDA OOM once after releasing the other model's weights."""
        offload = getattr(self.evidence_reranker, "offload_to_cpu", None)
        if not self.keep_image_models_on_gpu or not callable(offload):
            return False
        self.keep_image_models_on_gpu = False
        offload()
        print("GPU residency fallback: SDXL exhausted CUDA memory; using stage handoff.", flush=True)
        return True

    def finish(self, prepared: PreparedEntity, *, generation_result: dict[str, Any] | None = None) -> dict[str, Any]:
        """Observe candidates and perform at most one candidate-local factual repair."""
        record, missing_mode = prepared.record, prepared.missing_mode
        coarse, knowledge = prepared.coarse, prepared.knowledge
        from mmkgc.adapters.entity_identity import require_identity_grounding
        require_identity_grounding(knowledge, record)
        selection, reasoning = prepared.selection, prepared.reasoning
        model_calls = list(prepared.model_calls)
        from copy import deepcopy
        reasoning = deepcopy(reasoning)
        generation = generation_result if generation_result is not None else relation_alternation_generation(
            record,
            missing_mode,
            knowledge,
            reasoning,
            selection,
            self.text_generator,
            self.image_prompt_generator,
            self.image_generator,
            candidate_budget=self.generation_budget(missing_mode),
        )
        generation_model_calls, image_model_calls = _split_generation_model_calls(
            generation.get("model_calls", [])
        )
        model_calls.extend(generation_model_calls)
        generated_image_artifacts = list(generation.get("generated_image_artifacts", []))
        generation = {"relation_alternation_generation": generation["relation_alternation_generation"]}
        if self.skip_stage4:
            payload = generation["relation_alternation_generation"]
            image_count = sum(bool(artifact.get("image_bytes") if isinstance(artifact, dict) else artifact.image_bytes)
                              for artifact in generated_image_artifacts)
            counts = {"text": len(payload.get("text_candidates", [])), "image": image_count}
            text_search = payload.get("text_presentation_search")
            image_search = payload.get("image_prompt_search")
            return {
                "entity": asdict(record), "coarse_relation_filtering": coarse,
                "knowledge_modeling": knowledge, "fine_grained_relation_selection": selection,
                "relation_alternation_generation": generation,
                "kg_aware_candidate_consistency_ranking": {
                    "ranking_status": "not_evaluated", "evaluation_skipped": True,
                    "reason": "Stage 4 deferred; generated candidates have not been scored."},
                "model_calls": model_calls, "image_model_calls": image_model_calls,
                "ranking_model_calls": [], "generated_image_artifacts": generated_image_artifacts,
                "final": {"entity_key": record.entity_key, "ranking_status": "not_evaluated",
                    "generation_status": text_search["status"] if text_search else
                        image_search["status"] if image_search else
                        "generated" if any(counts.values()) else "generation_empty",
                    **({"text_presentation_search": text_search} if text_search else {}),
                    **({"image_prompt_search": image_search} if image_search else {}),
                    "stage4_deferred": True, "best_text_candidate_id": None,
                    "best_image_candidate_id": None, "counts": counts},
            }
        context = build_ranking_context(
            record.entity_key,
            record.label,
            missing_mode,
            record.existing_modalities,
            ranking_knowledge(knowledge, reasoning),
            reasoning,
            generation,
            _generated_image_inputs(generated_image_artifacts),
            existing_image_input=_existing_image_input(record, missing_mode, self.dataset_root),
        )
        ranking = self.ranking_engine.rank(context)
        ranking["reflection_policy"] = REFLECTION_POLICY
        ranking_model_calls = list(ranking.get("ranking_model_calls", []))
        stage3_feedback = build_stage3_feedback(
            ranking, attempt=1, generation=generation["relation_alternation_generation"],
        )
        if stage3_feedback.get("schema_version") == "candidate_fact_repair_v1":
            text_planner = getattr(self.ranking_engine, "review_image_text_edit", None)
            if missing_mode == "image" and callable(text_planner):
                stage3_feedback, text_layout_calls = add_text_edit_feedback(stage3_feedback,
                    lambda task: text_planner(context, task["previous_candidate"], task))
                ranking_model_calls.extend(text_layout_calls)
            reviewer = getattr(self.ranking_engine, "review_image_prompt", None)
            stage3_feedback, prompt_calls = route_image_repairs(stage3_feedback,
                (lambda candidate, operations: reviewer(context, candidate, operations)) if callable(reviewer) else None)
            ranking_model_calls.extend(prompt_calls)
            ranking["ranking_model_calls"] = ranking_model_calls
            if stage3_feedback.get("skipped_repairs") and not stage3_feedback["repair_needed"]:
                ranking["stage3_regeneration"] = {"attempted": False, "attempts": 0, "status": "skipped",
                                                  "feedback": stage3_feedback}
            if missing_mode == "image":
                planner = getattr(self.ranking_engine, "review_image_expression", None)
                stage3_feedback, expression_calls = add_expression_feedback(
                    ranking, generation["relation_alternation_generation"], stage3_feedback,
                    (lambda candidate: planner(context, candidate)) if callable(planner) else None)
                ranking_model_calls.extend(expression_calls)
                if callable(text_planner):
                    stage3_feedback, text_layout_calls = add_text_edit_feedback(stage3_feedback,
                        lambda task: text_planner(context, task["previous_candidate"], task))
                    ranking_model_calls.extend(text_layout_calls)
                ranking["ranking_model_calls"] = ranking_model_calls
                if not stage3_feedback["repair_needed"]:
                    ranking["stage3_regeneration"] = {"attempted": False, "attempts": 0, "status": "skipped",
                                                      "feedback": stage3_feedback}
        text_reflection = (_needs_stage4_regeneration(ranking, stage3_feedback) and missing_mode == "text"
                           and stage3_feedback.get("schema_version") == "candidate_fact_repair_v1"
                           and getattr(self.text_generator, "supports_text_edit_patches", False))
        if text_reflection:
            from mmkgc.stages.text_reflection import run_text_reflection

            def rank_text_retry(payload):
                retry_context = build_ranking_context(record.entity_key, record.label, "text", record.existing_modalities,
                    ranking_knowledge(knowledge, reasoning), reasoning, {"relation_alternation_generation": payload}, {},
                    existing_image_input=_existing_image_input(record, missing_mode, self.dataset_root))
                incremental = getattr(self.ranking_engine, 'rank_text_repair', None)
                return (incremental(retry_context, payload.get('_text_judge_bases', {}))
                        if callable(incremental) else self.ranking_engine.rank(retry_context))

            reviewer = getattr(self.ranking_engine, 'review_text_repair', None)

            updated, ranking, repair_calls, repair_judge_calls = run_text_reflection(
                record, knowledge, reasoning, selection, self.text_generator, self.generation_budget("text"),
                generation["relation_alternation_generation"], ranking, stage3_feedback, rank_text_retry,
                compare_retry=(lambda original, revised, conflicts:
                    reviewer(context, original, revised, conflicts)) if callable(reviewer) else None)
            generation = {"relation_alternation_generation": updated}
            model_calls.extend(repair_calls)
            ranking_model_calls.extend(repair_judge_calls)
            ranking["ranking_model_calls"] = ranking_model_calls
        elif _needs_stage4_regeneration(ranking, stage3_feedback):
            original_ranking = ranking
            original_generation = generation["relation_alternation_generation"]
            retry_generation = None
            try:
                retry_generation = safer_relation_alternation_generation(
                    record,
                    missing_mode,
                    knowledge,
                    reasoning,
                    selection,
                    self.text_generator,
                    self.image_prompt_generator,
                    self.image_generator,
                    candidate_budget=self.generation_budget(missing_mode),
                    failed_ranking=original_ranking,
                    attempt=1,
                    stage3_feedback=stage3_feedback,
                    source_image_bytes={key: value["image_bytes"] for key, value in
                                        _generated_image_inputs(generated_image_artifacts).items()},
                )
                retry_model_calls, retry_image_model_calls = _split_generation_model_calls(
                    retry_generation.get("model_calls", [])
                )
                model_calls.extend(retry_model_calls)
                image_model_calls.extend(retry_image_model_calls)
                generated_image_artifacts.extend(retry_generation.get("generated_image_artifacts", []))
                retry_payload = {
                    "relation_alternation_generation": retry_generation[
                        "relation_alternation_generation"
                    ]
                }
                changed_candidates = any(retry_payload["relation_alternation_generation"].get(f"{mode}_candidates")
                                         for mode in ("text", "image"))
                context = build_ranking_context(
                    record.entity_key,
                    record.label,
                    missing_mode,
                    record.existing_modalities,
                    ranking_knowledge(knowledge, reasoning),
                    reasoning,
                    retry_payload,
                    _generated_image_inputs(generated_image_artifacts),
                    existing_image_input=_existing_image_input(record, missing_mode, self.dataset_root),
                )
                verifier = getattr(self.ranking_engine, "verify_image_text", None)
                text_checks = verify_text_edit_candidates(retry_payload["relation_alternation_generation"],
                    (lambda candidate: verifier(context, candidate)) if callable(verifier) else None)
                ranking_model_calls.extend(text_checks)
                if text_checks:
                    candidates = retry_payload["relation_alternation_generation"].get("image_candidates", [])
                    audits = {row["candidate_id"]: row.get("image_text_verification") for row in candidates}
                    for artifact in generated_image_artifacts:
                        artifact_id = artifact.get("candidate_id") if isinstance(artifact, dict) else artifact.candidate_id
                        if artifact_id in audits and audits[artifact_id] is not None:
                            metadata = artifact.setdefault("metadata", {}) if isinstance(artifact, dict) else artifact.metadata
                            metadata["image_text_verification"] = audits[artifact_id]
                    scoring_payload = text_verified_scoring_payload(retry_payload["relation_alternation_generation"])
                    changed_candidates = any(scoring_payload.get(f"{mode}_candidates") for mode in ("text", "image"))
                    context = build_ranking_context(record.entity_key, record.label, missing_mode,
                        record.existing_modalities, ranking_knowledge(knowledge, reasoning), reasoning,
                        {"relation_alternation_generation": scoring_payload},
                        _generated_image_inputs(generated_image_artifacts),
                        existing_image_input=_existing_image_input(record, missing_mode, self.dataset_root))
                retry_ranking = (self.ranking_engine.rank(context) if changed_candidates else
                                 {"ranking_status": "no_changed_candidates"})
                ranking_model_calls.extend(retry_ranking.get("ranking_model_calls", []))
                comparison_reviewer = getattr(self.ranking_engine, "review_image_reflection", None)
                if callable(comparison_reviewer):
                    ranking_model_calls.extend(review_image_reflection_candidates(original_ranking, retry_ranking,
                        lambda original, revised: comparison_reviewer(context, original, revised)))
                else:
                    expression_reviewer = getattr(self.ranking_engine, "review_image_expression_result", None)
                    ranking_model_calls.extend(review_expression_candidates(
                        retry_ranking, (lambda candidate: expression_reviewer(context, candidate))
                        if callable(expression_reviewer) else None))
                merged_ranking = (_merge_reflection_ranking(original_ranking, retry_ranking)
                                  if changed_candidates else original_ranking)
                preserve_selection = getattr(self.ranking_engine, "preserve_saved_selection", None)
                if callable(preserve_selection):
                    merged_ranking = preserve_selection(merged_ranking, record.entity_key)
                merged_generation = dict(original_generation)
                for modality in ("text", "image"):
                    key = f"{modality}_candidates"
                    merged_generation[key] = list(original_generation.get(key, [])) + list(
                        retry_payload["relation_alternation_generation"].get(key, [])
                    )
                merged_generation["stage3_regeneration"] = stage3_feedback
                generation = {"relation_alternation_generation": merged_generation}
                ranking = {
                    **merged_ranking,
                    "ranking_model_calls": ranking_model_calls,
                    "stage3_regeneration": {
                        "attempted": True,
                        "attempts": 1,
                        **({"status": "text_verification_failed" if text_checks else "unchanged"}
                           if not changed_candidates else {}),
                        **({"text_verification": [call["details"] for call in text_checks]} if text_checks else {}),
                        "repair_attempts": [{key: call[key] for key in ("candidate_id", "repair_status")
                                             if key in call} for call in retry_model_calls],
                        "initial_status": original_ranking.get("ranking_status"),
                        "final_status": merged_ranking.get("ranking_status"),
                        "triggered_by": "stage4_model_fusion",
                        "feedback": stage3_feedback,
                        "initial_best_candidate_ids": {
                            mode: original_ranking.get(f"{mode}_ranking", {}).get("best_candidate_id")
                            for mode in ("text", "image")
                        },
                        "repair_best_candidate_ids": {
                            mode: retry_ranking.get(f"{mode}_ranking", {}).get("best_candidate_id")
                            for mode in ("text", "image")
                        },
                    },
                }
            except Exception as exc:
                # A bounded repair is optional work; retain the already observed originals.
                ranking = {
                    **original_ranking,
                    "ranking_model_calls": ranking_model_calls,
                    "stage3_regeneration": {
                        "attempted": True, "attempts": 1, "status": "failed",
                        "initial_status": original_ranking.get("ranking_status"),
                        "final_status": original_ranking.get("ranking_status"),
                        "triggered_by": "stage4_model_fusion", "feedback": stage3_feedback,
                        "error_type": type(exc).__name__, "error": str(exc),
                    },
                }
                failed_generation = dict(original_generation)
                if retry_generation is not None:
                    for mode in ("text", "image"):
                        key = f"{mode}_candidates"
                        failed_generation[key] = list(original_generation.get(key, [])) + list(
                            retry_generation["relation_alternation_generation"].get(key, [])
                        )
                failed_generation["stage3_regeneration"] = stage3_feedback
                generation = {"relation_alternation_generation": failed_generation}
                ranking_model_calls.extend(getattr(exc, "diagnostic_events", []))
                failed_call = getattr(exc, "model_call", None)
                if isinstance(failed_call, dict):
                    failed_model_calls, failed_image_calls = _split_generation_model_calls([failed_call])
                    model_calls.extend(failed_model_calls)
                    image_model_calls.extend(failed_image_calls)

        final = _final_result(record, missing_mode, ranking)
        text_search = generation["relation_alternation_generation"].get("text_presentation_search")
        if text_search:
            final.update(generation_status=text_search["status"], text_presentation_search=text_search)
        image_search = generation["relation_alternation_generation"].get("image_prompt_search")
        if image_search:
            final.update(generation_status=image_search["status"], image_prompt_search=image_search)
        return {
            "entity": asdict(record),
            "coarse_relation_filtering": coarse,
            "knowledge_modeling": knowledge,
            "fine_grained_relation_selection": selection,
            "relation_alternation_generation": generation,
            "kg_aware_candidate_consistency_ranking": ranking,
            "model_calls": model_calls,
            "image_model_calls": image_model_calls,
            "ranking_model_calls": ranking_model_calls,
            "generated_image_artifacts": generated_image_artifacts,
            "final": final,
        }

    def _validate_mainline_components(self, missing_mode: str) -> None:
        missing = []
        if self.semantic_planner is None and getattr(self.knowledge_planner, "knowledge_schema", None) not in TRIPLE_SCHEMAS:
            missing.append("semantic_planner")
        if self.knowledge_planner is None:
            missing.append("knowledge_planner")
        if self.evidence_reranker is None:
            missing.append("evidence_reranker")
        if self.relation_planner is None:
            missing.append("relation_planner")
        if missing_mode == "text" and self.text_generator is None:
            missing.append("text_generator")
        if missing_mode == "image":
            if self.image_prompt_generator is None:
                missing.append("image_prompt_generator")
            if self.image_generator is None:
                missing.append("image_generator")
        if self.ranking_engine is None and not self.skip_stage4:
            missing.append("ranking_engine")
        if missing:
            raise RuntimeError(
                "fixed mainline is missing required components: " + ", ".join(missing)
            )



def _needs_stage4_regeneration(
    ranking: dict[str, Any],
    stage3_feedback: dict[str, Any] | None = None,
) -> bool:
    if stage3_feedback is None:
        stage3_feedback = build_stage3_feedback(ranking, attempt=1)
    if stage3_feedback.get("schema_version") == "candidate_fact_repair_v1":
        return bool(stage3_feedback.get("repair_needed"))
    if ranking.get("ranking_status") != "no_valid_candidate":
        return False
    return bool(
        stage3_feedback.get("hard_violations")
        or stage3_feedback.get("soft_violations")
    )


def _merge_reflection_ranking(original: dict[str, Any], repaired: dict[str, Any]) -> dict[str, Any]:
    """Keep all observed candidates; a failed or worse repair cannot replace a better original."""
    result = {**repaired}
    result["reflection_policy"] = REFLECTION_POLICY
    has_valid = False
    for mode in ("text", "image"):
        key = f"{mode}_ranking"
        items = list(original.get(key, {}).get("ranked_candidates", [])) + list(
            repaired.get(key, {}).get("ranked_candidates", [])
        )
        originals = {item["candidate_id"]: item for item in original.get(key, {}).get("ranked_candidates", [])}
        selected = set(originals)
        if mode == "text":
            originals = {candidate_id: item for candidate_id, item in originals.items() if not item.get("source_candidate_id")}
            selected = set(originals)
        winners = dict(originals)
        repairs = ([item for item in items if item.get("source_candidate_id")] if mode == "text" else
                   repaired.get(key, {}).get("ranked_candidates", []))
        for item in repairs:
            parent_id = item.get("source_candidate_id")
            parent = originals.get(parent_id)
            if parent is None:
                item.update(repair_eligible=False, repair_outcomes=[], repair_skip_reason="source_candidate_missing")
                continue
            prior_winner = winners[parent_id]
            winner = prior_winner
            if mode == "image" and item.get("reflection_kind") == "expression":
                acceptance = expression_acceptance(parent, item)
                item.update(expression_eligible=acceptance["eligible"], expression_outcomes=acceptance["outcomes"])
                if acceptance["eligible"]:
                    winner = item
                else:
                    item["expression_skip_reason"] = acceptance["skip_reason"]
                selected.discard(prior_winner["candidate_id"])
                selected.discard(parent_id)
                selected.add(winner["candidate_id"])
                winners[parent_id] = winner
                continue
            item["repair_outcomes"] = repair_outcomes(parent, item)
            if mode == "image" and item.get("image_reflection_comparison_required"):
                from mmkgc.ranking.image_reflection_review import comparison_for
                comparison = comparison_for(parent, item)
                item["repair_acceptance_scope"] = "visible_error_correction_only"
                item["visual_repair_outcomes"] = [{
                    "issue_id": goal["issue_id"], "before_status": goal["before_status"],
                    "after_status": goal["after_status"], "confidence": goal["confidence"],
                    "evidence_before": goal["evidence_before"], "evidence_after": goal["evidence_after"],
                    "reason": goal["reason"]} for goal in (comparison or {}).get("goals", [])]
            item["repair_eligible"] = repair_is_eligible(parent, item)
            if item["repair_eligible"]:
                winner = min((prior_winner, item), key=lambda value: (observation_priority(value), -float(value.get("final_score", 0))))
            selected.discard(prior_winner["candidate_id"])
            selected.discard(parent_id)
            selected.add(winner["candidate_id"])
            winners[parent_id] = winner
        items.sort(key=lambda item: (item.get("hard_gate", {}).get("decision") != "pass",
                                     item["candidate_id"] not in selected, -float(item.get("final_score", 0)), item["candidate_id"]))
        passed = [item for item in items if item.get("hard_gate", {}).get("decision") == "pass" and item["candidate_id"] in selected]
        has_valid = has_valid or bool(passed)
        result[key] = {
            "best_candidate_id": passed[0]["candidate_id"] if passed else None,
            "ranked_candidates": items, "top_5_candidates": passed[:5],
            "rejected_candidates": [item for item in items if item.get("hard_gate", {}).get("decision") != "pass"],
        }
    failed_optional = sorted(set(original.get("failed_optional_scorers", []) + repaired.get("failed_optional_scorers", [])))
    result["failed_optional_scorers"] = failed_optional
    result["evaluation_failures"] = (list(original.get("evaluation_failures", []))
                                     + list(repaired.get("evaluation_failures", [])))
    text_failure = any(call.get("kind") == "text" for call in result["evaluation_failures"])
    result["ranking_status"] = ("evaluation_failed" if not has_valid and result["evaluation_failures"] else
                                "no_valid_candidate" if not has_valid else
                                "degraded" if failed_optional or text_failure else "completed")
    return result


def _semantic_call_count(planner: StageSemanticPlanner | None) -> int:
    calls = getattr(planner, "calls", None)
    if isinstance(calls, list):
        return len(calls)
    return 0


def _semantic_model_calls(
    planner: StageSemanticPlanner | None,
    *,
    start_index: int,
) -> list[dict[str, Any]]:
    calls = getattr(planner, "calls", None)
    if not isinstance(calls, list):
        return []
    planner_name = str(getattr(planner, "planner_name", "semantic-planner"))
    rows = []
    for call in calls[start_index:]:
        if not isinstance(call, dict):
            continue
        row = {
            "provider": planner_name,
            "stage": call.get("stage"),
            "status": call.get("status"),
            "prompt": call.get("prompt", ""),
            "response_text": call.get("response_text", ""),
            "error_type": call.get("error_type"),
            "error_message": call.get("error_message"),
            "ground_truth_used": False,
        }
        for key in (
            "prompt_version",
            "model_name",
            "response_schema_version",
            "image_input_metadata",
            "media_input_metadata",
            "media_description_model_call_refs",
            "image_description_model_call_ref",
            "image_description_model_call_refs",
            "image_extraction_batch",
            "image_fact_audit",
            "identity_grounding",
            "source_fact_validation",
            "reviews",
            "attempts",
            "image_review_responses",
            "wire_prompts",
            "reference_bindings",
            "canonical_response_text",
            "model_call_ref",
            "knowledge_repair_version",
            "source_bound_response",
            "source_patch_results",
            "source_patch_request_limit",
            "source_recovery",
            "source_extraction",
            "source_review_request_limit",
            "source_review_trigger",
            "text_extraction_batch",
            "response_wrappers_removed",
            "validation_attempts",
            "targeted_repairs",
            "network_attempts",
            "stage_timeout_seconds",
            "latency_ms",
            "contract_repair_stopped_reason",
            "contract_repair_retries",
            "contract_repair_error_type",
            "contract_repair_error",
            "contract_repair_prompt",
            "contract_repair_original_response_preview",
            "contract_repair_original_response_truncated",
            "contract_repair_response_text",
            "contract_local_salvage",
            "contract_local_salvage_error_type",
            "contract_local_salvage_error",
            "contract_local_salvage_original_response_preview",
            "contract_local_salvage_original_response_truncated",
            "contract_local_salvage_response_text",
            "contract_local_salvage_failed",
            "contract_local_salvage_failure_error_type",
            "contract_local_salvage_failure_error",
        ):
            if key in call:
                row[key] = call[key]
        rows.append(row)
    return rows


def _stage2_model_calls(selection: dict[str, Any], entity_key: str) -> list[dict[str, Any]]:
    rows = selection.get("model_calls", [])
    if not isinstance(rows, list):
        return []
    model_calls = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        enriched = dict(row)
        enriched.setdefault("entity_key", entity_key)
        model_calls.append(enriched)
    return model_calls


def _split_generation_model_calls(rows: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    model_calls = []
    image_model_calls = []
    if not isinstance(rows, list):
        return model_calls, image_model_calls
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("modality") == "image":
            image_model_calls.append(row)
        else:
            model_calls.append(row)
    return model_calls, image_model_calls


def _final_result(
    record: EntityRecord,
    missing_mode: str,
    ranking: dict[str, Any],
) -> dict[str, Any]:
    text_candidates = ranking.get("text_ranking", {}).get("ranked_candidates", [])
    image_candidates = ranking.get("image_ranking", {}).get("ranked_candidates", [])
    ranked_pairs = ranking.get("pair_ranking", {}).get("ranked_pairs", [])
    top_5_pairs = ranking.get("pair_ranking", {}).get("top_5_pairs", [])
    best_pair = ranking.get("pair_ranking", {}).get("best_pair")

    return {
        "entity": asdict(record),
        "missing_mode": missing_mode,
        "best_text_candidate_id": ranking.get("text_ranking", {}).get("best_candidate_id"),
        "best_image_candidate_id": ranking.get("image_ranking", {}).get("best_candidate_id"),
        "best_pair_id": ranking.get("pair_ranking", {}).get("best_pair_id"),
        "best_pair": best_pair,
        "top_5_pairs": top_5_pairs,
        "counts": {
            "text": len(text_candidates),
            "image": len(image_candidates),
            "pair": len(ranked_pairs),
        },
        "ranking_status": ranking.get("ranking_status"),
        "stage4_ranker": "model-fusion",
        "stage4_profile_name": ranking.get("profile_name"),
        "stage4_score_version": ranking.get("score_version"),
        "ground_truth_used": bool(
            ranking.get("kg_aware_candidate_consistency_ranking", {}).get(
                "ground_truth_used",
                False,
            )
        ),
    }


def _generated_image_inputs(artifacts: list[Any]) -> dict[str, dict[str, Any]]:
    inputs: dict[str, dict[str, Any]] = {}
    for artifact in artifacts:
        candidate_id = _artifact_value(artifact, "candidate_id")
        image_bytes = _artifact_value(artifact, "image_bytes")
        if not candidate_id or not isinstance(image_bytes, bytes) or not image_bytes:
            continue
        inputs[str(candidate_id)] = {"image_bytes": bytes(image_bytes)}
    return inputs


def _artifact_value(artifact: Any, key: str) -> Any:
    if isinstance(artifact, dict):
        return artifact.get(key)
    return getattr(artifact, key, None)


def _existing_image_input(
    record: EntityRecord,
    missing_mode: str,
    dataset_root: Path | None,
) -> ImageInput | None:
    if missing_mode != "text":
        return None
    image_path = record.existing_modalities.get("image")
    if not isinstance(image_path, str) or not image_path.strip():
        return None
    if dataset_root is None:
        raise ValueError("dataset_root is required to pass existing image input safely")

    root = dataset_root.resolve()
    candidate = Path(image_path)
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
        try:
            relative_path = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("existing image path must stay under dataset_root") from exc
    else:
        resolved_from_cwd = candidate.resolve(strict=False)
        try:
            relative_path = resolved_from_cwd.relative_to(root)
        except ValueError:
            relative_path = candidate

    try:
        return ImageInput.from_allowed_path(
            entity_key=record.entity_key,
            candidate_id="existing_image",
            allowed_root=root,
            relative_path=relative_path,
        )
    except ImageInputError:
        return None
