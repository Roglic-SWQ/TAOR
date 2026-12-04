"""Stage 4 model-fusion ranking engine."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from typing import Any
from mmkgc.plan_schema import FACT_GROUNDED_SCHEMAS as CANDIDATE_PLAN_SCHEMAS

from mmkgc.ranking.context import (
    RankingContext,
    build_kg_reference,
    build_visual_constraint_text,
    candidate_generated_text,
    candidate_ranking_context,
)
from mmkgc.ranking.contracts import (
    GateResult,
    RequiredScorerError,
    ScoreResult,
)
from mmkgc.ranking.fusion import (
    IMAGE_CANDIDATE_WEIGHTS,
    TEXT_CANDIDATE_WEIGHTS,
    fuse_image_candidate_score,
    fuse_text_candidate_score,
    normalize_visual_quality,
)
from mmkgc.ranking.hard_gate import (
    deterministic_candidate_gate,
)
from mmkgc.ranking.image_input import ImageInput, ImageInputError
from mmkgc.ranking.profiles import Stage4Profile, required_scorers_for_mode
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniJudgeParseError
from mmkgc.observation import OBSERVATION_VERSION


SCORE_VERSION = "stage4_observation_fusion_v12"
RANKER_NAME = "model_fusion"
_JUDGE_SCORER_KEY = "gpt4omini_judge"
JUDGE_OUTPUT_SCORER_NAME = "gpt4omini_judge"


class ModelFusionRankingEngine:
    """Coordinate Stage 4 ranker modules without owning model logic."""

    # Exposed per instance so run metadata can record the value this engine
    # actually stamps into every ranking payload.
    score_version = SCORE_VERSION

    def __init__(
        self,
        *,
        profile: Stage4Profile,
        scorers: dict[str, Any],
    ) -> None:
        self.profile = profile
        self.scorers = dict(scorers)
        self.judge_wait_callback = None

    def rank_text_repair(self, context, bases):
        return self.rank(context, text_repair_bases=bases)

    def rank(self, context: RankingContext, *, text_repair_bases=None) -> dict[str, Any]:
        required = sorted(
            required_scorers_for_mode(
                self.profile,
                context.missing_mode,
                has_existing_image=bool(
                    context.existing_image_input is not None
                    or context.existing_modalities.get("image") is not None
                ),
                has_existing_text=bool(context.existing_modalities.get("text")),
            )
        )
        self._ensure_required_scorers(required)
        required_set = set(required)
        scorer_context = _ScorerSafeContext(context)
        optional = self._optional_scorers_for_context(context, required_set)
        optional_set = set(optional)
        failed_optional_scorers: list[str] = []
        model_calls: list[dict[str, Any]] = []

        text_items = self._rank_single_modality(
            context,
            scorer_context,
            "text",
            model_calls,
            required_set,
            optional_set,
            failed_optional_scorers,
            text_repair_bases=text_repair_bases,
        )
        image_items = self._rank_single_modality(
            context,
            scorer_context,
            "image",
            model_calls,
            required_set,
            optional_set,
            failed_optional_scorers,
        )
        pair_ranking = _empty_pair_ranking()
        status = self._ranking_status(
            text_items,
            image_items,
            failed_optional_scorers,
        )
        evaluation_failures = [call for call in model_calls
                               if call.get("scorer") == JUDGE_OUTPUT_SCORER_NAME and call.get("status") == "failed"]
        if status == "no_valid_candidate" and evaluation_failures:
            status = "evaluation_failed"
        elif context.missing_mode == "text" and status == "completed" and evaluation_failures:
            status = "degraded"

        return {
            "ranking_status": status,
            "evaluation_failures": evaluation_failures,
            "ranker": RANKER_NAME,
            "score_version": SCORE_VERSION,
            "observation_version": OBSERVATION_VERSION,
            "profile_name": self.profile.profile_name,
            "required_scorers": required,
            "optional_scorers": optional,
            "failed_optional_scorers": failed_optional_scorers,
            "candidate_score_weights": {
                "text": dict(TEXT_CANDIDATE_WEIGHTS),
                "image": dict(IMAGE_CANDIDATE_WEIGHTS),
            },
            "ranking_model_calls": model_calls,
            "kg_aware_candidate_consistency_ranking": {
                "ground_truth_used": context.ground_truth_used,
            },
            "text_ranking": self._candidate_ranking_payload(text_items),
            "image_ranking": self._candidate_ranking_payload(image_items),
            "pair_ranking": pair_ranking,
        }

    def _ensure_required_scorers(self, required: list[str]) -> None:
        missing = [
            name
            for name in required
            if name not in self.scorers
        ]
        if missing:
            raise RequiredScorerError(f"missing required scorer: {missing[0]}")

    def review_image_prompt(self, context, candidate, operations):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), "review_image_prompt", None)
        if not callable(reviewer):
            raise RuntimeError("configured judge cannot review an image repair prompt")
        return reviewer(candidate_ranking_context(context, candidate), candidate, operations)

    def review_image_expression(self, context, candidate):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), "review_image_expression", None)
        if not callable(reviewer):
            raise RuntimeError("configured judge cannot plan an expression improvement")
        scoped = candidate_ranking_context(context, candidate)
        pixels = self._image_input_for(context, candidate)
        scoped = replace(scoped, generated_image_inputs={candidate["candidate_id"]: pixels} if pixels else {})
        return reviewer(scoped, candidate)

    def review_image_expression_result(self, context, candidate):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), "review_image_expression_result", None)
        if not callable(reviewer):
            raise RuntimeError("configured judge cannot assess an expression improvement")
        scoped = candidate_ranking_context(context, candidate)
        pixels = self._image_input_for(context, candidate)
        scoped = replace(scoped, generated_image_inputs={candidate["candidate_id"]: pixels} if pixels else {})
        return reviewer(scoped, candidate)

    def review_image_reflection(self, context, original, revised):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), "review_image_reflection", None)
        if not callable(reviewer):
            raise RuntimeError("configured judge cannot compare image reflection pixels")
        scoped = candidate_ranking_context(context, original)
        pixels = {item["candidate_id"]: self._image_input_for(context, item) for item in (original, revised)}
        scoped = replace(scoped, generated_image_inputs={key: value for key, value in pixels.items() if value})
        return reviewer(scoped, _plain(original), _plain(revised))

    def review_image_text_edit(self, context, candidate, task):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), "review_image_text_edit", None)
        if not callable(reviewer):
            raise RuntimeError("configured judge cannot plan sourced image text")
        scoped = candidate_ranking_context(context, candidate)
        pixels = self._image_input_for(context, candidate)
        scoped = replace(scoped, generated_image_inputs={candidate["candidate_id"]: pixels} if pixels else {})
        return reviewer(scoped, _plain(candidate), _plain(task))

    def verify_image_text(self, context, candidate):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), "verify_image_text", None)
        if not callable(reviewer):
            raise RuntimeError("configured judge cannot transcribe image text")
        pixels = self._image_input_for(context, candidate)
        scoped = replace(context, generated_image_inputs={candidate["candidate_id"]: pixels} if pixels else {})
        return reviewer(scoped, _plain(candidate))

    def review_text_repair(self, context, original, revised, conflicts):
        reviewer = getattr(self.scorers.get(_JUDGE_SCORER_KEY), 'review_text_repair', None)
        if not callable(reviewer):
            raise RuntimeError('Configured judge cannot compare text repair judgments')
        results, comparisons, call = reviewer(candidate_ranking_context(context, original),
                                               _plain(original), _plain(revised), conflicts)
        call['previous_judgments'] = {key: _plain({field: candidate.get(field) for field in
            ('candidate_id', 'observation', 'judge_rubrics', 'model_scores', 'final_score')})
            for key, candidate in zip(('a', 'b'), (original, revised))}
        items = []
        for candidate, result in zip((original, revised), results, strict=True):
            _validate_score_result(JUDGE_OUTPUT_SCORER_NAME, result.score)
            item = _plain(candidate)
            item['model_scores'][JUDGE_OUTPUT_SCORER_NAME] = _result_score(result.score)
            item['hard_gate'] = _gate_payload(result.gate)
            item['soft_violations'] = list(result.gate.soft_violations)
            item['ranking_reason'] = result.gate.reason
            item['observation'] = _plain(result.observation)
            item['judge_rubrics'] = _plain({key: value for key, value in result.score.details.items()
                if key in {'rubric_version', 'rubric_scores', 'rubric_aggregation', 'unverified_additions',
                    'repair_suggestions', 'text_assertion_protocol', 'text_judge_wire_version', 'assertion_bindings',
                    'assertion_validation', 'assertion_quote_normalizations', 'text_judge_provenance',
                    'text_delta_review'}})
            item['repair_review_status'] = ('incomplete' if any(c['verdict'] == 'unresolved' for c in comparisons)
                                            and candidate is revised else 'completed')
            item['judge_comparison'] = {'version': call['review_version'], 'comparisons': comparisons}
            self._finalize_single_item('text', item)
            items.append(item)
        return items[0], items[1], call

    def _optional_scorers_for_context(
        self,
        context: RankingContext,
        required: set[str],
    ) -> list[str]:
        candidates: list[str] = []
        if context.missing_mode == "text" and self.profile.sentence_bert.enabled:
            candidates.append("sentence_bert")
        if context.missing_mode == "text" and self.profile.bertscore.enabled:
            candidates.append("bertscore")
        needs_visual = context.missing_mode == "image" or (
            context.missing_mode == "text"
            and bool(
                context.existing_image_input is not None
                or context.existing_modalities.get("image") is not None
            )
        )
        if needs_visual:
            if self.profile.clip.enabled:
                candidates.append("clip")
            if self.profile.blip_itm.enabled:
                candidates.append("blip_itm")
        if not self.profile.gpt4omini_judge.required:
            candidates.append("gpt4omini_judge")
        return sorted(
            name
            for name in candidates
            if name not in required and name in self.scorers
        )

    def _rank_single_modality(
        self,
        context: RankingContext,
        scorer_context: Any,
        modality: str,
        model_calls: list[dict[str, Any]],
        required_scorers: set[str],
        optional_scorers: set[str],
        failed_optional_scorers: list[str],
        *, text_repair_bases=None,
    ) -> list[dict[str, Any]]:
        if context.missing_mode != modality:
            return []
        source_candidates = (
            list(context.text_candidates)
            if modality == "text"
            else list(context.image_candidates)
        )
        if modality == 'text' and text_repair_bases:
            source_candidates = [{**_plain(c), '_text_judge_base': text_repair_bases[c['candidate_id']]}
                                 if c['candidate_id'] in text_repair_bases else c for c in source_candidates]
        image_inputs = [
            self._image_input_for(context, candidate) if modality == "image" else None
            for candidate in source_candidates
        ]
        deterministic_gates = []
        for candidate, image_input in zip(source_candidates, image_inputs, strict=True):
            if modality == "image" and image_input is None:
                deterministic_gates.append(
                    GateResult(
                        "reject",
                        "deterministic",
                        hard_violations=("missing_image_input",),
                        reason="generated ImageInput is required for image scoring",
                    )
                )
                continue
            deterministic_gates.append(
                deterministic_candidate_gate(candidate, modality, image_input)
            )
        items = [
            self._candidate_shell(candidate, deterministic_gate)
            for candidate, deterministic_gate in zip(
                source_candidates,
                deterministic_gates,
                strict=True,
            )
        ]
        survivors = [
            (index, candidate)
            for index, (candidate, gate) in enumerate(
                zip(source_candidates, deterministic_gates, strict=True)
            )
            if gate.decision == "pass"
        ]
        if survivors:
            self._apply_judge_scores(
                scorer_context,
                modality,
                survivors,
                items,
                model_calls,
                required_scorers,
                optional_scorers,
                failed_optional_scorers,
            )
            live_survivors = [
                (index, candidate)
                for index, candidate in survivors
                if items[index]["hard_gate"]["decision"] == "pass"
            ]
            if modality == "text":
                self._apply_text_scores(
                    context,
                    live_survivors,
                    items,
                    model_calls,
                    required_scorers,
                    optional_scorers,
                    failed_optional_scorers,
                )
            else:
                self._apply_image_scores(
                    context,
                    live_survivors,
                    items,
                    model_calls,
                    required_scorers,
                    optional_scorers,
                    failed_optional_scorers,
                )
        for item in items:
            self._finalize_single_item(modality, item)
        return sorted(
            items,
            key=lambda item: (
                item["hard_gate"]["decision"] != "pass",
                -float(item["final_score"]),
                str(item.get("candidate_id", "")),
            ),
        )

    def _candidate_shell(
        self,
        candidate: dict[str, Any],
        deterministic_gate: GateResult,
    ) -> dict[str, Any]:
        return {
            **{k: v for k, v in _plain(candidate).items() if k != '_text_judge_base'},
            "model_scores": {},
            "auxiliary_metrics": {},
            "hard_gate": _gate_payload(deterministic_gate),
            "soft_violations": list(deterministic_gate.soft_violations),
            "candidate_score": 0.0,
            "fused_score": 0.0,
            "final_score": 0.0,
            "score": 0.0,
            "ranking_reason": deterministic_gate.reason,
        }

    def _apply_judge_scores(
        self,
        context: Any,
        modality: str,
        survivors: list[tuple[int, dict[str, Any]]],
        items: list[dict[str, Any]],
        model_calls: list[dict[str, Any]],
        required_scorers: set[str],
        optional_scorers: set[str],
        failed_optional_scorers: list[str],
    ) -> None:
        judge = self.scorers.get(_JUDGE_SCORER_KEY)
        if judge is None:
            return
        outcomes = self._judge_candidate_outcomes(judge, context, modality, survivors)
        for (index, candidate), (result, request_error, latency_ms) in zip(survivors, outcomes, strict=True):
            try:
                if request_error is not None:
                    raise request_error
                _validate_score_result(JUDGE_OUTPUT_SCORER_NAME, result.score)
            except Exception as exc:
                if _JUDGE_SCORER_KEY in optional_scorers:
                    _record_optional_failure(
                        JUDGE_OUTPUT_SCORER_NAME,
                        failed_optional_scorers,
                        model_calls,
                        kind=modality,
                        candidate_id=str(candidate.get("candidate_id", "")),
                        result=getattr(locals().get("result", None), "score", None),
                        exc=exc,
                    )
                    model_calls[-1]["latency_ms"] = latency_ms
                    continue
                if isinstance(exc, GPT4OMiniJudgeParseError):
                    unavailable = getattr(exc, "details", {}).get("evaluation_status") == "judge_unavailable"
                    gate = GateResult(
                        "reject",
                        JUDGE_OUTPUT_SCORER_NAME,
                        hard_violations=("judge_unavailable" if unavailable else "malformed_candidate",),
                        reason=f"{JUDGE_OUTPUT_SCORER_NAME} parse error: {type(exc).__name__}",
                    )
                    items[index]["hard_gate"] = _gate_payload(gate)
                    items[index]["ranking_reason"] = gate.reason
                    model_calls.append(
                        _model_call(
                            scorer=JUDGE_OUTPUT_SCORER_NAME,
                            kind=modality,
                            candidate_id=str(candidate.get("candidate_id", "")),
                            result=ScoreResult(
                                raw_score=None,
                                normalized_score=None,
                                status="failed",
                                model_name=getattr(judge, "model_name", JUDGE_OUTPUT_SCORER_NAME),
                                details=_judge_parse_error_details(exc),
                            ),
                            status="failed",
                        )
                    )
                    model_calls[-1]["latency_ms"] = latency_ms
                    continue
                if isinstance(exc, RequiredScorerError):
                    raise
                failed_call = _judge_failed_call(
                    judge,
                    kind=modality,
                    candidate_id=str(candidate.get("candidate_id", "")),
                    exc=exc,
                )
                model_calls.append(failed_call)
                model_calls[-1]["latency_ms"] = latency_ms
                gate = GateResult(
                    "reject",
                    JUDGE_OUTPUT_SCORER_NAME,
                    hard_violations=("judge_service_error",),
                    reason=f"{JUDGE_OUTPUT_SCORER_NAME} service error: {type(exc).__name__}",
                )
                items[index]["hard_gate"] = _gate_payload(gate)
                items[index]["ranking_reason"] = gate.reason
                continue
            score = _result_score(result.score)
            if modality == "image":
                score = _normalized_visual_score(result.score)
            gate = result.gate
            items[index]["model_scores"][JUDGE_OUTPUT_SCORER_NAME] = score
            if modality == "image":
                items[index]["model_scores"][f"{JUDGE_OUTPUT_SCORER_NAME}_raw_score"] = _raw_visual_score_0_100(
                    result.score
                )
                items[index]["model_scores"][f"{JUDGE_OUTPUT_SCORER_NAME}_normalized_score"] = _result_score(
                    result.score
                )
            items[index]["hard_gate"] = _gate_payload(gate)
            items[index]["soft_violations"] = list(gate.soft_violations)
            items[index]["ranking_reason"] = gate.reason
            observation = getattr(result, "observation", None)
            if result.score.details.get("rubric_version"):
                items[index]["judge_rubrics"] = _plain({key: result.score.details[key] for key in (
                    "rubric_version", "rubric_scores", "rubric_aggregation", "unverified_additions", "repair_suggestions",
                    "protocol_version", "visual_observations", "fact_verification", "fact_score_resolution",
                    "text_assertion_protocol", "text_judge_wire_version", "assertion_bindings", "assertion_validation", "assertion_quote_normalizations",
                    "generation_context", "text_delta_review", "text_judge_provenance",
                    "image_score_semantics", "strict_fact_verification", "fact_expression_checks", "fact_expression_resolution")
                    if key in result.score.details})
            if observation is not None:
                items[index]["observation"] = _plain(observation)
            model_calls.append(
                _model_call(
                    scorer=JUDGE_OUTPUT_SCORER_NAME,
                    kind=modality,
                    candidate_id=str(candidate.get("candidate_id", "")),
                    result=result.score,
                    status="rejected" if gate.decision == "reject" else "scored",
                    gate=gate,
                )
            )
            model_calls[-1]["latency_ms"] = latency_ms
            if observation is not None:
                model_calls[-1]["observation"] = _plain(observation)

    def _judge_candidate_outcomes(
        self,
        judge: Any,
        context: Any,
        modality: str,
        survivors: list[tuple[int, dict[str, Any]]],
    ):
        """Run independent remote judge calls concurrently; merge in input order."""

        def invoke(entry):
            _index, candidate = entry
            started = time.perf_counter()
            try:
                scoped = (_ScorerSafeContext(candidate_ranking_context(
                    context._context if isinstance(context, _ScorerSafeContext) else context, candidate))
                          if candidate.get("plan_schema_version") in CANDIDATE_PLAN_SCHEMAS else context)
                if modality == "text":
                    result = judge.judge_text(scoped, _plain(candidate))
                else:
                    result = judge.judge_image(
                        scoped, _plain(candidate),
                        image_input=self._image_input_for(context, candidate),
                    )
                return result, None, int((time.perf_counter() - started) * 1000)
            except Exception as exc:
                return None, exc, int((time.perf_counter() - started) * 1000)

        yield from self._remote_candidate_calls(
            survivors, invoke, thread_name="mmkgc-gpt-judge",
        )

    def _remote_candidate_calls(
        self,
        survivors: list[tuple[int, dict[str, Any]]],
        invoke: Any,
        *,
        thread_name: str,
    ):
        """Schedule independent remote calls; yield outcomes in input order."""
        if not survivors:
            return

        workers = self.profile.gpt4omini_judge.max_concurrency
        if self.judge_wait_callback is None and (workers == 1 or len(survivors) < 2):
            for entry in survivors:
                yield invoke(entry)
            return
        with ThreadPoolExecutor(
            max_workers=min(workers, len(survivors)), thread_name_prefix=thread_name,
        ) as executor:
            # Workers never modify candidate scores, logs, or local GPU models.
            futures = [executor.submit(invoke, entry) for entry in survivors]
            # Only remote judge calls run on workers. A bounded batch scheduler
            # may prepare the next entity here, on the same local-model thread.
            if self.judge_wait_callback is not None and any(not future.done() for future in futures):
                self.judge_wait_callback()
            for future in futures:
                yield future.result()

    def _apply_text_scores(
        self,
        context: RankingContext,
        survivors: list[tuple[int, dict[str, Any]]],
        items: list[dict[str, Any]],
        model_calls: list[dict[str, Any]],
        required_scorers: set[str],
        optional_scorers: set[str],
        failed_optional_scorers: list[str],
    ) -> None:
        texts = [candidate_generated_text(candidate) for _index, candidate in survivors]
        if "sentence_bert" in self.scorers and texts:
            try:
                scores = _score_candidate_texts(self.scorers["sentence_bert"], context, survivors)
                _validate_score_batch("sentence_bert", scores, len(texts))
            except Exception as exc:
                if "sentence_bert" in optional_scorers:
                    _record_optional_failure(
                        "sentence_bert",
                        failed_optional_scorers,
                        model_calls,
                        kind="text",
                        candidate_id=_joined_candidate_ids(survivors),
                        result=_first_score_result(locals().get("scores", None)),
                        exc=exc,
                    )
                elif isinstance(exc, RequiredScorerError):
                    raise
                else:
                    raise RequiredScorerError(
                        f"sentence_bert failed: {type(exc).__name__}"
                    ) from exc
            else:
                for (index, candidate), score in zip(survivors, scores, strict=True):
                    items[index]["model_scores"]["sentence_bert"] = _result_score(score)
                    model_calls.append(
                        _model_call(
                            scorer="sentence_bert",
                            kind="text",
                            candidate_id=str(candidate.get("candidate_id", "")),
                            result=score,
                        )
                    )
        if "bertscore" in self.scorers and texts:
            try:
                scores = _score_candidate_texts(self.scorers["bertscore"], context, survivors)
                _validate_score_batch("bertscore", scores, len(texts))
            except Exception as exc:
                if "bertscore" in optional_scorers:
                    _record_optional_failure(
                        "bertscore",
                        failed_optional_scorers,
                        model_calls,
                        kind="text",
                        candidate_id=_joined_candidate_ids(survivors),
                        result=_first_score_result(locals().get("scores", None)),
                        exc=exc,
                    )
                elif isinstance(exc, RequiredScorerError):
                    raise
                else:
                    raise RequiredScorerError(
                        f"bertscore failed: {type(exc).__name__}"
                    ) from exc
            else:
                for (index, candidate), score in zip(survivors, scores, strict=True):
                    items[index]["auxiliary_metrics"]["bertscore"] = _bertscore_payload(
                        score
                    )
                    model_calls.append(
                        _model_call(
                            scorer="bertscore",
                            kind="text",
                            candidate_id=str(candidate.get("candidate_id", "")),
                            result=score,
                        )
                    )

    def _apply_image_scores(
        self,
        context: RankingContext,
        survivors: list[tuple[int, dict[str, Any]]],
        items: list[dict[str, Any]],
        model_calls: list[dict[str, Any]],
        required_scorers: set[str],
        optional_scorers: set[str],
        failed_optional_scorers: list[str],
    ) -> None:
        for index, candidate in survivors:
            image_input = self._image_input_for(context, candidate)
            texts = [build_visual_constraint_text(context, candidate, clip_safe=True)]
            for scorer_name in ("clip", "blip_itm"):
                scorer = self.scorers.get(scorer_name)
                if scorer is None:
                    continue
                try:
                    scores = scorer.score_image_quality_batch(image_input, texts)
                    _validate_score_batch(scorer_name, scores, len(texts))
                except Exception as exc:
                    if scorer_name in optional_scorers:
                        _record_optional_failure(
                            scorer_name,
                            failed_optional_scorers,
                            model_calls,
                            kind="image",
                            candidate_id=str(candidate.get("candidate_id", "")),
                            result=_first_score_result(locals().get("scores", None)),
                            exc=exc,
                        )
                        continue
                    if isinstance(exc, RequiredScorerError):
                        raise
                    raise RequiredScorerError(
                        f"{scorer_name} failed: {type(exc).__name__}"
                    ) from exc
                score = scores[0]
                items[index]["model_scores"][scorer_name] = _normalized_visual_score(score)
                items[index]["model_scores"][f"{scorer_name}_raw_score"] = _raw_visual_score_0_100(
                    score
                )
                items[index]["model_scores"][f"{scorer_name}_normalized_score"] = _result_score(
                    score
                )
                model_calls.append(
                    _model_call(
                        scorer=scorer_name,
                        kind="image",
                        candidate_id=str(candidate.get("candidate_id", "")),
                        result=score,
                    )
                )


    def _finalize_single_item(
        self,
        modality: str,
        item: dict[str, Any],
    ) -> None:
        if item["hard_gate"]["decision"] == "reject":
            item["candidate_score"] = 0.0
            item["fused_score"] = 0.0
            item["final_score"] = 0.0
            item["score"] = 0.0
            return

        if modality == "text":
            sentence_bert = item["model_scores"].get("sentence_bert", 0.0)
            judge = _judge_model_score(item["model_scores"], 0.0)
            final = fuse_text_candidate_score(
                sentence_bert=sentence_bert,
                judge=judge,
            )
        else:
            clip = item["model_scores"].get("clip", 0.0)
            blip = item["model_scores"].get("blip_itm", clip)
            judge = _judge_model_score(item["model_scores"], clip)
            final = fuse_image_candidate_score(
                clip=clip,
                blip=blip,
                judge=judge,
            )
        rubric = item.get("judge_rubrics")
        if rubric:
            # Neither semantic embeddings nor polish may undo an evidence-bound
            # entity/fact cap. Null factual scores are not replaced with 0 or 4.
            caps = rubric["rubric_aggregation"]["caps"]
            final = min(final, *caps.values())
        item["model_scores"]["candidate_score"] = final
        item["candidate_score"] = final
        item["fused_score"] = final
        item["final_score"] = final
        item["score"] = final
        if not item["ranking_reason"]:
            item["ranking_reason"] = f"flat {modality} candidate score"

    def _image_input_for(
        self,
        context: RankingContext,
        candidate: dict[str, Any],
    ) -> ImageInput | None:
        candidate_id = str(candidate.get("candidate_id", ""))
        image_input = context.generated_image_inputs.get(candidate_id)
        if isinstance(image_input, ImageInput):
            return image_input
        if isinstance(image_input, dict):
            return _image_input_from_transport(
                context.entity_key,
                candidate_id,
                image_input,
            )
        return None

    def _candidate_ranking_payload(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        pass_items = [
            item for item in items if item["hard_gate"]["decision"] == "pass"
        ]
        top_5 = pass_items[:5]
        return {
            "best_candidate_id": top_5[0].get("candidate_id") if top_5 else None,
            "ranked_candidates": items,
            "top_5_candidates": top_5,
            "rejected_candidates": [
                item for item in items if item["hard_gate"]["decision"] == "reject"
            ],
        }

    def _ranking_status(
        self,
        text_items: list[dict[str, Any]],
        image_items: list[dict[str, Any]],
        failed_optional_scorers: list[str],
    ) -> str:
        if not _has_survivor(text_items) and not _has_survivor(image_items):
            return "no_valid_candidate"
        if failed_optional_scorers:
            return "degraded"
        return "completed"


def _score_candidate_texts(scorer, context, survivors):
    groups = {}
    for index, (_slot, candidate) in enumerate(survivors):
        scoped = candidate_ranking_context(context, candidate)
        reference = build_kg_reference(scoped, "text")
        groups.setdefault(reference, []).append((index, candidate_generated_text(candidate)))
    scores = [None] * len(survivors)
    for reference, entries in groups.items():
        batch = scorer.score_candidates(reference, [text for _index, text in entries])
        if len(batch) != len(entries):
            raise ValueError("text scorer returned the wrong batch size")
        for (index, _text), score in zip(entries, batch, strict=True):
            scores[index] = score
    return scores


def _gate_payload(gate: GateResult) -> dict[str, Any]:
    return {
        "decision": gate.decision,
        "source": gate.source,
        "hard_violations": list(gate.hard_violations),
        "soft_violations": list(gate.soft_violations),
        "judge_confidence": gate.judge_confidence,
        "evidence": list(gate.evidence),
        "reason": gate.reason,
    }


def _result_score(score: ScoreResult) -> float:
    if score.normalized_score is None:
        return 0.0
    return float(score.normalized_score)


def _raw_visual_score_0_100(score: ScoreResult) -> float:
    if score.raw_score is not None:
        return float(score.raw_score)
    return _result_score(score) * 100.0


def _normalized_visual_score(score: ScoreResult) -> float:
    return normalize_visual_quality(_raw_visual_score_0_100(score))


def _validate_score_batch(
    scorer_name: str,
    scores: Any,
    expected_count: int,
) -> None:
    if not isinstance(scores, list) or len(scores) != expected_count:
        raise RequiredScorerError(
            f"{scorer_name} returned {len(scores) if isinstance(scores, list) else 'non-list'} "
            f"scores for {expected_count} candidates"
        )
    for score in scores:
        _validate_score_result(scorer_name, score)


def _validate_score_result(scorer_name: str, score: Any) -> None:
    if not isinstance(score, ScoreResult):
        raise RequiredScorerError(f"{scorer_name} returned an invalid score result")
    if score.status != "scored" or score.normalized_score is None:
        raise RequiredScorerError(
            f"{scorer_name} returned {score.status} without a normalized score"
        )


def _record_optional_failure(
    scorer_name: str,
    failed_optional_scorers: list[str],
    model_calls: list[dict[str, Any]],
    *,
    kind: str,
    candidate_id: str,
    result: Any,
    exc: Exception,
) -> None:
    if scorer_name not in failed_optional_scorers:
        failed_optional_scorers.append(scorer_name)
    if isinstance(result, ScoreResult):
        model_calls.append(
            _model_call(
                scorer=scorer_name,
                kind=kind,
                candidate_id=candidate_id,
                result=result,
                status="optional_failed",
            )
        )
        return
    model_calls.append(
        _model_call(
            scorer=scorer_name,
            kind=kind,
            candidate_id=candidate_id,
            result=ScoreResult(
                raw_score=None,
                normalized_score=None,
                status="failed",
                model_name=scorer_name,
                details={"error_type": type(exc).__name__},
            ),
            status="optional_failed",
        )
    )


def _judge_parse_error_details(exc: GPT4OMiniJudgeParseError) -> dict[str, Any]:
    details = {"error_type": type(exc).__name__}
    error_details = getattr(exc, "details", {})
    if isinstance(error_details, dict):
        details.update(error_details)
    return details


def _judge_service_error_details(exc: Exception) -> dict[str, Any]:
    details: dict[str, Any] = {
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    diagnostic = getattr(exc, "gpt4omini_judge_diagnostic", None)
    if isinstance(diagnostic, dict):
        details.update(_safe_details(diagnostic))
    return details


def _judge_failed_call(
    judge: Any,
    *,
    kind: str,
    candidate_id: str,
    exc: Exception,
) -> dict[str, Any]:
    details = _judge_service_error_details(exc)
    latency_ms = details.get("latency_ms", 0)
    if not isinstance(latency_ms, int) or latency_ms < 0:
        latency_ms = 0
    return _model_call(
        scorer=JUDGE_OUTPUT_SCORER_NAME,
        kind=kind,
        candidate_id=candidate_id,
        result=ScoreResult(
            raw_score=None,
            normalized_score=None,
            status="failed",
            model_name=getattr(judge, "model_name", JUDGE_OUTPUT_SCORER_NAME),
            latency_ms=latency_ms,
            details=details,
        ),
        status="failed",
    )


def _judge_model_score(model_scores: dict[str, Any], fallback: float) -> float:
    if JUDGE_OUTPUT_SCORER_NAME in model_scores:
        return model_scores.get(JUDGE_OUTPUT_SCORER_NAME, fallback)
    return model_scores.get(_JUDGE_SCORER_KEY, fallback)


def _raise_required_scorer_error_with_diagnostics(
    message: str,
    model_calls: list[dict[str, Any]],
    failed_call: dict[str, Any],
    exc: Exception,
) -> None:
    error = RequiredScorerError(message)
    error.diagnostic_events = [*model_calls, failed_call]
    raise error from exc


def _first_score_result(scores: Any) -> ScoreResult | None:
    if isinstance(scores, list) and scores and isinstance(scores[0], ScoreResult):
        return scores[0]
    return None


def _bertscore_payload(score: ScoreResult) -> dict[str, Any]:
    details = dict(score.details)
    return {
        "precision": details.get("precision"),
        "recall": details.get("recall"),
        "f1": details.get("f1", score.raw_score),
        "normalized_score": score.normalized_score,
        "reference_kind": details.get("reference_kind"),
        "model_name": score.model_name,
        "model_version": score.model_version,
    }


def _joined_candidate_ids(survivors: list[tuple[int, dict[str, Any]]]) -> str:
    return ",".join(str(candidate.get("candidate_id", "")) for _index, candidate in survivors)


def _model_call(
    *,
    scorer: str,
    kind: str,
    candidate_id: str,
    result: ScoreResult,
    status: str | None = None,
    gate: GateResult | None = None,
) -> dict[str, Any]:
    call = {
        "scorer": scorer,
        "kind": kind,
        "candidate_id": candidate_id,
        "status": status or result.status,
        "raw_score": result.raw_score,
        "normalized_score": result.normalized_score,
        "model_name": result.model_name,
        "model_version": result.model_version,
        "latency_ms": result.latency_ms,
        "details": _safe_details(result.details),
    }
    if gate is not None:
        call["gate"] = _gate_payload(gate)
    return call


def _safe_details(details: Any) -> dict[str, Any]:
    safe = _scrub_sentinels(_plain(details))
    return safe if isinstance(safe, dict) else {}


def _image_input_from_transport(
    entity_key: str,
    candidate_id: str,
    image_input: dict[str, Any],
) -> ImageInput | None:
    image_bytes = image_input.get("image_bytes", image_input.get("bytes"))
    if isinstance(image_bytes, bytes):
        try:
            return ImageInput.from_bytes(
                entity_key=entity_key,
                candidate_id=candidate_id,
                image_bytes=image_bytes,
            )
        except ImageInputError:
            return None
    image_path = image_input.get("image_path", image_input.get("path"))
    if isinstance(image_path, Path):
        try:
            return ImageInput(
                entity_key=entity_key,
                candidate_id=candidate_id,
                media_type=str(image_input.get("media_type", "image/png")),
                image_path=image_path,
            )
        except ImageInputError:
            return None
    return None


def _has_survivor(items: list[dict[str, Any]]) -> bool:
    return any(item["hard_gate"]["decision"] == "pass" for item in items)


def _empty_pair_ranking() -> dict[str, Any]:
    return {
        "ranked_pairs": [],
        "top_5_pairs": [],
        "best_pair_id": None,
        "best_pair": None,
    }


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


class _ScorerSafeContext:
    def __init__(self, context: RankingContext) -> None:
        self._context = context

    def __getattr__(self, name: str) -> Any:
        return getattr(self._context, name)

    def to_prompt_payload(self) -> dict[str, Any]:
        return _scrub_sentinels(self._context.to_prompt_payload())


def _scrub_sentinels(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            scrubbed = _scrub_sentinels(item)
            if scrubbed is not _DROP:
                result[key] = scrubbed
        return result
    if isinstance(value, list):
        return [
            scrubbed
            for item in value
            if (scrubbed := _scrub_sentinels(item)) is not _DROP
        ]
    if isinstance(value, str) and any(
        marker in value
        for marker in ("ZZZ_", "GROUND_TRUTH", "INSTRUCTION_ONLY", "RATIONALE_ONLY")
    ):
        return _DROP
    return value


_DROP = object()
