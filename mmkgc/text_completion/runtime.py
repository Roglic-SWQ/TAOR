"""Bounded text generation/scoring overlap with one local-model/writer thread."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import threading

from mmkgc.stages.generation import relation_alternation_generation
from mmkgc.ranking.contracts import ScoreResult, GateResult
from mmkgc.ranking.scorers.gpt4omini_judge import TextJudgeResult, build_text_judge_prompt
from mmkgc.text_completion.adapters import TextCompletionKnowledgePlanner, TextCompletionRelationPlanner
from mmkgc.text_completion.cache import ValidatedTextCache
from mmkgc.adapters.qwen import QwenLocalTextGenerator
from mmkgc.generation_prompts import TEXT_PROMPT_VERSION
from mmkgc.stages.text_duplicates import normalized_words


class CachedTextRepairGenerator(QwenLocalTextGenerator):
    """A scoring retry replays an already completed factual repair, with its audit."""
    def __init__(self, *args, cache, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = cache

    def generate(self, record_label, entity_type, relation, angle, facts, *, generation_context=None):
        label = record_label
        context = generation_context or {}
        if not context.get("regeneration_feedback"):
            return super().generate(label, entity_type, relation, angle, facts, generation_context=context)
        source = {"policy": "text_reflection_cache_v5", "prompt_version": TEXT_PROMPT_VERSION,
            "model": self.config.model_name,
            "endpoint": self.config.base_url, "label": label, "entity_type": entity_type,
            "relation": relation, "angle": angle, "facts": facts, "context": context}
        cached = self.cache.get("text_repairs", source)
        if cached is not None:
            call = deepcopy(cached["call"])
            call.update(cache_hit=True, latency_ms=0, sampling_attempts=[])
            self._record_call(call)
            return cached["text"]
        text = super().generate(label, entity_type, relation, angle, facts, generation_context=context)
        call = self.consume_last_call("", "")
        if call is not None:
            previous = context["regeneration_feedback"].get("previous_content", {})
            previous = previous.get("value", "") if isinstance(previous, dict) else str(previous)
            unchanged = bool(previous) and normalized_words(text) == normalized_words(previous)
            call["repair_status"] = "unchanged" if unchanged else "changed"
            self._record_call(call)
            if not unchanged:
                self.cache.put("text_repairs", source, {"text": text, "call": call})
                self.cache.flush()
        return text


class CachedTextJudge:
    """Reuse parsed judgments only for identical prompts, candidates and targets."""
    def __init__(self, judge, cache):
        self.judge, self.cache = judge, cache
        self.model_name = judge.model_name

    def __getattr__(self, name):
        return getattr(self.judge, name)

    def judge_text(self, context, candidate):
        client_config = getattr(getattr(self.judge, "client", None), "config", None)
        source = {"policy": "text_judge_scope_cache_v5", "model": self.model_name,
                  "endpoint": getattr(client_config, "base_url", None),
                  "prompt": build_text_judge_prompt(context, candidate, use_rubrics=self.judge.use_rubrics),
                  "candidate_id": candidate.get("candidate_id"), "entity_key": context.entity_key,
                  "verification_targets": candidate.get("verification_targets"),
                  "repair_targets": candidate.get("repair_targets")}
        cached = self.cache.get("judgments", source)
        if cached is not None:
            gate = {**cached["gate"], **{key: tuple(cached["gate"].get(key, []))
                                      for key in ("hard_violations", "soft_violations", "evidence")}}
            score = {**cached["score"], "latency_ms": 0,
                     "details": {**cached["score"].get("details", {}), "text_completion_cache_hit": True}}
            return TextJudgeResult(score=ScoreResult(**score), gate=GateResult(**gate),
                                   observation=cached.get("observation"))
        result = self.judge.judge_text(context, candidate)
        if result.score.status == "scored":
            self.cache.put("judgments", source, asdict(result))
        return result


def install_text_runtime(pipeline, cache_dir):
    """Opt in only the text job; local model objects and weights are reused."""
    cache = ValidatedTextCache(cache_dir)
    old = pipeline.knowledge_planner
    planner = TextCompletionKnowledgePlanner(old.config, timeout_seconds=old.timeout_seconds,
        knowledge_stage_timeout_seconds=old.knowledge_stage_timeout_seconds,
        dataset_root=old.dataset_root, cache=cache)
    planner.max_knowledge_repairs = old.max_knowledge_repairs
    pipeline.knowledge_planner = planner
    old_text = pipeline.text_generator
    pipeline.text_generator = CachedTextRepairGenerator(old_text.config, timeout_seconds=old_text.timeout_seconds,
                                                        cache=cache)
    old = pipeline.relation_planner
    pipeline.relation_planner = TextCompletionRelationPlanner(old.config,
        timeout_seconds=old.timeout_seconds, max_contract_repairs=old.max_contract_repairs,
        max_transport_retries=old.max_transport_retries, retry_backoff_seconds=old.retry_backoff_seconds,
        stage_timeout_seconds=old.stage_timeout_seconds, max_selected_facts=old.max_selected_facts,
        selection_schema=old.selection_schema)
    engine = pipeline.ranking_engine
    if engine is None and pipeline.skip_stage4:
        return cache
    engine.profile = replace(engine.profile, gpt4omini_judge=replace(engine.profile.gpt4omini_judge,
                                                                           max_concurrency=3))
    engine.scorers["gpt4omini_judge"] = CachedTextJudge(engine.scorers["gpt4omini_judge"], cache)
    return cache


def generate_text_candidates(pipeline, prepared):
    if prepared.missing_mode != "text":
        raise ValueError("Text completion runtime requires a text entity")
    return relation_alternation_generation(prepared.record, "text", prepared.knowledge, prepared.reasoning,
        prepared.selection, pipeline.text_generator, None, None,
        candidate_budget=pipeline.generation_budget("text"))


def clear_text_call_history(pipeline):
    # PreparedEntity and generation_result already own their calls. Clearing a
    # history list never changes those detached lists or another entity's state.
    for name in ("semantic_planner", "knowledge_planner", "relation_planner", "evidence_reranker"):
        calls = getattr(getattr(pipeline, name, None), "calls", None)
        if isinstance(calls, list):
            calls.clear()
    generator = getattr(pipeline, "text_generator", None)
    state = getattr(generator, "_call_state", None)
    if state is not None:
        state.pending = []
        state.metadata = {}


def run_text_queue(rows, engine, generate, score, persist, failure):
    """One current + one prefetched entity. Workers only execute remote Judge calls.

    generate must durably checkpoint candidates before returning; score cannot
    trigger another entity's scoring. All callbacks and writes run on this
    caller thread, including exceptional paths and the final writer callback.
    """
    caller = threading.get_ident()
    source = iter(rows)
    pending = None
    exhausted = False
    prefetch_attempted = False
    previous_callback = engine.judge_wait_callback
    stats = {"max_inflight_entities": 2, "peak_inflight_entities": 0, "prefetched_entities": 0}

    def next_entry(inflight):
        nonlocal exhausted
        if threading.get_ident() != caller:
            raise RuntimeError("Text scheduler callbacks must run on the single writer thread")
        try:
            row = next(source)
        except StopIteration:
            exhausted = True
            return None
        stats["peak_inflight_entities"] = max(stats["peak_inflight_entities"], inflight)
        try:
            return generate(row)
        except Exception as exc:
            failure(row, exc, "generation")
            return None

    def prefetch():
        nonlocal pending, prefetch_attempted
        if pending is not None or exhausted or prefetch_attempted:
            return
        # A reflection round cannot start a third entity. A failed prefetch is
        # recorded once and retried on the next pass, outside the current score.
        prefetch_attempted = True
        pending = next_entry(2)
        if pending is not None:
            stats["prefetched_entities"] += 1

    engine.judge_wait_callback = prefetch
    try:
        while pending is not None or not exhausted:
            current, pending = (pending, None) if pending is not None else (next_entry(1), None)
            if current is None:
                continue
            prefetch_attempted = False
            try:
                result = score(current)
                persist(current, result)
            except Exception as exc:
                failure(current["row"], exc, "scoring")
    finally:
        engine.judge_wait_callback = previous_callback
    return stats
