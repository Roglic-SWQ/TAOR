"""Replay saved selected facts through current Stage 3 without changing a completion job.

Example: python scripts/compare_text_generation.py --job outputs/<job> --output outputs/<check> --judge
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mmkgc.adapters.qwen import QwenLocalTextGenerator, load_qwen_config
from mmkgc.data import EntityRecord
from mmkgc.defaults import load_runtime_environment
from mmkgc.pipeline import PreparedEntity
from mmkgc.observation import observation_priority, repair_operations, repair_is_eligible
from mmkgc.ranking.context import build_ranking_context, candidate_ranking_context
from mmkgc.ranking.factory import _OpenAICompatibleCompletionClient
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
from mmkgc.stages.generation import (relation_alternation_generation, build_stage3_feedback,
                                    safer_relation_alternation_generation)
from mmkgc.stages.plan_context import ranking_knowledge

PROBLEM_IDS = (353, 867, 1303, 1509, 1602, 1618, 1625, 1635)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def metrics(generation):
    calls = generation.get("model_calls", [])
    responses = [call for call in calls]
    responses += [plan for call in calls for plan in call.get("plan_calls", [])]
    # Failed planning logs can contain the final response twice.
    unique = {}
    for call in responses:
        response = call.get("response", {})
        if response.get("usage"):
            unique[response.get("id") or (call.get("prompt", ""), call.get("response_text", ""))] = response["usage"]
    tokens = [usage.get("prompt_tokens", 0) for usage in unique.values()]
    candidates = generation["relation_alternation_generation"]["text_candidates"]
    return {"candidates": len(candidates), "three_candidates": len(candidates) == 3,
        "requests": sum(max(1, len(call.get("sampling_attempts", []))) for call in calls),
        "input_tokens_reported": sum(tokens),
        "mean_input_tokens_reported": round(sum(tokens) / len(tokens), 1) if tokens else None,
        "generation_latency_ms": sum(call.get("latency_ms", 0) for call in calls),
        "text_presentation_search": generation["relation_alternation_generation"].get("text_presentation_search", {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge", action="store_true", help="Use the configured semantic Judge on every accepted draft")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--extra-prepared", type=Path, action="append", default=[])
    parser.add_argument("--sampling-control", action="store_true", help="Also sample first two entities at temperature 0.7")
    parser.add_argument("--entity-id", type=int, action="append", default=[])
    parser.add_argument("--repair-one", action="store_true", help="Test one actionable defective draft per entity")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    load_runtime_environment(PROJECT)
    config = replace(load_qwen_config(PROJECT / "configs/qwen7b-mainline.yaml"), text_use_plan=False)
    sources = [args.job / "checkpoints" / f"{key}.json" for key in PROBLEM_IDS]
    sources += args.extra_prepared
    if args.entity_id:
        sources = [source for source in sources if int(source.stem) in args.entity_id]
    if args.limit:
        sources = sources[:args.limit]
    client_calls, call_lock = [], threading.Lock()

    class LoggedClient(_OpenAICompatibleCompletionClient):
        def _open_json_with_timeout(self, req):
            started = time.perf_counter()
            result = super()._open_json_with_timeout(req)
            with call_lock:
                client_calls.append({"usage": result.get("usage", {}),
                    "latency_ms": round((time.perf_counter() - started) * 1000)})
                save(args.output / "judge_requests.json", client_calls)
            return result

    judge_config = load_qwen_config(PROJECT / "configs/openai-gpt4o-mini-judge.yaml") if args.judge else None
    judge = (GPT4OMiniRankingJudge(LoggedClient(judge_config, timeout_seconds=120),
             model_name=judge_config.model_name, use_rubrics=True) if args.judge else None)
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index, source in enumerate(sources):
            raw = json.loads(source.read_text())
            raw["record"] = EntityRecord(**raw["record"])
            raw.pop("image_retrieval", None)  # Ignore the retired field in historical checkpoints.
            prepared = PreparedEntity(**raw)
            for temperature in ([config.text_temperature, .7] if args.sampling_control and index < 2
                                else [config.text_temperature]):
                destination = args.output / f"{source.stem}_t{temperature}.json"
                if destination.is_file():
                    results.append(json.loads(destination.read_text()))
                    continue
                started = time.perf_counter()
                print(json.dumps({"entity": prepared.record.entity_key, "temperature": temperature,
                                  "status": "generating"}, ensure_ascii=False), flush=True)
                generator = QwenLocalTextGenerator(replace(config, text_temperature=temperature), timeout_seconds=90)
                generation = relation_alternation_generation(prepared.record, "text", prepared.knowledge,
                    prepared.reasoning, prepared.selection, generator, None, candidate_budget=3)
                result = {"entity": prepared.record.entity_key, "source_checkpoint": str(source),
                    "temperature": temperature, "selected_fact_count": len(prepared.reasoning["supported_facts"]),
                    "generation": generation, "metrics": metrics(generation)}
                baseline = source.with_name(source.stem + "_generation.json")
                if baseline.is_file():
                    result["historical_metrics"] = metrics(json.loads(baseline.read_text())["generation"])
                save(destination, result)  # Durable drafts before remote scoring.
                if judge:
                    context = build_ranking_context(prepared.record.entity_key, prepared.record.label, "text",
                        prepared.record.existing_modalities, ranking_knowledge(prepared.knowledge, prepared.reasoning),
                        prepared.reasoning, generation, {})

                    def evaluate(candidate):
                        try:
                            return {"candidate_id": candidate["candidate_id"], **asdict(
                                judge.judge_text(candidate_ranking_context(context, candidate), dict(candidate)))}
                        except Exception as exc:
                            return {"candidate_id": candidate["candidate_id"], "error": str(exc)}

                    result["judgments"] = list(pool.map(evaluate, context.text_candidates))
                    if args.repair_one:
                        originals = {item["candidate_id"]: item for item in context.text_candidates}
                        defective = [{**originals[item["candidate_id"]],
                            "observation": item["observation"], "hard_gate": item["gate"],
                            "final_score": item["score"]["normalized_score"]}
                            for item in result["judgments"] if item.get("observation") and
                            repair_operations(item["observation"])]
                        if defective:
                            chosen = min(defective, key=observation_priority)
                            ranked = {"text_ranking": {"best_candidate_id": chosen["candidate_id"],
                                                      "ranked_candidates": [chosen]}}
                            feedback = build_stage3_feedback(ranked, attempt=1,
                                generation=generation["relation_alternation_generation"])
                            repaired = safer_relation_alternation_generation(prepared.record, "text", prepared.knowledge,
                                prepared.reasoning, prepared.selection, generator, None, candidate_budget=3,
                                failed_ranking=ranked, stage3_feedback=feedback)
                            repair = {"source_candidate_id": chosen["candidate_id"], "generation": repaired,
                                      "status": "unchanged", "eligible": False}
                            changed = repaired["relation_alternation_generation"]["text_candidates"]
                            if changed:
                                revised = changed[0]
                                repair_context = build_ranking_context(prepared.record.entity_key, prepared.record.label,
                                    "text", prepared.record.existing_modalities,
                                    ranking_knowledge(prepared.knowledge, prepared.reasoning), prepared.reasoning, repaired, {})
                                observation = asdict(judge.judge_text(
                                    candidate_ranking_context(repair_context, revised), dict(revised)))
                                repair.update(status="changed", judgment=observation,
                                    eligible=repair_is_eligible(chosen, {**revised,
                                        "observation": observation["observation"], "hard_gate": observation["gate"]}))
                            result["targeted_defective_draft_repair"] = repair
                result["wall_seconds"] = round(time.perf_counter() - started, 2)
                save(destination, result)
                results.append(result)
                save(args.output / "summary.json", [{key: value for key, value in item.items()
                    if key not in {"generation", "judgments"}} for item in results])
                print(json.dumps({key: result[key] for key in ("entity", "temperature", "metrics", "wall_seconds")},
                                 ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
