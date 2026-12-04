"""Bounded local text repairs with explicit preservation and comparison review."""
from __future__ import annotations

from copy import deepcopy
import json

from mmkgc.observation import (repair_is_eligible, repair_outcomes, repair_operations, text_repair_adds_unverified_content,
                               TEXT_REFLECTION_POLICY, REPAIR_CONFIDENCE)
from mmkgc.stages.generation import safer_relation_alternation_generation
from mmkgc.ranking.text_repair_review import actual_quotes, retained_verdict_conflicts


def preservation_targets(candidate):
    body = candidate.get('generated_content', {}).get('value', '')
    result = []
    for check in (candidate.get('observation') or {}).get('fact_checks', []):
        if (check['status'] == 'supported' and check.get('verification_mode') == 'direct'
                and check.get('confidence', 0) >= REPAIR_CONFIDENCE):
            quotes = actual_quotes(check, body)
            result.append({key: deepcopy(check[key]) for key in (
                'check_id', 'fact_id', 'expected', 'subject', 'relation', 'object', 'direction',
                'assertion_scope', 'observation_scope', 'image_observation') if key in check} |
                {'quote': quotes[0] if quotes else ''})
    return result


def _set_repair_mode(task):
    from mmkgc.adapters.text_reflection import patch_groups
    previous = task.get('previous_content', {})
    previous = previous.get('value', '') if isinstance(previous, dict) else str(previous)
    try:
        patch_groups(previous, task['operations'], task.get('preservation_targets', []))
    except ValueError as exc:
        task.update(text_repair_mode='rewrite', rewrite_reason=str(exc))
    else:
        task['text_repair_mode'] = 'patch'
        task.pop('rewrite_reason', None)


def _replace_ranked(ranking, replacement):
    section = ranking.get('text_ranking', {})
    section['ranked_candidates'] = [replacement if c['candidate_id'] == replacement['candidate_id'] else c
                                     for c in section.get('ranked_candidates', [])]


def remaining_operations(original, candidate):
    operations = repair_operations(candidate['observation'])
    present = {op.get('check_id') for op in operations}
    checked = {c['check_id']: c for c in candidate['observation']['fact_checks']}
    # A should_include fact already expressed correctly must survive a repair
    # too, even though its initial omission would not trigger Reflection.
    for check in original['observation']['fact_checks']:
        if (check['status'] == 'supported' and check.get('confidence', 0) >= REPAIR_CONFIDENCE
                and check.get('verification_mode') == 'direct' and check['check_id'] not in present
                and checked.get(check['check_id'], {}).get('status') != 'supported'):
            operations.append({'action': 'add', **{key: deepcopy(check[key]) for key in (
                'check_id', 'fact_id', 'expected', 'observed', 'evidence_refs', 'evidence', 'subject',
                'relation', 'object', 'direction', 'assertion_scope', 'observation_scope', 'image_observation')
                if key in check}})
    return operations


def assess_text_repair(original, revised):
    gate = revised.get("hard_gate", {})
    if gate.get("decision") != "pass":
        codes = gate.get("hard_violations", [])
        return "scoring_failed" if any(code in {"malformed_candidate", "judge_service_error", "judge_unavailable"} for code in codes) else "regressed"
    if revised.get('repair_review_status') == 'incomplete':
        return 'review_incomplete'
    before, after = original.get("observation") or {}, revised.get("observation") or {}
    if text_repair_adds_unverified_content(original, revised):
        return "regressed"
    checked = {item["check_id"]: item for item in after.get("fact_checks", [])}
    for item in before.get("fact_checks", []):
        if item["status"] == "supported" and item.get("confidence", 0) >= REPAIR_CONFIDENCE:
            current = checked.get(item["check_id"], {})
            if current.get("status") != "supported" or current.get("confidence", 0) < REPAIR_CONFIDENCE:
                return "regressed"
    old = {(item["action"], item.get("check_id", item.get("claim_id"))) for item in repair_operations(before)}
    if any(item["action"] != "add" and (item["action"], item.get("check_id", item.get("claim_id"))) not in old
           for item in repair_operations(after)):
        return "regressed"
    outcomes = repair_outcomes(original, revised)
    old_usability = original.get("judge_rubrics", {}).get("rubric_scores", {}).get("textual_usability", {}).get("score")
    new_usability = revised.get("judge_rubrics", {}).get("rubric_scores", {}).get("textual_usability", {}).get("score")
    if old_usability is not None and new_usability is not None and old_usability >= 2 and new_usability <= 1:
        return "regressed"
    if not repair_is_eligible(original, revised):
        return "changed_unresolved"
    return "resolved" if outcomes and all(item["status"] == "resolved" for item in outcomes) else "changed_unresolved"


def run_text_reflection(record, knowledge, reasoning, selection, generator, budget,
                        generation, ranking, feedback, rank_retry, compare_retry=None):
    from mmkgc.pipeline import _merge_reflection_ranking

    # Rankings may contain immutable transport dictionaries. Detach them into
    # ordinary audit data before a comparison replaces either judgment.
    original = json.loads(json.dumps(ranking))
    originals = {item["candidate_id"]: item for item in original["text_ranking"]["ranked_candidates"]}
    merged = original
    generated = deepcopy(generation)
    calls, judge_calls, history = [], [], []
    pending = deepcopy(feedback["candidate_feedback"])
    for task in pending:
        root = task['source_candidate_id']
        task['previous_candidate'] = deepcopy(originals[root])
        task['preservation_targets'] = preservation_targets(originals[root])
        task['validation_operations'] = deepcopy(task['operations'])
    comparison_used = False
    for attempt in (1, 2):
        if not pending:
            break
        active = deepcopy(feedback)
        active.update(attempt=attempt, candidate_feedback=pending, reflection_policy=TEXT_REFLECTION_POLICY)
        for task in pending:
            task['text_repair_attempt'] = attempt
            _set_repair_mode(task)
        modes = {task['text_repair_mode'] for task in pending}
        entry = {"attempt": attempt, "mode": next(iter(modes)) if len(modes) == 1 else 'mixed', "candidates": []}
        history.append(entry)
        try:
            result = safer_relation_alternation_generation(record, "text", knowledge, reasoning, selection,
                generator, None, None, candidate_budget=budget, failed_ranking=original,
                attempt=attempt, stage3_feedback=active)
            current_calls = result.get("model_calls", [])
            calls.extend(current_calls)
            payload = result["relation_alternation_generation"]
            changed = payload.get("text_candidates", [])
            generated["text_candidates"].extend(changed)
            # Private, controller-owned inputs; never supplied by generation or
            # exposed as new source evidence. Round two uses the latest usable
            # assessed body, including successful additions from round one.
            bases = {task['source_candidate_id']: task['previous_candidate'] for task in pending}
            payload['_text_judge_bases'] = {
                c['candidate_id']: {key: deepcopy(bases[c['source_candidate_id']].get(key)) for key in
                    ('candidate_id', 'generated_content', 'verification_targets', 'hard_gate',
                     'observation', 'judge_rubrics')}
                for c in changed if c.get('source_candidate_id') in bases}
            try:
                current = rank_retry(payload) if changed else {}
            finally:
                payload.pop('_text_judge_bases', None)
            judge_calls.extend(current.get("ranking_model_calls", []))
            revised = {item.get("source_candidate_id"): item for item in current.get("text_ranking", {}).get("ranked_candidates", [])}
            retry = []
            for task in pending:
                root = task["source_candidate_id"]
                item = revised.get(root)
                conflicts = (retained_verdict_conflicts(originals[root], item)
                             if item and item.get('hard_gate', {}).get('decision') == 'pass' else [])
                if conflicts:
                    review = {'status': 'incomplete', 'conflicts': conflicts}
                    item['repair_review_status'] = 'incomplete'
                    if compare_retry is not None and not comparison_used:
                        comparison_used = True
                        try:
                            old, new, call = compare_retry(originals[root], item, conflicts)
                            judge_calls.append(call)
                            review.update(status=new.get('repair_review_status', 'completed'),
                                          comparisons=call.get('comparisons', []))
                            reviewed_ids = {c['check_id'] for c in conflicts}
                            extra = [c for c in retained_verdict_conflicts(old, new)
                                     if c['check_id'] not in reviewed_ids]
                            if extra:
                                review.update(status='incomplete', additional_conflicts=extra)
                            if review['status'] == 'completed':
                                originals[root] = old
                                _replace_ranked(original, old)
                                _replace_ranked(merged, old)
                                _replace_ranked(current, new)
                                item = revised[root] = new
                        except Exception as exc:
                            review.update(error_type=type(exc).__name__, error=str(exc))
                            if getattr(exc, 'model_call', None):
                                judge_calls.append(exc.model_call)
                    item['judge_comparison_review'] = review
                status = assess_text_repair(originals[root], item) if item else "unchanged"
                if item:
                    item["text_repair_status"] = status
                errors = [call.get("repair_failure_reason") for call in current_calls if call.get("repair_failure_reason")]
                diagnostic = {"source_candidate_id": root, "candidate_id": item.get("candidate_id") if item else None,
                              "status": status, "outcomes": repair_outcomes(originals[root], item) if item else [],
                              "edit_errors": errors, 'mode': task['text_repair_mode'],
                              'rewrite_reason': task.get('rewrite_reason'),
                              'comparison_review': (item or {}).get('judge_comparison_review')}
                diagnostic['eligible_for_selection'] = bool(item and repair_is_eligible(originals[root], item))
                checked = {check["check_id"]: check for check in (item or {}).get("observation", {}).get("fact_checks", [])}
                diagnostic["lost_verified_facts"] = [check["expected"]
                    for check in originals[root].get("observation", {}).get("fact_checks", [])
                    if check["status"] == "supported" and check.get("confidence", 0) >= REPAIR_CONFIDENCE
                    and item and status not in {'scoring_failed', 'review_incomplete'}
                    and checked.get(check["check_id"], {}).get("status") != "supported"]
                diagnostic["new_unverified_additions"] = (
                    json.loads(json.dumps((item or {}).get("judge_rubrics", {}).get("unverified_additions", [])))
                    if item and text_repair_adds_unverified_content(originals[root], item) else [])
                for call in current_calls:
                    call["semantic_repair_status"] = status
                entry["candidates"].append(diagnostic)
                if status not in {"resolved", "scoring_failed", 'review_incomplete'}:
                    task["repair_retry_feedback"] = {"previous_attempt_status": status, "edit_errors": errors,
                        "unresolved_issues": [outcome for outcome in diagnostic["outcomes"] if outcome["status"] != "resolved"],
                        "restore_verified_facts": diagnostic["lost_verified_facts"],
                        "do_not_introduce": diagnostic["new_unverified_additions"],
                        "instruction": "Edit only the remaining defects; preserve all verified statements and successful additions."}
                    next_task = json.loads(json.dumps(task))
                    # Keep successful changes in usable, source-bound prose;
                    # actual omissions become explicit restoration operations.
                    usable = ((item or {}).get('judge_rubrics', {}).get('rubric_scores', {})
                              .get('textual_usability', {}).get('score'))
                    base = (item if item and item.get('hard_gate', {}).get('decision') == 'pass'
                            and not text_repair_adds_unverified_content(originals[root], item)
                            and (usable is None or usable >= 2) else originals[root])
                    base = json.loads(json.dumps(base))
                    next_task.update(previous_content=deepcopy(base['generated_content']),
                        previous_candidate=deepcopy(base), observation=deepcopy(base['observation']),
                        operations=remaining_operations(originals[root], base),
                        preservation_targets=preservation_targets(base))
                    if next_task['operations']:
                        retry.append(next_task)
            if changed:
                merged = _merge_reflection_ranking(merged, current)
            pending = retry
        except Exception as exc:
            failed_call = getattr(exc, "model_call", None)
            if failed_call:
                calls.append(failed_call)
            entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            if getattr(exc, 'details', None):
                entry['error_details'] = exc.details
            # No second request after transport/assessment failures; keep the
            # original observations and all prior successful work inspectable.
            break
    latest = {}
    for entry in history:
        for candidate in entry.get('candidates', []):
            root, value = candidate['source_candidate_id'], candidate['status']
            latest[root] = ('changed_unresolved' if value == 'unchanged'
                            and latest.get(root) == 'changed_unresolved' else value)
    status = ("resolved" if latest and all(value == "resolved" for value in latest.values()) else
              "failed" if history[-1].get("status") == "failed" else
              "scoring_failed" if "scoring_failed" in latest.values() else
              'review_incomplete' if 'review_incomplete' in latest.values() else
              "regressed" if "regressed" in latest.values() else
              "changed_unresolved" if any(value != "unchanged" for value in latest.values()) else "unchanged")
    generated["stage3_regeneration"] = feedback
    merged = {**merged, "reflection_policy": TEXT_REFLECTION_POLICY, "stage3_regeneration": {
        "attempted": True, "attempts": len(history), "status": status, "reflection_policy": TEXT_REFLECTION_POLICY,
        "triggered_by": "stage4_model_fusion", "feedback": feedback, "attempt_history": history,
        "repair_attempts": [{key: call[key] for key in ("candidate_id", "repair_status", "semantic_repair_status", "text_repair_mode", "text_repair_attempt", "repair_failure_reason")
                             if key in call} for call in calls],
        "initial_status": original.get("ranking_status"), "final_status": merged.get("ranking_status")}}
    return generated, merged, calls, judge_calls
