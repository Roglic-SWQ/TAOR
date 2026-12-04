"""Independent first drafts followed by bounded rewrites of definite copies."""
from copy import deepcopy

from mmkgc.stages.text_duplicates import analyze_text_duplicates
from mmkgc.stages.text_presentation import (
    MAX_TEXT_REWRITES, TEXT_PRESENTATION_POLICY, TextPresentationValidationError,
)


def independent_text_drafts(entries, prepare, *, source_facts, entity_label, request_budget):
    used, prepared, drafts = 0, [], []

    def request_draft(entry, feedback=None):
        nonlocal used
        try:
            base, calls = prepare(entry, feedback, request_budget - used)
            if not calls:
                calls = [{"stage": "stage3_generation", "modality": "text",
                    "candidate_id": base["candidate_id"], "status": "generated",
                    "generation_steps": ["text_describe"],
                    "response_text": base["generated_content"]["value"]}]
            error = None
        except TextPresentationValidationError as exc:
            base, error = None, str(exc)
            calls = [getattr(exc, "model_call", {"stage": "stage3_generation", "modality": "text",
                "candidate_id": f"text_{entry[0] + 1:03d}", "status": "failed", "error": error})]
        used += sum(max(1, len(call.get("sampling_attempts", []))) for call in calls)
        prepared.append((None, calls))
        return base, calls, error

    # Reserve each candidate's first sample before using any budget on rewrites.
    for entry in entries:
        if used >= request_budget:
            break
        drafts.append((entry, *request_draft(entry)))

    accepted_texts, accepted_ids = [], []
    for entry, base, calls, error in drafts:
        for attempt in range(MAX_TEXT_REWRITES + 1):
            text = base["generated_content"]["value"] if base else ""
            report = analyze_text_duplicates(text, accepted_texts,
                source_facts=source_facts(entry), entity_label=entity_label) if text.strip() else None
            reason = error or ("empty_text" if not text.strip() else
                report["reason"] if report["status"] == "duplicate" else None)
            duplicate_of = (accepted_ids[report["duplicate_index"]]
                            if report and report["status"] == "duplicate" else None)
            accepted = base is not None and reason is None
            exhausted = attempt == MAX_TEXT_REWRITES or used >= request_budget
            for call in calls:
                call.update(presentation_policy=TEXT_PRESENTATION_POLICY, presentation_attempt=attempt,
                    text_generation_mode="independent",
                    presentation_disposition="accepted" if accepted else
                        ("duplicate_skipped" if duplicate_of else "presentation_skipped") if exhausted else
                        ("duplicate_rewrite" if duplicate_of else "presentation_rewrite"))
                if report is not None:
                    call["text_duplicate_check"] = deepcopy(report)
                if reason:
                    call.update(duplicate_reason=reason, duplicate_of=duplicate_of)
            if accepted:
                base["metadata"].update(text_generation_mode="independent", presentation_rewrites=attempt,
                    text_body_rewrites=attempt, text_replans=0, presentation_attempt_budget=request_budget,
                    text_duplicate_check=deepcopy(report))
                accepted_texts.append(text)
                accepted_ids.append(base["candidate_id"])
                prepared.append((base, []))
                break
            if exhausted:
                break
            base, calls, error = request_draft(entry, {
                "attempt": attempt + 1, "reason": reason, "duplicate_of": duplicate_of,
                "rejected_texts": [text] if text else [],
                "instruction": "Write a complete new expression of every selected fact."})
    return prepared
