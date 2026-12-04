"""Opt-in text completion adapters; shared image adapters remain unchanged."""
from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
import json
import time
from urllib import error
from mmkgc.text_completion.context_budget import TextContextBudget, compact_stage1_prompt

from mmkgc.adapters.qwen import QwenLocalSemanticStagePlanner
from mmkgc.adapters.relation_planner import OpenAICompatibleRelationPlanner
from mmkgc.stages.semantic import KNOWLEDGE_REQUEST_CONTEXT
from mmkgc.stages.candidate_planning import parse_candidate_response
from mmkgc.plan_schema import FACT_SELECTION_SCHEMA
from mmkgc.stages.candidate_planning import apply_fact_selection
from mmkgc.text_completion.references import POLICY, TextReferenceBindings
from mmkgc.stages.modeling import KnowledgeResponseValidationError
from mmkgc.text_completion.image_observations import (
    CONTRACT, prompt_for_observations, observation_response, recover_observations, empty_response,
    identity_review_needed, foreign_title_hint,
)
from mmkgc.text_completion.image_facts import (
    IMAGE_FACT_POLICY, REVIEW_KIND, image_sources, review_triggers, review_prompt,
    apply_review, decode_review, without_unverified_claims, annotate_image_facts,
)

_BINDINGS = ContextVar("text_completion_reference_bindings", default=None)
_SELECTION_BINDINGS = ContextVar("text_completion_selection_bindings", default=None)
_PARTIAL_RESPONSE = ContextVar("text_completion_partial_response", default=None)


class TextCompletionKnowledgePlanner(QwenLocalSemanticStagePlanner):
    """Isolate original-image observations and audit their source support."""
    def __init__(self, *args, cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_cache = cache
        self.context_budget = TextContextBudget()
        self.isolate_text_image_failures = True

    def _targeted_knowledge_repair(self, inputs, response, errors):
        from mmkgc.adapters.text_completion_repair import targeted_observation_repair
        task = targeted_observation_repair(inputs, response, errors)
        return task if task is not None else super()._targeted_knowledge_repair(inputs, response, errors)

    def _refine(self, stage, record, missing_mode, deterministic, apply_response, **kwargs):
        if stage != "stage1_knowledge" or missing_mode != "text":
            return super()._refine(stage, record, missing_mode, deterministic, apply_response, **kwargs)
        from mmkgc.stages.triples import extraction_sources, extraction_key
        if deterministic.get("schema") in {"grounded_triples_v1", "grounded_triples_v2"} and not extraction_sources(deterministic):
            response = {"entity_profile": {"primary_type": "entity", "core_identity": record.label, "evidence_refs": []},
                        extraction_key(deterministic): [], "uncertain_aspects": []}
            result = apply_response(response)
            self.calls.append({"stage": stage, "entity_key": record.entity_key, "status": "program_preserved_graph",
                "policy": "no_modality_source_empty_extraction_v1", "response_text": json.dumps(response),
                "graph_fact_count": len(deterministic.get("fact_candidates", [])), "latency_ms": 0})
            return result
        context = KNOWLEDGE_REQUEST_CONTEXT.get() or {}
        images = [source for source in context.get("media_inputs", []) if source.modality == "image"]
        if len(images) > 1:
            return self._image_groups(stage, record, missing_mode, deterministic, context,
                                      [[image] for image in images], "image_source_isolation",
                                      "Extract each original independently before merging observations", **kwargs)
        return self._refine_bound(stage, record, missing_mode, deterministic, apply_response, **kwargs)

    def _image_groups(self, stage, record, missing_mode, deterministic, context, groups, status, reason, **kwargs):
        from mmkgc.adapters.image_batches import image_batch_input, merge_image_batches
        from mmkgc.stages.modeling import apply_knowledge_response
        results = []
        other = [source for source in context.get("media_inputs", []) if source.modality != "image"]
        self.calls.append({"stage": stage, "entity_key": record.entity_key, "status": status,
            "reason": reason, "child_original_refs": [[item.metadata["evidence_id"] for item in group] for group in groups],
            "latency_ms": 0})
        for group in groups:
            group_refs = {item.metadata["evidence_id"] for item in group}
            inputs = image_batch_input(deterministic, group_refs)
            child_context = {**context, "media_inputs": [*group, *other],
                "media_input_metadata": [{"modality": item.modality, **item.metadata} for item in [*group, *other]],
                "image_extraction_batch": {"policy": IMAGE_FACT_POLICY, "original_image_refs": sorted(group_refs)},
                "image_description_model_call_refs": {ref: value for ref, value in context.get("image_description_model_call_refs", {}).items()
                                                       if ref in group_refs},
                "media_description_model_call_refs": {ref: value for ref, value in context.get("media_description_model_call_refs", {}).items()
                                                       if ref in group_refs or ref in {"video", "audio"}}}
            token = KNOWLEDGE_REQUEST_CONTEXT.set(child_context)
            try:
                results.append(self._refine(stage, record, missing_mode, inputs,
                    lambda response, inputs=inputs: apply_knowledge_response(inputs, response), **kwargs))
            finally:
                KNOWLEDGE_REQUEST_CONTEXT.reset(token)
        result = merge_image_batches(deterministic, results)
        if result.get("image_modeling"):
            result["image_modeling"]["text_extraction_policy"] = "one_original_per_extraction"
        return result

    def _refine_bound(self, stage, record, missing_mode, deterministic, apply_response, **kwargs):
        if stage != "stage1_knowledge" or missing_mode != "text":
            return super()._refine(stage, record, missing_mode, deterministic, apply_response, **kwargs)
        source = {"policy": POLICY, "image_fact_policy": IMAGE_FACT_POLICY,
                  "model": self.config.model_name, "endpoint": self.config.base_url,
                  "inputs": deterministic}
        cached = self.text_cache.get("facts", source) if self.text_cache else None
        if cached is not None:
            # Re-run the full deterministic validator against today's originals;
            # a cache hit is not a bypass or a new evidence source.
            refined = apply_response(cached["response"])
            if image_sources(deterministic):
                annotate_image_facts(refined, deterministic, cached["image_fact_audit"])
            self.calls.append({"stage": stage, "entity_key": record.entity_key, "status": "cache_hit",
                "reference_policy": POLICY, "response_text": json.dumps(cached["response"]),
                "image_fact_audit": cached.get("image_fact_audit"), "latency_ms": 0})
            return refined
        bindings = TextReferenceBindings.from_input(deterministic) if deterministic.get("image_modeling") else None
        token = _BINDINGS.set(bindings)
        partial = self.text_cache.get("partial_fact_repairs", source) if self.text_cache and bindings else None
        partial_token = _PARTIAL_RESPONSE.set({"response": partial["response"], "used": False} if partial else None)
        accepted = {}
        latest = {}
        start = len(self.calls)

        def checked(response):
            latest["response"] = deepcopy(response)
            if isinstance(response, dict) and "observations" in response:
                audit = {"policy_version": IMAGE_FACT_POLICY, "contract": CONTRACT,
                         "status": "checked", "review_requests": 0}
                if identity_review_needed(deterministic, response):
                    canonical, audit = self._review_observation_identity(deterministic, response, bindings, audit)
                else:
                    canonical, decision = observation_response(deterministic, response, bindings)
                    audit.update(decision)
                audit["image_coverage"] = [{"original_image_ref": ref,
                    "status": "excluded_mismatch" if audit["image_match"]["status"] == "mismatched" else (
                        "identity_review_failed" if audit.get("identity_review", {}).get("status") == "failed" else (
                        "covered" if canonical["extracted_triples"] else "no_useful_facts")),
                    "reason": audit["image_match"]["reason"]} for ref in image_sources(deterministic)]
                result = apply_response(canonical)
                annotate_image_facts(result, deterministic, audit)
                accepted.update(response=deepcopy(canonical), image_fact_audit=audit)
                return result
            binding_errors = []
            try:
                canonical = bindings.decode_response(response) if bindings else response
            except KnowledgeResponseValidationError as exc:
                canonical, binding_errors = exc.canonical_response, exc.errors
            from mmkgc.stages.triples import triple_response_errors
            errors = [*binding_errors, *triple_response_errors(deterministic, canonical)]
            profile = canonical.get("entity_profile", {}) if isinstance(canonical, dict) else {}
            if isinstance(profile, dict) and profile.get("core_identity") != record.label:
                errors.append({"code": "profile_target_mismatch", "path": "/entity_profile",
                               "message": "Keep the exact supplied target; a different visible title indicates a mismatched image"})
            if errors:
                raise KnowledgeResponseValidationError(errors)
            # Validate structure and source binding before any optional review.
            result = apply_response(canonical)
            if image_sources(deterministic):
                canonical, audit = self._review_image_extraction(deterministic, canonical, bindings)
                result = apply_response(canonical)
                annotate_image_facts(result, deterministic, audit)
                accepted["image_fact_audit"] = audit
            accepted["response"] = deepcopy(canonical)
            return result

        try:
            result = super()._refine(stage, record, missing_mode, deterministic, checked, **kwargs)
            if (self.text_cache and "response" in accepted
                    and accepted.get("image_fact_audit", {}).get("status") not in {"failed", "budget_exhausted", "partial"}):
                self.text_cache.put("facts", source, accepted)
            return result
        except Exception as exc:
            # A local image failure cannot erase already known graph facts or
            # other views. Revalidate each retained row against its own source.
            from mmkgc.stages.semantic import SemanticStageParseError
            if image_sources(deterministic) and isinstance(exc, (ValueError, TimeoutError, error.URLError, SemanticStageParseError)):
                draft = latest.get("response", {})
                reason = f"{type(exc).__name__}: {exc}"
                if "observations" in draft:
                    canonical, audit = recover_observations(deterministic, draft, bindings, reason)
                else:
                    canonical = empty_response(deterministic, reason)
                    rejected = []
                    # Preserve legacy rows only after complete role/reference validation.
                    from mmkgc.stages.triples import triple_response_errors
                    identity = draft.get("entity_profile", {}).get("core_identity") if isinstance(
                        draft.get("entity_profile"), dict) else None
                    mismatch = identity not in (record.label, "E0", None)
                    rows = draft.get("extracted_triples", [])
                    for index, row in enumerate(rows if isinstance(rows, list) else []):
                        try:
                            if mismatch:
                                raise ValueError("Image profile identifies a different entity")
                            single = bindings.decode_response({**canonical, "extracted_triples": [row]}) if bindings else {
                                **canonical, "extracted_triples": [row]}
                            issues = triple_response_errors(deterministic, single)
                            if issues:
                                raise KnowledgeResponseValidationError(issues)
                            canonical["extracted_triples"].extend(single["extracted_triples"])
                        except ValueError as row_error:
                            rejected.append({"index": index, "observation": deepcopy(row),
                                             "errors": getattr(row_error, "errors", [{"message": str(row_error)}])})
                    suspicious, _ = review_triggers(deterministic, canonical)
                    canonical = without_unverified_claims(canonical, suspicious)
                    audit = {}
                    audit.update(status="partial", excluded_observations=rejected, recovery_reason=reason)
                audit.update(policy_version=IMAGE_FACT_POLICY, contract=CONTRACT, review_requests=audit.get("review_requests", 0))
                audit["image_coverage"] = [{"original_image_ref": ref,
                    "status": "covered" if any(ref in row["evidence_refs"] for row in canonical["extracted_triples"]) else (
                        "excluded_mismatch" if audit.get("image_match", {}).get("status") == "mismatched" else "extraction_failed"),
                    "reason": reason} for ref in image_sources(deterministic)]
                if self.text_cache and canonical["extracted_triples"]:
                    self.text_cache.put("partial_fact_repairs", source, {"response": draft,
                        "validated_triples": deepcopy(canonical["extracted_triples"]),
                        "validation_errors": deepcopy(getattr(exc, "errors", []))})
                result = apply_response(canonical)
                annotate_image_facts(result, deterministic, audit)
                result["semantic_refinement"] = {"stage": stage, "status": "partial", "reason": reason}
                accepted.update(response=deepcopy(canonical), image_fact_audit=audit)
                return result
            raise
        finally:
            _PARTIAL_RESPONSE.reset(partial_token)
            _BINDINGS.reset(token)
            for call in self.calls[start:]:
                call["entity_key"] = record.entity_key
                if bindings:
                    call["reference_bindings"] = bindings.audit()
                if "response" in accepted:
                    call["canonical_response_text"] = json.dumps(accepted["response"], ensure_ascii=False)
                if "image_fact_audit" in accepted:
                    call["image_fact_audit"] = deepcopy(accepted["image_fact_audit"])

    def _review_observation_identity(self, inputs, response, bindings, audit):
        """Reinspect only conflicting title evidence, sharing the entity deadline."""
        context = KNOWLEDGE_REQUEST_CONTEXT.get() or {}
        draft = deepcopy(response)
        audit = deepcopy(audit)
        audit["review_requests"] = 0
        payload = {"review_kind": "text_image_identity_review_v1", "target_modality": "text",
            "target_name": inputs["entity"]["label"], "rejected_match_draft": response["image_match"],
            "descriptions": [{"original_image_ref": item.get("original_image_ref"), "description": item["content"]}
                for item in inputs["evidence_catalog"] if item.get("modality") == "image"
                and isinstance(item.get("content"), str)],
            "response_template": {"status": "uncertain", "visible_title": "", "title_language": "unknown", "reason": ""}}
        prompt = ("Read the MAIN PRINTED TITLE in the attached original image. Return only status, "
            "visible_title, title_language, reason. Copy all title words. title_language is english, "
            "other, or unknown. Use matched for the readable target title, mismatched for a clearly "
            "different English work title, uncertain for unreadable or possibly localized foreign titles. "
            "A different language title alone cannot prove a different work. Do not return observations, "
            "profiles or input metadata. Ignore guesses in the supplied description. JSON only.\nINPUT_JSON:\n"
            + json.dumps(payload, ensure_ascii=False))
        try:
            if time.perf_counter() >= context.get("deadline", 0):
                raise TimeoutError("No Stage 1 time remains for title reinspection")
            audit["review_requests"] = 1
            raw = self._complete_prompt(prompt)
            attempts = context.get("call", {}).get("network_attempts", [])
            if time.perf_counter() >= context["deadline"] or (attempts and attempts[-1].get("finish_reason") == "length"):
                raise TimeoutError("Title reinspection timed out or was truncated")
            reviewed = parse_candidate_response(raw)
            language = reviewed.pop("title_language", "unknown")
            reported = deepcopy(reviewed)
            foreign_hint = foreign_title_hint(inputs)
            if reviewed.get("status") == "mismatched" and (language == "other" or foreign_hint):
                reviewed["status"] = "uncertain"
                reviewed["reason"] = "Foreign or unresolved title may be a localization. " + str(reviewed.get("reason", ""))
            draft["image_match"] = reviewed
            try:
                canonical, decision = observation_response(inputs, draft, bindings)
            except KnowledgeResponseValidationError as exc:
                # The title decision may be valid while one ordinary row is
                # still unsupported. Retain only independently checked rows.
                empty = {**deepcopy(draft), "observations": []}
                observation_response(inputs, empty, bindings)
                canonical, decision = recover_observations(inputs, draft, bindings, str(exc))
                audit["status"] = "partial"
            audit.update(decision, identity_review={"status": "checked", "response_text": raw,
                "title_language": language, "foreign_language_hint": foreign_hint, "reported_match": reported})
            return canonical, audit
        except (ValueError, TimeoutError, error.URLError) as exc:
            # A suspected wrong source stays quarantined until title review is complete.
            draft["image_match"] = {"status": "uncertain", "visible_title": "", "reason": str(exc)}
            rejected = deepcopy(draft["observations"])
            draft["observations"] = []
            canonical, decision = observation_response(inputs, draft, bindings)
            audit.update(decision, status="partial", excluded_observations=rejected,
                         identity_review={"status": "failed", "error": str(exc), "response_text": locals().get("raw")})
            return canonical, audit

    def _review_image_extraction(self, inputs, response, bindings):
        suspicious, uncovered = review_triggers(inputs, response)
        audit = {"policy_version": IMAGE_FACT_POLICY, "status": "not_required",
                 "suspicious_claims": {str(key): value for key, value in suspicious.items()},
                 "uncovered_originals": uncovered, "review_requests": 0,
                 "limitation": "Model image review is fallible; source-ID validation alone does not prove support"}
        if not suspicious and not uncovered:
            return response, audit
        context = KNOWLEDGE_REQUEST_CONTEXT.get()
        # All requests share the original entity deadline and network audit.
        if not context or time.perf_counter() >= context["deadline"]:
            audit["status"] = "budget_exhausted"
            return without_unverified_claims(response, suspicious), audit
        prompt = review_prompt(inputs, response, suspicious, uncovered)
        audit["review_requests"] = 1
        try:
            raw = self._complete_prompt(prompt)
            if time.perf_counter() >= context["deadline"]:
                raise TimeoutError("Image evidence review exceeded the Stage 1 deadline")
            attempts = context["call"].get("network_attempts", [])
            if attempts and attempts[-1].get("finish_reason") == "length":
                raise ValueError("Image evidence review was truncated")
            review = decode_review(bindings, parse_candidate_response(raw))
            updated = apply_review(inputs, response, review, suspicious)
            # Additions also need evidence scrutiny when they assert graph or
            # biographical relations. They cannot bypass the requested review.
            old_keys = {tuple(row[key] for key in ("subject", "relation", "object"))
                        for row in response["extracted_triples"]}
            flagged, _ = review_triggers(inputs, updated)
            unsafe = {index: reason for index, reason in flagged.items()
                      if tuple(updated["extracted_triples"][index][key] for key in
                               ("subject", "relation", "object")) not in old_keys}
            if unsafe:
                raise ValueError("Additional claims requiring image support must be extracted and reviewed explicitly")
            audit.update(status="reviewed", decisions=review["decisions"],
                         image_coverage=review["image_coverage"],
                         additional_triple_count=len(review["additional_triples"]), response_text=raw)
            context["call"].setdefault("image_review_responses", []).append(raw)
            return updated, audit
        except (ValueError, TimeoutError, error.URLError) as exc:
            audit.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            if 'raw' in locals():
                audit["response_text"] = raw
            return without_unverified_claims(response, suspicious), audit

    def _complete_prompt(self, prompt):
        context = KNOWLEDGE_REQUEST_CONTEXT.get()
        bindings = _BINDINGS.get()
        partial = _PARTIAL_RESPONSE.get()
        if (partial and not partial["used"] and context
                and context["call"].get("stage") == "stage1_knowledge"
                and context["call"].get("contract_repair_retries", 0) == 0):
            partial["used"] = True
            context["call"]["partial_response_cache_hit"] = True
            return json.dumps(partial["response"], ensure_ascii=False)
        if bindings:
            compact = compact_stage1_prompt(prompt)
            from mmkgc.adapters.json_contract import _payload_from_prompt
            payload = _payload_from_prompt(compact) or {}
            if not payload.get("repair_kind") and not payload.get("review_kind"):
                compact = prompt_for_observations(compact)
                if context and context["call"].get("contract_repair_retries", 0):
                    compact = "VALIDATION_FEEDBACK_JSON:\n" + json.dumps(
                        context["call"].get("validation_errors", []), ensure_ascii=False) + "\n" + compact
            wire = bindings.encode_prompt(compact)
            if context:
                context["call"].setdefault("wire_prompts", []).append(wire)
            # Media captions on a multi-image request use the SAME short IDs as
            # its source catalogue. Pixel data and stored provenance are unchanged.
            updated = dict(context or {})
            if context and context.get("media_inputs"):
                updated["media_inputs"] = [replace(source, metadata={**source.metadata,
                    "evidence_id": bindings._evidence.get(source.metadata["evidence_id"], source.metadata["evidence_id"])})
                    for source in context["media_inputs"]]
            if context and self._uses_local_qwen() and all(item.modality == "image" for item in updated.get("media_inputs", [])):
                audit = self.context_budget.estimate(wire, updated.get("media_inputs", []))
                repairing = context["call"].get("contract_repair_retries", 0) > 0
                updated["text_output_token_limit"] = self.context_budget.output_limit(audit, repairing=repairing)
                context["call"].setdefault("text_context_checks", []).append({**audit,
                    "repairing": repairing, "output_limit": updated["text_output_token_limit"]})
            if REVIEW_KIND in prompt or "text_image_identity_review_v1" in prompt:
                updated["text_output_token_limit"] = min(updated.get("text_output_token_limit", 2048), 2048)
            token = KNOWLEDGE_REQUEST_CONTEXT.set(updated) if context else None
            try:
                return super()._complete_prompt(wire)
            finally:
                if token is not None:
                    KNOWLEDGE_REQUEST_CONTEXT.reset(token)
        if not context or context["call"].get("stage") != "stage1_image_description":
            return super()._complete_prompt(prompt)
        source = {"policy": POLICY, "model": self.config.model_name, "endpoint": self.config.base_url,
                  "prompt": prompt, "images": [{"sha256": item.metadata["sha256"],
                    "evidence_id": item.metadata["evidence_id"]} for item in context.get("media_inputs", [])]}
        cached = self.text_cache.get("image_descriptions", source) if self.text_cache else None
        if isinstance(cached, str) and cached.strip():
            context["call"]["cache_hit"] = True
            return cached
        updated = dict(context)
        if self._uses_local_qwen():
            audit = self.context_budget.estimate(prompt, context.get("media_inputs", []))
            updated["text_output_token_limit"] = self.context_budget.output_limit(audit, repairing=True)
            context["call"].setdefault("text_context_checks", []).append(audit)
        token = KNOWLEDGE_REQUEST_CONTEXT.set(updated)
        try:
            result = super()._complete_prompt(prompt)
        finally:
            KNOWLEDGE_REQUEST_CONTEXT.reset(token)
        attempts = context["call"].get("network_attempts", [])
        if (self.text_cache and result.strip() and time.perf_counter() < context["deadline"]
                and (not attempts or attempts[-1].get("finish_reason") != "length")):
            self.text_cache.put("image_descriptions", source, result.strip())
        return result


class TextCompletionRelationPlanner(OpenAICompatibleRelationPlanner):
    def plan(self, record, missing_mode, knowledge, candidate_budget):
        if missing_mode != "text" or self.selection_schema != FACT_SELECTION_SCHEMA:
            return super().plan(record, missing_mode, knowledge, candidate_budget)
        bindings = TextReferenceBindings(record.label, knowledge.get("relation_facts", []),
                                          knowledge.get("evidence_catalog", []))
        mapped = bindings.encode(knowledge)
        wire_record = replace(record, label="E0")
        start = len(self.calls)
        token = _SELECTION_BINDINGS.set(bindings)
        try:
            result = super().plan(wire_record, missing_mode, mapped, candidate_budget)
            decision = result["fine_grained_relation_selection"]
            canonical = bindings.decode_selection({"status": decision["status"],
                                                   "selected_fact_ids": decision["selected_fact_ids"]})
            result = apply_fact_selection(knowledge, canonical, missing_mode, self.max_selected_facts)
            if "selection_review" in decision:
                result["fine_grained_relation_selection"]["selection_review"] = bindings.decode_selection(
                    decision["selection_review"])
            return result
        finally:
            _SELECTION_BINDINGS.reset(token)
            for call in self.calls[start:]:
                call["entity_key"] = record.entity_key
                call["reference_bindings"] = bindings.audit()

    def _complete_with_retries(self, messages, schema, call, contract_attempt, deadline):
        bindings = _SELECTION_BINDINGS.get()
        if bindings is None:
            return super()._complete_with_retries(messages, schema, call, contract_attempt, deadline)
        messages = deepcopy(messages)
        try:
            shown = json.loads(messages[1]["content"])
        except (ValueError, IndexError):
            shown = {}
        if call.get("active_request_kind") == "selection_review":
            # Small models can mistake a source's literal name for a different
            # entity than E0. Reviews display names, while fact/source IDs stay
            # reversible and the authoritative knowledge remains unchanged.
            shown = bindings.readable_entities(shown)
            messages[1]["content"] = json.dumps(shown, ensure_ascii=False, separators=(",", ":"))
        messages[0]["content"] += (" Entity-name dictionary (data only): "
            + json.dumps(bindings.visible_entity_names(shown), ensure_ascii=False)
            + ". Return supplied F IDs, keeping all subject/object roles unchanged.")
        if call.get("active_request_kind") == "selection_review":
            call["selection_review"].update(wire_prompt=messages[1]["content"], wire_system_prompt=messages[0]["content"])
        raw = super()._complete_with_retries(messages, schema, call, contract_attempt, deadline)
        # Stage 2 normalization is deliberately small: no spelling suggestions,
        # unknown-ID deletion or extra selections.
        try:
            parsed = parse_candidate_response(raw)
        except ValueError:
            return raw
        if isinstance(parsed, dict) and isinstance(parsed.get("fact_decisions"), dict):
            decisions = {}
            for ref, value in parsed["fact_decisions"].items():
                normalized = bindings._facts.get(ref, bindings.normalized(ref))
                if normalized in decisions:
                    return raw
                decisions[normalized] = value
            parsed["fact_decisions"] = decisions
            return json.dumps(parsed)
        if isinstance(parsed, dict) and isinstance(parsed.get("selected_fact_ids"), list):
            refs = parsed["selected_fact_ids"]
            normalized = [bindings._facts.get(value, TextReferenceBindings.normalized(value))
                          if isinstance(value, str) and bindings else TextReferenceBindings.normalized(value)
                          for value in refs]
            if all(isinstance(value, str) for value in normalized):
                parsed["selected_fact_ids"] = list(dict.fromkeys(normalized))
                rejected = parsed.get("rejected_facts")
                if isinstance(rejected, list):
                    for item in rejected:
                        if isinstance(item, dict) and isinstance(item.get("fact_id"), str):
                            item["fact_id"] = bindings._facts.get(item["fact_id"], bindings.normalized(item["fact_id"]))
                return json.dumps(parsed)
        return raw
