"""Stage 3: relation alternation generation."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import time
from typing import Any

from mmkgc.adapters import GeneratedImageArtifact, ImageGenerator, ImagePromptGenerator, TextGenerator
from mmkgc.generation_prompts import PROMPT_VERSION, QWEN_PROMPT_VERSION
from mmkgc.observation import (REPAIR_CONFIDENCE, REFLECTION_POLICY, TEXT_REFLECTION_POLICY, observation_priority,
                               repair_operations, removal_targets)
from mmkgc.stages.candidate_planning import PLAN_SCHEMA, PLAN_SCHEMAS, LEGACY_PLAN_SCHEMA
from mmkgc.plan_schema import FACT_SELECTION_SCHEMA
from mmkgc.stages.triples import TRIPLE_SCHEMAS
from mmkgc.stages.presentation import (
    IMAGE_PRESENTATION_POLICY, MAX_PRESENTATION_REWRITES,
    duplicate_image_prompt, image_presentation_signature, IMAGE_REQUESTS_PER_CANDIDATE,
    MIN_IMAGE_CANDIDATE_REQUESTS, ImageFocusValidationError,
)
from mmkgc.stages.text_presentation import (
    TEXT_PRESENTATION_POLICY, MAX_TEXT_REWRITES, TEXT_REQUESTS_PER_CANDIDATE,
    MIN_TEXT_CANDIDATE_REQUESTS, TEXT_BODY_FAILURES_BEFORE_REPLAN,
    TextPresentationValidationError,
)
from mmkgc.stages.text_duplicates import analyze_text_duplicates
from mmkgc.stages.text_duplicates import normalized_words
from mmkgc.stages.text_drafts import independent_text_drafts


STAGE_OWNED_METADATA_KEYS = {
    "status",
    "fallback",
    "entity_type",
    "relation_role",
}

# These failures describe input, scorer, or candidate-transport problems. They
# cannot be repaired by changing the generated text or image prompt.
_NON_STAGE3_VIOLATION_CODES = frozenset(
    {
        "candidate_id_missing",
        "generator_failed",
        "judge_service_error",
        "malformed_candidate",
        "missing_image_artifact",
        "missing_image_input",
        "schema_invalid",
    }
)

_STAGE3_REPAIR_ACTIONS = {
    "unsupported_claim": "remove claims that are not supported by graph evidence",
    "unsupported_relation": "remove relations that are not supported by graph evidence",
    "unsupported_high_risk_fact": "remove unsupported high-risk facts",
    "forbidden_content": "remove forbidden or excluded content",
    "hard_constraint_violation": "remove content that violates hard constraints",
    "missing_core_evidence": "include the required core evidence",
    "missing_must_include": "include all required relations and facts",
    "missing_should_include": "increase coverage of recommended relations and facts",
    "core_relation_missing": "include the missing core relation",
    "low_relation_coverage": "increase coverage of the required relations",
    "weak_evidence_support": "use stronger graph-supported evidence",
    "context_only_evidence": "do not treat context-only evidence as a core fact",
    "generic_entity_type_only": "include entity-specific supported evidence",
    "entity_type_conflict": "keep the generated content consistent with the entity type",
    "low_semantic_alignment": "make the generated content more consistent with the selected relation",
    "low_visual_alignment": "make the image prompt explicitly express the required visual cues",
    "target_modality_mismatch": "generate the requested target modality",
    "empty_generated_content": "return a complete non-empty candidate",
}

_STAGE3_PRESERVE = (
    "entity identity",
    "supported core attributes",
    "selected relation roles",
)


def _target_modalities(missing_mode: str) -> list[str]:
    if missing_mode in {"text", "image"}:
        return [missing_mode]
    raise ValueError("missing_mode must be one of: text, image")


def _selection_payload(selection: dict[str, Any]) -> dict[str, Any]:
    return selection.get("fine_grained_relation_selection", selection)


def _constraints_for_modality(reasoning: dict[str, Any], modality: str) -> dict[str, list[dict[str, Any]]]:
    constraints = reasoning.get("modality_constraints", {}).get(modality, {})
    return {
        "must_include": list(constraints.get("must_include", [])),
        "should_include": list(constraints.get("should_include", [])),
        "context_only": list(constraints.get("context_only", [])),
    }


def _constraint_lookup(reasoning: dict[str, Any], modality: str) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    constraints = reasoning.get("modality_constraints", {}).get(modality, {})
    if not isinstance(constraints, Mapping):
        return lookup
    for bucket in ("must_include", "should_include", "context_only"):
        items = constraints.get(bucket, [])
        if not isinstance(items, list):
            continue
        for index, item in enumerate(items, start=1):
            if not isinstance(item, Mapping):
                continue
            ref = item.get("constraint_id") or item.get("constraint_ref") or item.get("id")
            ref = str(ref) if ref else f"constraint:{modality}:{bucket}:{index:04d}"
            lookup[ref] = dict(item)
    return lookup


def _generation_context_for_item(
    item: dict[str, Any],
    reasoning: dict[str, Any],
    modality: str,
) -> dict[str, Any]:
    """Resolve Stage2 constraint references into the Stage3 prompt context."""
    existing = item.get("generation_context")
    if isinstance(existing, Mapping):
        return dict(existing)
    relation_refs = item.get("relation_constraint_refs_by_bucket", {})
    global_refs = item.get("global_constraint_refs_by_bucket", {})
    lookup = _constraint_lookup(reasoning, modality)
    context: dict[str, Any] = {
        "must_include": [],
        "should_include": [],
        "context_only": [],
        "candidate_quota": int(item.get("candidate_quota", 0) or 0),
        "candidate_quota_by_modality": dict(item.get("candidate_quota_by_modality", {})),
    }
    for bucket in ("must_include", "should_include", "context_only"):
        refs = []
        for source in (global_refs, relation_refs):
            values = source.get(bucket, []) if isinstance(source, Mapping) else []
            if isinstance(values, list):
                refs.extend(str(value) for value in values)
        for ref in refs:
            constraint = lookup.get(ref)
            if constraint and not any(
                existing_item.get("constraint") == constraint.get("constraint")
                for existing_item in context[bucket]
            ):
                context[bucket].append(constraint)
    return context


def _unique_constraints(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique = []
    for item in items:
        if not any(existing.get("constraint") == item.get("constraint") for existing in unique):
            unique.append(item)
    return unique


def _fallback_relation(
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
    modality: str,
    candidate_quota: int = 1,
) -> dict[str, Any]:
    constraints = _constraints_for_modality(reasoning, modality)
    constraints["candidate_quota"] = candidate_quota
    profile = knowledge.get("entity_profile", {})
    return {
        "relation": "global_profile",
        "relation_role": "fallback",
        "fallback": True,
        "fine_score": 0.0,
        "score_breakdown": {},
        "target_modality": [modality],
        "role_decision": "Fallback profile candidate used because relation quota did not fill the budget.",
        "generation_context": constraints,
        "evidence_triples": list(profile.get("type_evidence", [])),
        "source_fact": {
            "relation": "global_profile",
            "fact": f"{profile.get('core_identity', 'Entity')} has entity type {profile.get('entity_type', 'entity')}",
            "evidence_triples": list(profile.get("type_evidence", [])),
            "neighbor_entities": [],
        },
    }


def _relation_sequence(
    selection: dict[str, Any],
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
    modality: str,
    candidate_budget: int,
) -> list[dict[str, Any]]:
    payload = _selection_payload(selection)
    if payload.get("schema_version") == FACT_SELECTION_SCHEMA:
        if payload["status"] == "insufficient_evidence":
            return []
        if payload.get("target_modality") != [modality] or len(payload["candidates"]) != 1:
            raise ValueError("shared fact selection must bind one context for the target modality")
        return [deepcopy(payload["candidates"][0]) for _ in range(candidate_budget)]
    if payload.get("schema_version") in PLAN_SCHEMAS:
        candidates = payload["candidates"]
        if payload["status"] == "insufficient_evidence":
            return []
        if payload.get("target_modality") != [modality] or len(candidates) != candidate_budget:
            raise ValueError("Stage 2 candidate plan must match modality and candidate_budget")
        return list(candidates)
    if payload.get("schema_version") == "model_relation_plan_v1" and payload.get("status") == "insufficient_evidence":
        return []
    relations = list(payload.get("primary_relations", [])) + list(payload.get("secondary_relations", []))
    relations = [
        relation
        for relation in relations
        if modality in relation.get("target_modality", [])
    ]
    if "candidate_anchors" in payload:
        anchors = payload["candidate_anchors"]
        by_fact = {item["fact_id"]: item for item in relations}
        if not isinstance(anchors, list) or len(anchors) != candidate_budget or any(
            not isinstance(ref, str) or ref not in by_fact for ref in anchors
        ):
            raise ValueError("Stage 2 candidate anchors must exactly fill candidate_budget using selected facts")
        return [by_fact[ref] for ref in anchors]
    sequence = []
    for relation in relations:
        context = _generation_context_for_item(relation, reasoning, modality)
        by_modality = context.get("candidate_quota_by_modality", {})
        if isinstance(by_modality, Mapping) and modality in by_modality:
            quota = int(by_modality.get(modality) or 0)
        else:
            quota = int(context.get("candidate_quota", 0) or 0)
        sequence.extend([relation] * max(0, quota))

    if len(sequence) < candidate_budget:
        if payload.get("schema_version") == "model_relation_plan_v1":
            raise ValueError("Stage 2 model quota does not fill candidate_budget")
        fallback = _fallback_relation(knowledge, reasoning, modality, candidate_budget - len(sequence))
        sequence.extend([fallback] * (candidate_budget - len(sequence)))

    return sequence[:candidate_budget]


def _facts_for_relation(
    item: dict[str, Any],
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
    modality: str,
) -> list[str]:
    fact = item.get("source_fact", {})
    facts = []
    if fact.get("fact"):
        facts.append(str(fact["fact"]))
    context = _generation_context_for_item(item, reasoning, modality)
    for constraint in list(context.get("must_include", [])) + list(context.get("should_include", [])):
        text = constraint.get("constraint")
        if text and text not in facts:
            facts.append(str(text))
    if not facts:
        profile = knowledge.get("entity_profile", {})
        facts.append(f"entity type: {profile.get('entity_type', 'entity')}")
    return facts


def _constraint_strings(items: list[dict[str, Any]]) -> list[str]:
    return [
        str(item.get("constraint"))
        for item in items
        if isinstance(item, Mapping) and item.get("constraint")
    ]


def _constraint_refs(items: list[dict[str, Any]]) -> list[str]:
    refs = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            continue
        ref = item.get("constraint_id") or item.get("constraint_ref") or item.get("id")
        refs.append(str(ref) if ref else f"constraint:stage3:{index:04d}")
    return refs


def _ordered_strings(values: Any) -> list[str]:
    if isinstance(values, (str, int, float)):
        values = [values]
    elif not isinstance(values, (list, tuple, set)):
        values = []
    result: list[str] = []
    for value in values:
        text = " ".join(str(value or "").split())
        if text and text.lower() not in {"unknown", "none", "null"} and text not in result:
            result.append(text)
    return result


def _generation_entity_context(knowledge: dict[str, Any]) -> dict[str, Any]:
    stage1_v3 = knowledge.get("stage1_v3")
    stage1_v3 = stage1_v3 if isinstance(stage1_v3, Mapping) else {}
    v3_profile = stage1_v3.get("entity_profile")
    v3_profile = v3_profile if isinstance(v3_profile, Mapping) else {}
    legacy_profile = knowledge.get("entity_profile")
    legacy_profile = legacy_profile if isinstance(legacy_profile, Mapping) else {}
    visual_profile = stage1_v3.get("text_visual_profile")
    if not isinstance(visual_profile, Mapping):
        visual_profile = knowledge.get("text_visual_profile")
    visual_profile = visual_profile if isinstance(visual_profile, Mapping) else {}
    return {
        "primary_type": v3_profile.get("primary_type")
        or legacy_profile.get("entity_type")
        or legacy_profile.get("type")
        or "entity",
        "secondary_types": v3_profile.get("secondary_types")
        or legacy_profile.get("secondary_types", []),
        "semantic_domains": v3_profile.get("semantic_domains")
        or legacy_profile.get("semantic_domain", []),
        "core_identity": v3_profile.get("core_identity")
        or legacy_profile.get("core_identity"),
        "visual_scene_cues": visual_profile.get("visual_scene_cues", []),
        "context_cues": visual_profile.get("context_cues", []),
    }


def _angle_fragment(value: Any, *, max_words: int = 10) -> str:
    words = " ".join(str(value or "").split()).split()
    return " ".join(words[:max_words])


def _generation_angle_specs(
    modality: str,
    item: dict[str, Any],
    knowledge: dict[str, Any],
) -> list[dict[str, str]]:
    context = _generation_entity_context(knowledge)
    primary_type = _angle_fragment(context.get("primary_type")) or "entity"
    identity = _angle_fragment(context.get("core_identity"), max_words=14) or primary_type
    domains = _ordered_strings(context.get("semantic_domains"))
    secondary_types = _ordered_strings(context.get("secondary_types"))
    scene_cues = _ordered_strings(context.get("visual_scene_cues"))
    context_cues = _ordered_strings(context.get("context_cues"))
    relation = _angle_fragment(item.get("relation")) or "global profile"
    source_fact = item.get("source_fact")
    source_fact = source_fact if isinstance(source_fact, Mapping) else {}
    neighbors = _ordered_strings(
        [source_fact.get("object"), *_ordered_strings(source_fact.get("neighbor_entities"))]
    )

    relation_target = ", ".join(neighbors[:2])
    relation_focus = relation if not relation_target else f"{relation} with {relation_target}"
    domain_focus = ", ".join(domains[:2] or secondary_types[:2]) or f"supported {primary_type} context"
    if modality == "image":
        modality_cues = scene_cues[:2] or context_cues[:2]
        modality_focus = ", ".join(modality_cues) or f"inspectable {primary_type} scene"
        attribute_axis = f"{primary_type} visual attributes in {domain_focus}"
        bridge_axis = f"image representation through {modality_focus}"
    else:
        modality_cues = context_cues[:2]
        modality_focus = ", ".join(modality_cues) or f"concise {primary_type} explanation"
        attribute_axis = f"{primary_type} attributes and {domain_focus}"
        bridge_axis = f"text explanation through {modality_focus}"

    return [
        {
            "angle": "identity anchor",
            "diversity_axis": f"core identity of {identity} as a {primary_type}",
        },
        {
            "angle": "evidence-grounded description",
            "diversity_axis": f"graph-supported facts about the {primary_type}",
        },
        {
            "angle": f"relation focus: {relation_focus}",
            "diversity_axis": f"relation-specific evidence for {relation_focus}",
        },
        {
            "angle": f"{primary_type} attribute and context",
            "diversity_axis": attribute_axis,
        },
        {
            "angle": f"{modality} semantic bridge for {primary_type}",
            "diversity_axis": bridge_axis,
        },
    ]


def _generation_brief(
    modality: str,
    item: dict[str, Any],
    angle: str,
    facts: list[str],
    reasoning: dict[str, Any],
    diversity_axis: str | None = None,
) -> dict[str, Any]:
    relation = str(item.get("relation", "global_profile"))
    context = _generation_context_for_item(item, reasoning, modality)
    must_include = _constraint_strings(list(context.get("must_include", [])))
    should_include = _constraint_strings(list(context.get("should_include", [])))
    context_only = _constraint_strings(list(context.get("context_only", [])))
    if not must_include:
        must_include = facts[:2]
    diversity_axis = diversity_axis or relation
    return {
        "generation_intent": (
            f"Create a {modality} candidate centered on {relation} using the {angle} angle."
        ),
        "semantic_focus": relation,
        "diversity_axis": diversity_axis,
        "evidence_policy": "grounded_graph_only",
        "style_guidance": (
            "natural concise description"
            if modality == "text"
            else "clear inspectable composition, concrete but not over-specific"
        ),
        "must_include": must_include,
        "should_include": should_include,
        "context_only": context_only,
        "evidence_facts": list(facts),
    }


def _model_generation_context(
    knowledge: dict[str, Any], item: dict[str, Any], reasoning: dict[str, Any],
    modality: str, angle: str, diversity_axis: str,
    regeneration_feedback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep candidate facts, requirements, identity and visual evidence distinct."""
    context = _generation_context_for_item(item, reasoning, modality)
    by_id = {fact.get("fact_id"): fact for fact in knowledge.get("relation_facts", []) if fact.get("fact_id")}
    source_facts = []
    if item.get("fact_ids"):
        selected_facts = item["source_facts"]
        source_facts = [{key: deepcopy(fact[key]) for key in (
            "fact_id", "claim", "subject", "relation", "object", "direction", "evidence_refs", "observation_scope", "image_observation",
            "qualifiers", "negation", "uncertainty", "attribution", "temporal_scope", "spatial_scope",
            "valid_from", "valid_to") if key in fact}
            for fact in selected_facts]
    elif item.get("fact_id"):
        for fact_id in dict.fromkeys([item["fact_id"], *item.get("supporting_fact_ids", [])]):
            fact = item.get("source_fact") if fact_id == item["fact_id"] else by_id.get(fact_id)
            if not isinstance(fact, Mapping):
                raise ValueError(f"generation source fact missing: {fact_id}")
            source_facts.append({key: deepcopy(fact[key]) for key in (
                "fact_id", "claim", "subject", "relation", "object", "direction", "evidence_refs", "observation_scope", "image_observation",
                "qualifiers", "negation", "uncertainty", "attribution", "temporal_scope", "spatial_scope",
                "valid_from", "valid_to",
            ) if key in fact})
    else:
        source_facts = [{"claim": fact} for fact in _facts_for_relation(item, knowledge, reasoning, modality)]

    def requirements(bucket: str) -> list[dict[str, Any]]:
        return [{key: deepcopy(value[key]) for key in (
            "constraint_id", "constraint", "constraint_type", "source_fact_refs", "evidence_refs",
        ) if key in value} for value in context.get(bucket, []) if isinstance(value, Mapping)]

    profile = knowledge.get("stage1_v3", {}).get("entity_profile", knowledge.get("entity_profile", {}))
    identity = {key: deepcopy(profile[key]) for key in (
        "primary_type", "entity_type", "core_identity", "evidence_refs",
    ) if key in profile}
    if "identity_grounding" in knowledge:
        identity["source_identity"] = deepcopy(knowledge["identity_grounding"])
    selected_refs = {ref for fact in source_facts for ref in fact.get("evidence_refs", [])}
    identity_refs = set(identity.get("evidence_refs", []))
    context_refs = {ref for value in requirements("context_only") for ref in value.get("evidence_refs", [])}
    catalog = {value["evidence_id"]: value for value in knowledge.get("evidence_catalog", [])}
    evidence = []
    for ref, value in catalog.items():
        if ref in selected_refs | identity_refs | context_refs:
            evidence.append({
                **{key: deepcopy(value[key]) for key in ("evidence_id", "source", "content", "modality",
                                                        "locator", "derived_from_modalities") if key in value},
                "usage": "candidate_fact" if ref in selected_refs else "identity_only" if ref in identity_refs else "context_only",
            })
    visual = knowledge.get("stage1_v3", {}).get("text_visual_profile", knowledge.get("text_visual_profile", {}))
    if modality == "image":
        identity["non_visual_facts"] = deepcopy(visual.get("non_visual_facts", []))
    attributes = knowledge.get("stage1_v3", {}).get("key_attributes", [])
    visual_details = [
        {"detail": value["value"], "evidence_refs": [value["source_ref"]]}
        for value in attributes if isinstance(value, Mapping)
        and value.get("type") in {"visual", "visual_scene"} and value.get("value")
        and value.get("source_ref") in selected_refs and value["source_ref"] in catalog
    ]
    feedback = regeneration_feedback or {}
    return {
        "task": ({"target_modality": modality, "presentation_policy": "stage3"}
                 if item.get("plan_schema_version") in {PLAN_SCHEMA, FACT_SELECTION_SCHEMA} else
                 {"target_modality": modality, "generation_angle": angle, "diversity_axis": diversity_axis}),
        **({"fact_format": knowledge["schema_version"]} if knowledge.get("schema_version") in TRIPLE_SCHEMAS else {}),
        "source_facts": source_facts, "source_evidence": evidence,
        "must_include": requirements("must_include"), "should_include": requirements("should_include"),
        "context_only": requirements("context_only"), "identity_context": identity,
        "supported_visual_details": visual_details,
        "candidate_visual_cues": deepcopy(visual.get("visual_scene_cues", [])),
        "regeneration_feedback": {key: deepcopy(feedback[key]) for key in (
            "repair_actions", "preserve", "hard_violations", "soft_violations",
            "operations", "observation", "previous_content", "previous_prompt", "source_candidate_id",
            "preservation_targets", "validation_operations",
            "rewrite_reason",
            "repair_route", "prompt_review", "text_repair_mode", "text_repair_attempt", "repair_retry_feedback",
            "reflection_kind", "expression_target",
        ) if key in feedback},
    }


def _brief_instruction(brief: dict[str, Any]) -> str:
    parts = [
        str(brief.get("generation_intent", "")),
        f"Evidence policy: {brief.get('evidence_policy', 'grounded_graph_only')}.",
        f"Composition focus: {brief.get('diversity_axis', '')}.",
    ]
    must = brief.get("must_include") or []
    should = brief.get("should_include") or []
    context = brief.get("context_only") or []
    if must:
        parts.append("Must include: " + "; ".join(map(str, must)))
    if should:
        parts.append("Should include: " + "; ".join(map(str, should)))
    if context:
        parts.append("Context only: " + "; ".join(map(str, context)))
    return " ".join(part for part in parts if part.strip())


def _semantic_prompt_fragment(value: Any, *, max_words: int = 6) -> str:
    """Keep the visual meaning of one constraint while removing control metadata."""
    text = " ".join(str(value or "").strip().split())
    if not text:
        return ""
    prefixes = (
        "entity type:",
        "text visual cue:",
        "visual cue:",
        "text context cue:",
        "context cue:",
    )
    lowered = text.casefold()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    words = text.split()
    return " ".join(words[:max_words]).strip(" ,;:")


def _positive_prompt_suffix(brief: dict[str, Any]) -> str:
    """Compile only high-value visual semantics for the SDXL prompt.

    Policy labels, context-only cues, and full evidence sentences remain in the
    structured generation brief and are deliberately excluded from the SDXL
    positive prompt. This keeps the prompt below SDXL CLIP's short context while
    preserving the entity anchor, relation object, and visual scene cues.
    """
    fragments: list[str] = []
    seen: set[str] = set()

    for field_name, limit in (("must_include", 2), ("should_include", 2)):
        values = brief.get(field_name) or []
        if not isinstance(values, (list, tuple)):
            continue
        for value in values[:limit]:
            fragment = _semantic_prompt_fragment(value)
            normalized = fragment.casefold()
            if fragment and normalized not in seen:
                fragments.append(fragment)
                seen.add(normalized)

    if not fragments:
        values = brief.get("evidence_facts") or []
        if isinstance(values, (list, tuple)):
            for value in values[:1]:
                fragment = _semantic_prompt_fragment(value)
                if fragment:
                    fragments.append(fragment)

    suffix = ", ".join(fragments)
    if len(suffix) <= 180:
        return suffix
    return suffix[:180].rsplit(" ", 1)[0].rstrip(" ,;:")


def _constraints_used(item: dict[str, Any], reasoning: dict[str, Any], modality: str) -> list[dict[str, Any]]:
    context = _generation_context_for_item(item, reasoning, modality)
    return _unique_constraints(
        list(context.get("must_include", []))
        + list(context.get("should_include", []))
        + list(context.get("context_only", []))
    )


def _candidate_base(
    candidate_id: str,
    modality: str,
    item: dict[str, Any],
    angle: str,
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
) -> dict[str, Any]:
    if item.get("fact_ids"):
        sources = item["source_facts"]
        relations = list(dict.fromkeys(fact["relation"] for fact in sources))
        constraints = _constraints_used(item, reasoning, modality)
        return {
            "candidate_id": candidate_id, "target_modality": modality,
            "plan_schema_version": item["plan_schema_version"], "source_plan_id": item["plan_id"],
            "source_fact_refs": list(item["fact_ids"]),
            **({"focus": item["focus"]} if item["plan_schema_version"] == LEGACY_PLAN_SCHEMA else {}),
            "generation_angle": angle, "primary_relation": relations[0],
            "supporting_relations": relations[1:],
            "used_evidence_triples": list(item["evidence_triples"]),
            "evidence_refs": list(dict.fromkeys(ref for fact in sources for ref in fact["evidence_refs"])),
            "used_constraints": constraints, "constraint_refs": _constraint_refs(constraints),
            "verification_targets": deepcopy(item["verification_targets"]),
            "expected_relation_coverage": relations,
            "expected_relation_coverage_detail": {"primary": relations[0], "supporting": relations[1:]},
            "prompt_or_instruction": "", "positive_prompt": "", "generated_content": {},
            "metadata": {"fallback": False, "plan_schema_version": item["plan_schema_version"],
                         "entity_type": knowledge.get("entity_profile", {}).get("entity_type", "entity")},
        }
    used_constraints = _constraints_used(item, reasoning, modality)
    relation = item.get("relation", "global_profile")
    coverage = [] if relation == "global_profile" else [str(relation)]
    source_fact = item.get("source_fact", {})
    supporting_relations = []
    for constraint in _generation_context_for_item(item, reasoning, modality).get("should_include", []):
        supporting_relations.extend(constraint.get("source_relations", []))
    supporting_relations = list(dict.fromkeys(supporting_relations))
    if item.get("fact_id"):
        coverage = list(dict.fromkeys([*coverage, *supporting_relations]))
    evidence_refs = []
    if isinstance(source_fact, Mapping):
        refs = source_fact.get("evidence_refs") or source_fact.get("stage0_fact_ids")
        if isinstance(refs, list):
            evidence_refs = [str(ref) for ref in refs]
    used_evidence = list(item.get("evidence_triples", []))
    if item.get("fact_id"):
        evidence_refs = list(dict.fromkeys(
            ref for constraint in used_constraints for ref in constraint.get("evidence_refs", [])
        ))
        used_evidence = list(dict.fromkeys(
            triple for constraint in used_constraints for triple in constraint.get("evidence_triples", [])
        ))
    return {
        "candidate_id": candidate_id,
        "verification_targets": deepcopy(item.get("verification_targets", [])),
        "target_modality": modality,
        "primary_relation": relation,
        "source_plan_id": item.get("plan_id"),
        "generation_angle": angle,
        "supporting_relations": supporting_relations if item.get("fact_id") else [relation],
        "used_evidence_triples": used_evidence,
        "source_fact_refs": list(item.get("source_fact_refs", [])) + list(item.get("supporting_fact_ids", [])),
        "evidence_refs": evidence_refs,
        "used_constraints": used_constraints,
        "constraint_refs": _constraint_refs(used_constraints),
        "prompt_or_instruction": "",
        "positive_prompt": "",
        "generated_content": {},
        "expected_relation_coverage": coverage,
        "expected_relation_coverage_detail": {
            "primary": relation,
            "supporting": supporting_relations if item.get("fact_id") else ([] if relation == "global_profile" else [relation]),
        },
        "metadata": {
            "relation_role": item.get("relation_role"),
            "fallback": bool(item.get("fallback")),
            "entity_type": knowledge.get("entity_profile", {}).get("entity_type", "entity"),
        },
    }


def _provider_candidate_metadata(text_generator: TextGenerator) -> dict[str, Any]:
    metadata_provider = getattr(text_generator, "last_candidate_metadata", None)
    if not callable(metadata_provider):
        return {}
    try:
        metadata = metadata_provider()
    except Exception:
        return {}
    if not isinstance(metadata, Mapping):
        return {}
    return {
        str(key): value
        for key, value in metadata.items()
        if str(key) not in STAGE_OWNED_METADATA_KEYS
    }


def _provider_model_call(
    text_generator: TextGenerator,
    entity_key: str,
    candidate_id: str,
) -> dict[str, Any] | None:
    call_provider = getattr(text_generator, "consume_last_call", None)
    if not callable(call_provider):
        return None
    try:
        call = call_provider(entity_key, candidate_id)
    except Exception:
        return None
    if not isinstance(call, Mapping):
        return None
    return dict(call)


_IMAGE_VARIANT_METADATA = (
    'presentation_policy', 'image_description', 'focus_plan',
    'semantic_reviews',
    'image_candidate_kind', 'prompt_source_candidate_id',
    'seed_variant_index', 'seed_variant_reason',
)

_IMAGE_FILL_POLICY = 'accepted_prompt_seed_variants_v1'


def _fill_image_seed_variants(candidates, candidate_ids):
    """Fill missing image slots from accepted prompts without another LLM call.

    Each slot keeps its own ID, so SDXL derives a different reproducible seed.
    Only original accepted candidates are sources; variants never form a chain.
    """
    if not candidates:
        return []
    by_id = {candidate['candidate_id']: candidate for candidate in candidates}
    sources = [by_id[key] for key in candidate_ids if key in by_id]
    for source in sources:
        source['metadata'].update(image_candidate_kind='distinct_prompt',
            prompt_source_candidate_id=source['candidate_id'], seed_variant_index=0)
    variants_per_source = {}
    for index, candidate_id in enumerate(key for key in candidate_ids if key not in by_id):
        source = sources[index % len(sources)]
        source_id = source['candidate_id']
        variants_per_source[source_id] = variants_per_source.get(source_id, 0) + 1
        variant = deepcopy(source)
        variant['candidate_id'] = candidate_id
        variant['metadata'].update(image_candidate_kind='seed_variant',
            prompt_source_candidate_id=source_id, seed_variant_index=variants_per_source[source_id],
            seed_variant_reason='insufficient_distinct_prompts')
        by_id[candidate_id] = variant
    return [by_id[key] for key in candidate_ids]


def _generate_modality_candidates(
    modality: str,
    entity_key: str,
    record_label: str,
    entity_type: str,
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
    selection: dict[str, Any],
    text_generator: TextGenerator,
    image_prompt_generator: ImagePromptGenerator,
    image_generator: ImageGenerator | None,
    candidate_budget: int,
    regeneration_feedback: dict[str, Any] | None = None,
    source_image_bytes: Mapping[str, bytes] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[GeneratedImageArtifact]]:
    sequence = _relation_sequence(selection, knowledge, reasoning, modality, candidate_budget)
    candidates = []
    model_calls = []
    image_artifacts = []
    safe_variant = bool(regeneration_feedback)
    repair_by_id = {
        item["candidate_id"]: item for item in (regeneration_feedback or {}).get("candidate_feedback", [])
    }
    generator = text_generator if modality == "text" else image_prompt_generator
    shared = _selection_payload(selection).get("schema_version") == FACT_SELECTION_SCHEMA
    previous_presentations = []
    previous_focus_plans = []
    previous_descriptions = []
    previous_candidate_ids = []
    previous_text_plans = []
    text_attempts = 0
    text_use_plan = bool(getattr(getattr(generator, "config", None), "text_use_plan", False))
    text_attempt_budget = (TEXT_REQUESTS_PER_CANDIDATE if text_use_plan else MAX_TEXT_REWRITES + 1) * len(sequence)
    original_qwen_prompts = getattr(generator, "prompt_version", None) == QWEN_PROMPT_VERSION
    workers = getattr(generator, "max_concurrency", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("Stage 3 max_concurrency must be a positive integer")

    def prepare(entry, presentation_retry=None, remaining_request_budget=None):
        index, relation_item = entry
        source_candidate_id = f"{modality}_{index + 1:03d}"
        feedback = repair_by_id.get(source_candidate_id, regeneration_feedback)
        candidate_calls = []
        if modality == "image" and feedback and feedback.get("operations"):
            route = feedback.get("repair_route")
            if route not in {"edit_prompt", "resample", "render_text"}:
                raise ValueError("image repair requires an explicit prompt review route")
            if route == "render_text":
                from mmkgc.image_text_edit import validate_text_plan
                plan = validate_text_plan(feedback["image_text_edit"])
                base = deepcopy(feedback["previous_candidate"])
                instruction = "; ".join(f'{row["operation"]} exact text {row["text"]!r} in {row["region"]}'
                                        for row in plan["edits"])
                base.update(candidate_id=f"{modality}_safe_{index + 1:03d}", source_candidate_id=source_candidate_id,
                    positive_prompt="Source-bound typography: " + instruction,
                    image_text_edit=plan, repair_targets=removal_targets(feedback["operations"]))
                if feedback.get("reflection_kind") == "expression":
                    base.update(reflection_kind="expression", expression_target=deepcopy(feedback["expression_target"]))
                base["generated_content"] = {"type": "image_prompt", "value": base["positive_prompt"]}
                base.setdefault("metadata", {}).update(_regeneration_candidate_metadata(regeneration_feedback),
                    repair_route="render_text", reflection_policy=REFLECTION_POLICY)
                return base, []
            if route == "resample":
                base = deepcopy(feedback["previous_candidate"])
                base.update(candidate_id=f"{modality}_safe_{index + 1:03d}", source_candidate_id=source_candidate_id,
                            positive_prompt=feedback["previous_prompt"],
                            repair_targets=removal_targets(feedback["operations"]))
                base["generated_content"] = {"type": "image_prompt", "value": base["positive_prompt"]}
                base.setdefault("metadata", {}).update(_regeneration_candidate_metadata(regeneration_feedback),
                    repair_route="resample", reflection_policy=REFLECTION_POLICY)
                return base, []
        if relation_item.get("plan_schema_version") in {PLAN_SCHEMA, FACT_SELECTION_SCHEMA}:
            base_angle = "Choose an appropriate presentation of this candidate's selected facts."
            diversity_axis = "Stage 3 chooses composition and wording from the selected facts."
        else:
            angle_specs = _generation_angle_specs(modality, relation_item, knowledge)
            angle_spec = angle_specs[index % len(angle_specs)]
            base_angle = relation_item.get("focus") or angle_spec["angle"]
            diversity_axis = relation_item.get("focus") or angle_spec["diversity_axis"]
        angle = f"safe retry {base_angle}" if safe_variant else base_angle
        if safe_variant:
            diversity_axis = f"safer regeneration of {diversity_axis}"
        facts = _facts_for_relation(relation_item, knowledge, reasoning, modality)
        if original_qwen_prompts and feedback and not feedback.get("operations"):
            facts = _feedback_facts(feedback) + facts
        brief = _generation_brief(
            modality,
            relation_item,
            angle,
            facts,
            reasoning,
            diversity_axis=diversity_axis,
        )
        if original_qwen_prompts and not relation_item.get("fact_ids"):
            for key in ("must_include", "should_include", "context_only", "evidence_facts"):
                brief[key] = brief[key][:4]
        base = _candidate_base(
            (
                f"{modality}_safe_{index + 1:03d}"
                if safe_variant
                else f"{modality}_{index + 1:03d}"
            ),
            modality,
            relation_item,
            angle,
            knowledge,
            reasoning,
        )
        if modality == "text" and safe_variant and (feedback or {}).get("text_repair_attempt", 1) > 1:
            base["candidate_id"] += "_r" + str(feedback["text_repair_attempt"])
        generation_context = _generation_context_for_item(relation_item, reasoning, modality)
        base["generation_context"] = generation_context
        base["generation_brief"] = brief
        if regeneration_feedback:
            base["source_candidate_id"] = source_candidate_id
            if not base["expected_relation_coverage"]:
                base["expected_relation_coverage"] = ["global_profile"]
                base["expected_relation_coverage_detail"] = {
                    "primary": "global_profile",
                    "supporting": ["global_profile"],
                }
            base["metadata"].update(_regeneration_candidate_metadata(regeneration_feedback))
            if feedback and feedback.get("operations"):
                base["repair_targets"] = removal_targets(feedback.get("validation_operations", feedback["operations"])
                                                        if modality == "text" else feedback["operations"])
                base["metadata"].update(repair_route=feedback["repair_route"], reflection_policy=REFLECTION_POLICY)
                if modality == "image" and feedback.get("reflection_kind") == "expression":
                    base.update(reflection_kind="expression", expression_target=deepcopy(feedback["expression_target"]),
                                verification_targets=deepcopy(feedback["previous_candidate"]["verification_targets"]))
                    base["metadata"]["reflection_kind"] = "expression"
                    base["metadata"]["expression_target"] = deepcopy(feedback["expression_target"])
        relation = str(relation_item.get("relation", "global_profile"))
        structured_generate = getattr(generator, "generate_with_context", None)
        if (knowledge.get("schema_version") not in TRIPLE_SCHEMAS
                and relation_item.get("plan_schema_version") not in {PLAN_SCHEMA, FACT_SELECTION_SCHEMA}
                and not getattr(generator, "uses_structured_prompts", True)
                and not (feedback or {}).get("operations")):
            structured_generate = None
        if shared and not callable(structured_generate):
            raise ValueError("shared-fact generation requires a structured generation adapter")
        if getattr(generator, "prompt_version", None):
            base["metadata"]["prompt_version"] = generator.prompt_version
        model_context = _model_generation_context(
            knowledge, relation_item, reasoning, modality, angle, diversity_axis, feedback,
        ) if callable(structured_generate) else {}
        # Retrieved appearance is reserved for pixel conditioning and Judge.
        # Prompt planning receives only the selected entity/KG generation context.

        if modality == "image" and safe_variant and callable(structured_generate):
            model_dir = getattr(getattr(image_generator, "config", None), "model_dir", None)
            if model_dir is not None:
                from pathlib import Path
                model_context["image_prompt_tokenizer_dirs"] = [str(Path(model_dir) / name)
                    for name in ("tokenizer", "tokenizer_2") if (Path(model_dir) / name).is_dir()]
        if shared and not safe_variant:
            model_context["presentation_context"] = {
                "candidate_index": index + 1, "candidate_budget": candidate_budget,
                "previous_candidates": list(previous_presentations),
            }
            if modality == "image":
                model_context["presentation_context"].update(
                    policy_version=IMAGE_PRESENTATION_POLICY,
                    previous_prompt=previous_presentations[-1] if previous_presentations else None,
                    previous_focus_plans=deepcopy(previous_focus_plans),
                    previous_descriptions=list(previous_descriptions),
                    rewrite_feedback=deepcopy(presentation_retry or {}),
                    sampling_seed=(int.from_bytes(hashlib.sha256(entity_key.encode()).digest()[:4], "big")
                        + 1009 * index + 101 * (presentation_retry or {}).get("attempt", 0)) % (2**31),
                    remaining_request_budget=(remaining_request_budget
                        if remaining_request_budget is not None else
                        min(IMAGE_REQUESTS_PER_CANDIDATE, image_attempt_budget - image_attempts)),
                )
                base["metadata"].update(presentation_policy=IMAGE_PRESENTATION_POLICY)
            else:
                if not text_use_plan:
                    model_context["presentation_context"]["previous_candidates"] = []
                model_context["presentation_context"].update(
                    policy_version=TEXT_PRESENTATION_POLICY,
                    previous_text_plans=deepcopy(previous_text_plans),
                    rewrite_feedback=deepcopy(presentation_retry or {}),
                    **({key: deepcopy(presentation_retry[key]) for key in (
                        "retained_text_plan", "rejected_text_plans", "replanning_reason")
                        if key in presentation_retry} if presentation_retry else {}),
                    sampling_seed=(int.from_bytes(hashlib.sha256((entity_key + ':text').encode()).digest()[:4], "big")
                        + 1009 * index + 101 * (presentation_retry or {}).get("attempt", 0)) % (2**31),
                    remaining_request_budget=(remaining_request_budget if remaining_request_budget is not None
                                              else text_attempt_budget - text_attempts),
                )
                base["metadata"].update(presentation_policy=TEXT_PRESENTATION_POLICY)
        legacy_facts = (
            _feedback_facts(feedback) + facts
            if feedback and not original_qwen_prompts else facts
        )
        if modality == "text":
            if callable(structured_generate):
                generated = structured_generate(record_label, entity_type, relation, angle, facts, context=model_context)
                base["metadata"]["prompt_version"] = getattr(generator, "prompt_version", PROMPT_VERSION)
            else:
                generated = text_generator.generate(
                    record_label, entity_type, relation, angle, [_brief_instruction(brief), *legacy_facts]
                )
            base["prompt_or_instruction"] = (
                f"Generate grounded text for {record_label} using {relation} evidence. "
                f"{_brief_instruction(brief)}"
            )
            base["generated_content"] = {"type": "text", "value": generated}
            base["metadata"]["status"] = "generated"
            base["metadata"].update(_provider_candidate_metadata(text_generator))
            call = _provider_model_call(text_generator, entity_key, base["candidate_id"])
            if call:
                call["generation_context_audit"] = deepcopy(model_context)
                base["metadata"].update({key: call[key] for key in ("prompt_version", "fact_format") if key in call})
                candidate_calls.append(call)
            if feedback and feedback.get("previous_content"):
                previous = feedback["previous_content"]
                previous = previous.get("value", "") if isinstance(previous, Mapping) else str(previous)
                repair_status = "unchanged" if normalized_words(generated) == normalized_words(previous) else "changed"
                base["metadata"]["repair_status"] = repair_status
                if not candidate_calls:
                    candidate_calls.append({"stage": "stage3_generation", "modality": "text",
                        "candidate_id": base["candidate_id"], "status": "generated", "response_text": generated})
                for call in candidate_calls:
                    call["repair_status"] = repair_status
        else:
            if callable(structured_generate):
                prompt = structured_generate(record_label, entity_type, relation, angle, facts, context=model_context)
                base["metadata"]["prompt_version"] = getattr(generator, "prompt_version", PROMPT_VERSION)
            else:
                prompt = image_prompt_generator.generate(
                    record_label, entity_type, relation, angle, [_brief_instruction(brief), *legacy_facts]
                )
            instruction = _brief_instruction(brief)
            base["prompt_or_instruction"] = " ".join(
                part
                for part in (str(prompt.get("prompt_or_instruction", "")), instruction)
                if part.strip()
            )
            positive = str(prompt.get("positive_prompt", "")).strip()
            if not positive:
                raise ValueError('Image positive_prompt must be nonempty')
            brief_suffix = "" if callable(structured_generate) else _positive_prompt_suffix(brief)
            if brief_suffix:
                positive = ", ".join(part for part in (positive, brief_suffix) if part)
            from mmkgc.image_edit_contract import validate_expression_prompt
            expression_audit = validate_expression_prompt(positive, feedback)
            if expression_audit:
                base["metadata"]["expression_prompt_validation"] = expression_audit
            base["positive_prompt"] = positive
            if prompt.get('image_description'):
                base['metadata']['image_description'] = prompt['image_description']
            if prompt.get('focus_plan'):
                base['metadata']['focus_plan'] = deepcopy(prompt['focus_plan'])
            if prompt.get('semantic_reviews'):
                base['metadata']['semantic_reviews'] = deepcopy(prompt['semantic_reviews'])
            if shared and not safe_variant and getattr(image_prompt_generator, 'semantic_review_version', None):
                from mmkgc.adapters.image_generation_review import require_reviews
                require_reviews(prompt.get('semantic_reviews', []), prompt.get('focus_plan', {}),
                                prompt.get('image_description', ''), positive)
            base["generated_content"] = {"type": "image_prompt", "value": base["positive_prompt"]}
            prompt_call = _provider_model_call(
                image_prompt_generator,
                entity_key,
                base["candidate_id"],
            )
            if prompt_call:
                base["metadata"].update({key: prompt_call[key] for key in ("prompt_version", "fact_format") if key in prompt_call})
                candidate_calls.append(prompt_call)
            base["metadata"]["status"] = "planned"
        return base, candidate_calls

    def prepare_with_audit(entry, presentation_retry=None, remaining_request_budget=None):
        try:
            return prepare(entry, presentation_retry, remaining_request_budget)
        except Exception as exc:
            index, _relation_item = entry
            candidate_id = f"{modality}_{'safe_' if safe_variant else ''}{index + 1:03d}"
            call = _provider_model_call(generator, entity_key, candidate_id)
            if call is not None:
                call.update(stage="stage3_generation", status="failed", modality=call.get('modality') or modality)
                setattr(exc, "model_call", call)
            setattr(exc, "candidate_id", candidate_id)
            raise

    entries = list(enumerate(sequence))
    if regeneration_feedback and regeneration_feedback.get("schema_version") == "candidate_fact_repair_v1":
        entries = [(index, item) for index, item in entries
                   if repair_by_id.get(f"{modality}_{index + 1:03d}", {}).get("operations")]
    if shared and not safe_variant and modality == "text" and not text_use_plan:
        prepared = independent_text_drafts(entries, prepare_with_audit,
            source_facts=lambda entry: _model_generation_context(
                knowledge, entry[1], reasoning, "text", "", "", None).get("source_facts", []),
            entity_label=record_label, request_budget=text_attempt_budget)
    elif shared and not safe_variant and modality == "text":
        prepared = []
        for entry in entries:
            if text_attempts + MIN_TEXT_CANDIDATE_REQUESTS > text_attempt_budget:
                break
            rejected, all_calls, retry = [], [], None
            retained_plan, rejected_plans = None, []
            body_failures = replans = body_rewrites = 0
            duplicate_facts = _model_generation_context(
                knowledge, entry[1], reasoning, "text", "", "", None,
            ).get("source_facts", [])
            for attempt in range(MAX_TEXT_REWRITES + 1):
                base = None
                duplicate_check = None
                try:
                    base, calls = prepare_with_audit(entry, retry)
                    if not calls:
                        calls = [{"stage": "stage3_generation", "modality": "text",
                                  "candidate_id": base["candidate_id"], "status": "generated",
                                  "response_text": base["generated_content"]["value"]}]
                    text = base["generated_content"]["value"]
                    reason, duplicate_of = (None if text.strip() else "empty_text"), None
                    if text.strip():
                        duplicate_check = analyze_text_duplicates(text, previous_presentations,
                            source_facts=duplicate_facts, entity_label=record_label)
                        if duplicate_check["status"] == "duplicate":
                            reason = duplicate_check["reason"]
                            duplicate_of = previous_candidate_ids[duplicate_check["duplicate_index"]]
                        base["metadata"]["text_duplicate_check"] = deepcopy(duplicate_check)
                except TextPresentationValidationError as exc:
                    calls = [getattr(exc, "model_call", {"stage": "stage3_generation", "modality": "text",
                             "candidate_id": f"text_{entry[0] + 1:03d}", "status": "failed", "error": str(exc)})]
                    reason, duplicate_of = str(exc), None
                text_attempts += sum(max(1, len(call.get("sampling_attempts", []))) for call in calls)
                valid_plan = next((call.get("text_plan") for call in reversed(calls)
                                   if call.get("plan_validation") and call.get("text_plan")), None)
                if valid_plan is not None:
                    retained_plan = deepcopy(valid_plan)
                    body_failures += int(reason is not None)
                else:
                    retained_plan = None
                    body_failures = 0
                replan = retained_plan is None or body_failures >= TEXT_BODY_FAILURES_BEFORE_REPLAN
                minimum = MIN_TEXT_CANDIDATE_REQUESTS if replan else 1
                exhausted = (attempt == MAX_TEXT_REWRITES or
                             text_attempts + minimum > text_attempt_budget)
                accepted = base is not None and reason is None
                for call in calls:
                    call.update(modality="text", presentation_policy=TEXT_PRESENTATION_POLICY,
                                presentation_attempt=attempt,
                                presentation_disposition="accepted" if accepted else
                                    ("duplicate_skipped" if duplicate_of else "presentation_skipped") if exhausted else
                                    ("duplicate_rewrite" if duplicate_of else "presentation_rewrite"))
                    if reason:
                        call.update(duplicate_reason=reason, duplicate_of=duplicate_of)
                    if duplicate_check is not None:
                        call["text_duplicate_check"] = deepcopy(duplicate_check)
                all_calls.extend(calls)
                if accepted:
                    base["metadata"].update(presentation_rewrites=attempt,
                                            presentation_attempt_budget=text_attempt_budget,
                                            text_body_rewrites=body_rewrites, text_replans=replans)
                    previous_presentations.append(text)
                    previous_candidate_ids.append(base["candidate_id"])
                    if base["metadata"].get("text_plan"):
                        previous_text_plans.append(deepcopy(base["metadata"]["text_plan"]))
                    break
                if base is not None:
                    rejected.append(base["generated_content"]["value"])
                elif calls and valid_plan is not None:
                    draft = calls[-1].get("response_text", "")
                    if draft.strip():
                        rejected.append(draft)
                base = None
                if exhausted:
                    break
                retry = {"attempt": attempt + 1, "max_rewrites": MAX_TEXT_REWRITES,
                         "reason": reason, "duplicate_of": duplicate_of,
                         "rejected_texts": list(rejected),
                         "instruction": "Implement the valid writing plan in a newly worded body. "
                             "Keep EVERY shared fact and relation direction. Previous texts are not evidence; "
                             "do not add facts, omit facts, pad, or merely trim the rejected text."}
                if duplicate_check is not None:
                    retry["duplicate_check"] = deepcopy(duplicate_check)
                if not replan:
                    retry.update(retained_text_plan=deepcopy(retained_plan),
                                 rejected_text_plans=deepcopy(rejected_plans))
                    body_rewrites += 1
                else:
                    if retained_plan is not None:
                        rejected_plans.append(deepcopy(retained_plan))
                        replans += 1
                    retry.update(rejected_text_plans=deepcopy(rejected_plans),
                                 replanning_reason=reason,
                                 instruction="Choose a new concrete writing plan after repeated body failures. "
                                     "Keep EVERY shared fact and relation direction; previous drafts are not evidence.")
                    retained_plan = None
                    body_failures = 0
            prepared.append((base, all_calls))
    elif shared and not safe_variant:
        prepared = []
        image_attempts = 0
        image_attempt_budget = IMAGE_REQUESTS_PER_CANDIDATE * len(entries)

        def image_call_requests(calls):
            return sum(max(1, len(call.get("sampling_attempts", []))) for call in calls) or 1

        for entry in entries:
            if modality == "image" and image_attempts + MIN_IMAGE_CANDIDATE_REQUESTS > image_attempt_budget:
                break
            try:
                base, calls = prepare_with_audit(entry, remaining_request_budget=min(
                    IMAGE_REQUESTS_PER_CANDIDATE, image_attempt_budget - image_attempts))
            except ImageFocusValidationError as exc:
                call = getattr(exc, 'model_call', {})
                call.update(presentation_disposition='focus_rejected', presentation_policy=IMAGE_PRESENTATION_POLICY)
                call.setdefault('candidate_id', getattr(exc, 'candidate_id', f'image_{entry[0] + 1:03d}'))
                if getattr(exc, 'failure_code', None):
                    call.update(failure_code=exc.failure_code, failed_stage=exc.stage,
                                candidate_id=getattr(exc, 'candidate_id', f'image_{entry[0] + 1:03d}'))
                image_attempts += max(1, len(call.get('sampling_attempts', [])))
                prepared.append((None, [call]))
                continue
            if modality == "image":
                used_requests = image_call_requests(calls)
                image_attempts += used_requests
                all_calls = []
                rejected = []
                for attempt in range(MAX_PRESENTATION_REWRITES + 1):
                    duplicate = duplicate_image_prompt(base["positive_prompt"], previous_presentations)
                    for call in calls:
                        call.update(presentation_attempt=attempt,
                                    presentation_policy=IMAGE_PRESENTATION_POLICY)
                    if duplicate is None:
                        for call in calls:
                            call["presentation_disposition"] = "accepted"
                        all_calls.extend(calls)
                        base["metadata"]["presentation_rewrites"] = attempt
                        base["metadata"]["presentation_signature"] = image_presentation_signature(base["positive_prompt"])
                        base["metadata"]["presentation_attempt_budget"] = image_attempt_budget
                        previous_presentations.append(base["positive_prompt"])
                        if base['metadata'].get('focus_plan'):
                            previous_focus_plans.append(deepcopy(base['metadata']['focus_plan']))
                        if base['metadata'].get('image_description'):
                            previous_descriptions.append(base['metadata']['image_description'])
                        previous_candidate_ids.append(base["candidate_id"])
                        break
                    previous_index, reason = duplicate
                    duplicate_of = previous_candidate_ids[previous_index]
                    remaining_entity = image_attempt_budget - image_attempts
                    exhausted = (attempt == MAX_PRESENTATION_REWRITES
                        or remaining_entity < MIN_IMAGE_CANDIDATE_REQUESTS)
                    for call in calls:
                        call.update(presentation_disposition=("duplicate_skipped" if exhausted
                            else "duplicate_rewrite"), duplicate_of=duplicate_of, duplicate_reason=reason)
                    all_calls.extend(calls)
                    rejected.append(base["positive_prompt"])
                    if exhausted:
                        base = None
                        break
                    try:
                        retry_budget = remaining_entity
                        base, calls = prepare_with_audit(entry, {
                            "attempt": attempt + 1, "max_rewrites": MAX_PRESENTATION_REWRITES,
                            "reason": reason, "duplicate_of": duplicate_of,
                            "rejected_prompts": list(rejected),
                            "instruction": "Choose a complementary supported visual emphasis using the shared facts "
                                "and previous prompts. Vary useful attributes, perspective or composition without "
                                "a fixed framing sequence; changing punctuation or word order is insufficient.",
                        }, remaining_request_budget=retry_budget)
                    except ImageFocusValidationError as exc:
                        call = getattr(exc, 'model_call', {})
                        call.update(presentation_disposition='focus_rejected', presentation_policy=IMAGE_PRESENTATION_POLICY)
                        call.setdefault('candidate_id', getattr(exc, 'candidate_id', f'image_{entry[0] + 1:03d}'))
                        if getattr(exc, 'failure_code', None):
                            call.update(failure_code=exc.failure_code, failed_stage=exc.stage,
                                        candidate_id=getattr(exc, 'candidate_id', f'image_{entry[0] + 1:03d}'))
                        failed_requests = max(1, len(call.get('sampling_attempts', [])))
                        image_attempts += failed_requests
                        all_calls.append(call)
                        base = None
                        break
                    retry_requests = image_call_requests(calls)
                    image_attempts += retry_requests
                prepared.append((base, all_calls))
                continue
    elif workers > 1 and len(entries) > 1:
        with ThreadPoolExecutor(
            max_workers=min(workers, len(sequence)), thread_name_prefix="mmkgc-stage3",
        ) as executor:
            prepared = list(executor.map(prepare_with_audit, entries))
    else:
        prepared = [prepare_with_audit(entry) for entry in entries]

    # Keep rejected prompt diagnostics, then fill slots left after the prompt
    # search from accepted prompts without another LLM call.
    for base, candidate_calls in prepared:
        model_calls.extend(candidate_calls)
    planned = [base for base, _calls in prepared if base is not None
               and base.get("metadata", {}).get("repair_status") != "unchanged"]
    if shared and modality == 'image' and not safe_variant:
        # A rejected draft never becomes a source. Empty slots may still reuse
        # another fully reviewed prompt; its review is bound to its exact text.
        candidate_ids = [f'image_{index + 1:03d}' for index, _ in entries]
        planned = _fill_image_seed_variants(planned, candidate_ids)

    # Keep the shared local GPU pipeline on the caller thread.
    for base in planned:
        if modality == "image":
            if shared and not safe_variant and getattr(image_prompt_generator, 'semantic_review_version', None):
                from mmkgc.adapters.image_generation_review import require_reviews
                require_reviews(base['metadata'].get('semantic_reviews', []), base['metadata'].get('focus_plan', {}),
                                base['metadata'].get('image_description', ''), base['positive_prompt'])
            if image_generator is not None:
                edit = getattr(image_generator, "edit", None)
                parent_id = base.get("source_candidate_id")
                original_bytes = (source_image_bytes or {}).get(parent_id)
                if parent_id and callable(edit):
                    if not original_bytes:
                        raise ValueError("image reflection edit requires original candidate pixels")
                    edit_options = ({"text_edit_plan": base["image_text_edit"]} if base.get("image_text_edit") else {})
                    artifact = edit(entity_key, base["candidate_id"], base["positive_prompt"], "",
                        original_image_bytes=original_bytes, source_candidate_id=parent_id,
                        edit_region=(base.get("expression_target") or {}).get("edit_region"), **edit_options)
                else:
                    if base.get("image_text_edit"):
                        raise ValueError("source-bound text edits require an image edit adapter")
                    artifact = image_generator.generate(entity_key, base["candidate_id"], base["positive_prompt"], "")
                variant_metadata = {key: base['metadata'][key] for key in _IMAGE_VARIANT_METADATA
                                    if key in base['metadata']}
                variant_metadata.update({key: base[key] for key in ("reflection_kind", "expression_target", "image_text_edit")
                                         if key in base})
                if base["metadata"].get("expression_prompt_validation"):
                    variant_metadata["expression_prompt_validation"] = deepcopy(base["metadata"]["expression_prompt_validation"])
                artifact.metadata.update(deepcopy(variant_metadata))
                artifact.model_call.update(deepcopy(variant_metadata))
                model_calls.append(artifact.model_call)
                if artifact.image_bytes or artifact.metadata is not None:
                    image_artifacts.append(artifact)
                if artifact.image_bytes:
                    artifact_metadata = artifact.metadata
                    base["generated_content"] = {
                        "type": "image",
                        "value": base["positive_prompt"],
                        "image_path": artifact.relative_image_path,
                        "metadata_path": artifact.relative_metadata_path,
                        "prompt": base["positive_prompt"],
                        "width": artifact_metadata.get("width"),
                        "height": artifact_metadata.get("height"),
                        "steps": artifact_metadata.get("steps"),
                        "seed": artifact_metadata.get("seed"),
                    }
                    base["metadata"].update(
                        {
                            "status": "generated",
                            "generator": artifact_metadata.get("generator"),
                            "model_name": artifact_metadata.get("model_name"),
                            "model_path": artifact_metadata.get("model_path"),
                            "fallback_used": False,
                        }
                    )
                else:
                    artifact_metadata = artifact.metadata
                    base["metadata"].update(
                        {
                            "status": "failed",
                            "generator": artifact_metadata.get("generator"),
                            "fallback_used": False,
                            "error_type": artifact_metadata.get("error_type"),
                            "error_message": artifact_metadata.get("error_message"),
                        }
                    )
        candidates.append(base)
    return candidates, model_calls, image_artifacts


def relation_alternation_generation(
    record: Any,
    missing_mode: str,
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
    selection: dict[str, Any],
    text_generator: TextGenerator,
    image_prompt_generator: ImagePromptGenerator,
    image_generator: ImageGenerator | None = None,
    candidate_budget: int = 5,
) -> dict[str, Any]:
    """Generate deterministic Stage 3 text and image prompt candidates."""
    from mmkgc.adapters.entity_identity import require_identity_grounding
    require_identity_grounding(knowledge, record)
    entity_type = str(knowledge.get("entity_profile", {}).get("entity_type") or "entity")
    entity_key = str(getattr(record, "entity_key", None) or record.label)
    model_calls = []
    image_artifacts = []
    output = {
        "target_modalities": _target_modalities(missing_mode),
        "text_candidates": [],
        "image_candidates": [],
        "candidate_budget": candidate_budget,
    }
    if missing_mode == "text":
        output["text_candidates"], text_model_calls, _text_image_artifacts = _generate_modality_candidates(
            "text",
            entity_key,
            record.label,
            entity_type,
            knowledge,
            reasoning,
            selection,
            text_generator,
            image_prompt_generator,
            image_generator,
            candidate_budget,
        )
        model_calls.extend(text_model_calls)
        if _selection_payload(selection).get("schema_version") == FACT_SELECTION_SCHEMA:
            selected_status = _selection_payload(selection).get("status")
            accepted = len(output["text_candidates"])
            output["text_presentation_search"] = {
                "policy_version": TEXT_PRESENTATION_POLICY,
                "generation_mode": "planned" if getattr(getattr(text_generator, "config", None), "text_use_plan", False)
                                   else "independent",
                "status": "insufficient_evidence" if selected_status == "insufficient_evidence" else
                          "completed" if accepted == candidate_budget else "diversity_shortfall",
                "target_candidates": candidate_budget, "accepted_candidates": accepted,
                "shortfall": max(0, candidate_budget - accepted),
                "request_budget": (TEXT_REQUESTS_PER_CANDIDATE
                    if getattr(getattr(text_generator, "config", None), "text_use_plan", False)
                    else MAX_TEXT_REWRITES + 1) * candidate_budget,
                "requests": sum(max(1, len(call.get("sampling_attempts", []))) for call in text_model_calls),
                "duplicate_rewrites": sum(call.get("presentation_disposition") == "duplicate_rewrite"
                                          and "text_duplicate_review" not in call.get("generation_steps", [])
                                          for call in text_model_calls),
                "rejected_drafts": sum(call.get("presentation_disposition") != "accepted"
                                       and "text_duplicate_review" not in call.get("generation_steps", [])
                                       for call in text_model_calls),
                "duplicate_review_requests": sum(max(1, len(call.get("sampling_attempts", [])))
                                                 for call in text_model_calls if "text_duplicate_review" in call.get("generation_steps", [])),
                "duplicate_review_format_repairs": sum(call.get("format_repair_requests", 0) for call in text_model_calls),
                "duplicate_review_failures": sum("text_duplicate_review" in call.get("generation_steps", [])
                                                 and call.get("status") == "failed" for call in text_model_calls),
                "request_breakdown": {
                    "planning": sum(len(call.get("plan_calls", [])) for call in text_model_calls),
                    "body": sum("text_describe" in call.get("generation_steps", []) for call in text_model_calls),
                    "duplicate_review": sum(1 for call in text_model_calls if "text_duplicate_review" in call.get("generation_steps", [])),
                    "review_format_repair": sum(call.get("format_repair_requests", 0) for call in text_model_calls),
                },
            }
    if missing_mode == "image":
        output["image_candidates"], image_model_calls, image_artifacts = _generate_modality_candidates(
            "image",
            entity_key,
            record.label,
            entity_type,
            knowledge,
            reasoning,
            selection,
            text_generator,
            image_prompt_generator,
            image_generator,
            candidate_budget,
        )
        model_calls.extend(image_model_calls)
        if _selection_payload(selection).get("schema_version") == FACT_SELECTION_SCHEMA:
            drafts = [call for call in image_model_calls if call.get("modality") == "image_prompt"]
            variants = sum(candidate['metadata'].get('image_candidate_kind') == 'seed_variant'
                           for candidate in output['image_candidates'])
            unique_prompts = len(output['image_candidates']) - variants
            generated_count = sum(bool(artifact.image_bytes) for artifact in image_artifacts)
            semantic_failures = [{key: call[key] for key in ('candidate_id', 'failure_code', 'failed_stage') if key in call}
                                 for call in drafts if call.get('failure_code')]
            output["image_prompt_search"] = {
                "policy_version": IMAGE_PRESENTATION_POLICY,
                "status": ("generated" if generated_count >= candidate_budget else
                           "generation_partial" if generated_count else
                           "semantic_review_failed" if semantic_failures else "generation_empty"),
                "fill_policy": _IMAGE_FILL_POLICY,
                "prompt_strategy": "sequential_distinct_prompts_then_seed_variants",
                "target_candidates": candidate_budget,
                "accepted_candidates": len(output["image_candidates"]),
                "unique_prompt_count": unique_prompts,
                "seed_variant_count": variants,
                "generated_image_count": generated_count,
                "prompt_shortfall": max(0, candidate_budget - unique_prompts),
                "request_budget": IMAGE_REQUESTS_PER_CANDIDATE * candidate_budget,
                "requests": sum(max(1, len(call.get("sampling_attempts", []))) for call in drafts),
                "duplicate_rewrites": sum(call.get("presentation_disposition") == "duplicate_rewrite" for call in drafts),
                "focus_rejections": sum(call.get("presentation_disposition") == "focus_rejected" for call in drafts),
                "semantic_review_requests": sum(review.get('request_sent', False)
                                               for call in drafts for review in call.get('semantic_review_calls', [])),
                "semantic_failures": semantic_failures,
                "shortfall": max(0, candidate_budget - len(output["image_candidates"])),
            }
    return {
        "relation_alternation_generation": output,
        "model_calls": model_calls,
        "generated_image_artifacts": image_artifacts,
    }


def safer_relation_alternation_generation(
    record: Any,
    missing_mode: str,
    knowledge: dict[str, Any],
    reasoning: dict[str, Any],
    selection: dict[str, Any],
    text_generator: TextGenerator,
    image_prompt_generator: ImagePromptGenerator,
    image_generator: ImageGenerator | None = None,
    candidate_budget: int = 5,
    *,
    failed_ranking: Mapping[str, Any],
    attempt: int = 1,
    stage3_feedback: Mapping[str, Any] | None = None,
    source_image_bytes: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    """Regenerate Stage 3 candidates using Stage 4 generation feedback."""
    from mmkgc.adapters.entity_identity import require_identity_grounding
    require_identity_grounding(knowledge, record)
    feedback = dict(
        stage3_feedback
        if isinstance(stage3_feedback, Mapping)
        else build_stage3_feedback(failed_ranking, attempt=attempt)
    )
    entity_type = str(knowledge.get("entity_profile", {}).get("entity_type") or "entity")
    entity_key = str(getattr(record, "entity_key", None) or record.label)
    model_calls = []
    image_artifacts = []
    output = {
        "target_modalities": _target_modalities(missing_mode),
        "text_candidates": [],
        "image_candidates": [],
        "candidate_budget": candidate_budget,
        "stage3_regeneration": feedback,
    }
    if missing_mode == "text":
        output["text_candidates"], text_model_calls, _text_image_artifacts = _generate_modality_candidates(
            "text",
            entity_key,
            record.label,
            entity_type,
            knowledge,
            reasoning,
            selection,
            text_generator,
            image_prompt_generator,
            image_generator,
            candidate_budget,
            regeneration_feedback=feedback,
            source_image_bytes=source_image_bytes,
        )
        model_calls.extend(text_model_calls)
    if missing_mode == "image":
        output["image_candidates"], image_model_calls, image_artifacts = _generate_modality_candidates(
            "image",
            entity_key,
            record.label,
            entity_type,
            knowledge,
            reasoning,
            selection,
            text_generator,
            image_prompt_generator,
            image_generator,
            candidate_budget,
            regeneration_feedback=feedback,
            source_image_bytes=source_image_bytes,
        )
        model_calls.extend(image_model_calls)
    return {
        "relation_alternation_generation": output,
        "model_calls": model_calls,
        "generated_image_artifacts": image_artifacts,
    }


def build_stage3_feedback(
    failed_ranking: Mapping[str, Any],
    *,
    attempt: int,
    generation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if any(
        item.get("observation") is not None
        for section in ("text_ranking", "image_ranking")
        for item in failed_ranking.get(section, {}).get(
            "ranked_candidates", failed_ranking.get(section, {}).get("rejected_candidates", []),
        )
    ):
        return _fact_stage3_feedback(failed_ranking, attempt, generation or {})
    candidate_feedback: list[dict[str, Any]] = []
    hard: list[str] = []
    soft: list[str] = []
    for section_name, candidate_key, modality in (
        ("text_ranking", "rejected_candidates", "text"),
        ("image_ranking", "rejected_candidates", "image"),
        ("pair_ranking", "ranked_pairs", "pair"),
    ):
        section = failed_ranking.get(section_name, {})
        if not isinstance(section, Mapping):
            continue
        items = section.get(candidate_key, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, Mapping):
                continue
            gate = item.get("hard_gate", {})
            if not isinstance(gate, Mapping):
                continue
            item_hard = _stage3_repairable_codes(gate.get("hard_violations", []))
            item_soft = _stage3_repairable_codes(gate.get("soft_violations", []))
            if not item_hard and not item_soft:
                continue
            hard.extend(item_hard)
            soft.extend(item_soft)
            codes = _unique_strings([*item_hard, *item_soft])
            candidate_feedback.append(
                {
                    "candidate_id": str(
                        item.get("candidate_id")
                        or item.get("pair_id")
                        or "unknown"
                    ),
                    "modality": modality,
                    "hard_violations": item_hard,
                    "soft_violations": item_soft,
                    "evidence": _string_values(gate.get("evidence", [])),
                    "reason": str(
                        item.get("ranking_reason")
                        or gate.get("reason")
                        or "Stage 4 flagged the candidate for revision"
                    ),
                    "repair_actions": _repair_actions(codes),
                    "preserve": list(_STAGE3_PRESERVE),
                }
            )

    hard = _unique_strings(hard)
    soft = _unique_strings(soft)
    codes = _unique_strings([*hard, *soft])
    return {
        "attempt": max(1, int(attempt)),
        "target_modality": _feedback_modality(candidate_feedback),
        "hard_violations": hard,
        "soft_violations": soft,
        "candidate_feedback": candidate_feedback,
        "repair_actions": _repair_actions(codes),
        "preserve": list(_STAGE3_PRESERVE),
    }


def _fact_stage3_feedback(ranking: Mapping[str, Any], attempt: int, generation: Mapping[str, Any]) -> dict[str, Any]:
    """Repair only the best available candidate, with its own evidence and original prompt."""
    tasks = []
    originals = {
        item["candidate_id"]: item for modality in ("text", "image")
        for item in generation.get(f"{modality}_candidates", [])
    }
    for modality in ("text", "image"):
        section = ranking.get(f"{modality}_ranking", {})
        items = section.get("ranked_candidates", section.get("rejected_candidates", []))
        if not items:
            continue
        candidate = next((item for item in items if item["candidate_id"] == section.get("best_candidate_id")), None)
        if candidate is None:
            repairable = [item for item in items if repair_operations(item.get("observation") or {})]
            if not repairable:
                continue
            candidate = min(repairable, key=lambda item: (observation_priority(item), -float(item.get("final_score", 0))))
        observation = candidate.get("observation") or {}
        operations = repair_operations(observation)
        if not operations:
            continue
        candidate_id = candidate["candidate_id"]
        original = originals.get(candidate_id, candidate)
        preserve = [item["expected"] for item in observation.get("fact_checks", [])
                    if item["status"] == "supported" and item["confidence"] >= REPAIR_CONFIDENCE]
        actions = [
            (f"remove unsupported content: {item['observed']}" if item["action"] == "remove" else
             f"correct the attribution in {item['quote']} using supported fact: {item['expected']}" if item["action"] == "correct_scope" else
             f"{item['action']} the content for {item['check_id']} using supported fact: {item['expected']}")
            for item in operations
        ]
        tasks.append({
            "candidate_id": candidate_id, "source_candidate_id": candidate_id, "modality": modality,
            "observation": deepcopy(observation), "operations": operations,
            "previous_content": deepcopy(original.get("generated_content", {})),
            "previous_candidate": deepcopy(original),
            "previous_prompt": original.get("positive_prompt") or original.get("prompt_or_instruction", ""),
            "repair_route": "review_prompt" if modality == "image" else "edit_text",
            **({"text_repair_mode": "patch", "text_repair_attempt": 1} if modality == "text" else {}),
            "repair_actions": actions, "preserve": [*_STAGE3_PRESERVE, *preserve],
            "hard_violations": ["unsupported_claim"] if any(item["action"] == "remove" for item in operations) else [],
            "soft_violations": ["fact_repair_required"],
        })
    return {
        "schema_version": "candidate_fact_repair_v1", "attempt": max(1, int(attempt)),
        "reflection_policy": TEXT_REFLECTION_POLICY if tasks and all(task["modality"] == "text" for task in tasks) else REFLECTION_POLICY,
        "target_modality": _feedback_modality(tasks), "candidate_feedback": tasks,
        "repair_needed": bool(tasks), "repair_actions": [],
        "hard_violations": [], "soft_violations": [], "preserve": list(_STAGE3_PRESERVE),
    }


def route_image_repairs(feedback: Mapping[str, Any], reviewer) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Review only selected image repairs; ambiguous or unavailable reviews abstain."""
    result = deepcopy(dict(feedback))
    tasks, skipped, calls = [], deepcopy(result.get("skipped_repairs", [])), []
    for task in result.get("candidate_feedback", []):
        if task["modality"] != "image":
            tasks.append(task)
            continue
        if task.get("reflection_kind") == "expression" or task.get("image_text_edit"):
            tasks.append(task)
            continue
        started = time.perf_counter()
        call = {"scorer": "gpt4omini_judge", "kind": "image_prompt_review", "candidate_id": task["candidate_id"],
                "raw_score": None, "normalized_score": None}
        try:
            if not callable(reviewer):
                raise RuntimeError("image prompt reviewer unavailable")
            review = reviewer(task["previous_candidate"], task["operations"])
            expected = {item.get("check_id", item.get("claim_id")) for item in task["operations"]}
            checks = review["observation"]["fact_checks"]
            if len(checks) != len(expected) or {item["check_id"] for item in checks} != expected:
                raise ValueError("prompt review must cover the same repair issues")
            decisive = all(item["confidence"] >= REPAIR_CONFIDENCE and item["verification_mode"] == "direct"
                           and item["status"] in {"supported", "contradicted", "missing"} for item in checks)
            route = ("resample" if all(item["status"] == "supported" for item in checks) else "edit_prompt") if decisive else "skip"
            task.update(repair_route=route, prompt_review=review["observation"])
            call.update(status="observed", model_name=review.get("model_name"), details=review)
            if route == "skip":
                task["skip_reason"] = "prompt_assessment_uncertain"
        except Exception as exc:
            task.update(repair_route="skip", skip_reason="prompt_review_failed",
                        review_error_type=type(exc).__name__, review_error=str(exc))
            call.update(status="failed", details={"error_type": type(exc).__name__, "error": str(exc),
                        **getattr(exc, "details", {})})
        call["latency_ms"] = round((time.perf_counter() - started) * 1000)
        calls.append(call)
        (skipped if task["repair_route"] == "skip" else tasks).append(task)
    result.update(candidate_feedback=tasks, skipped_repairs=skipped, repair_needed=bool(tasks))
    return result, calls


def _stage3_repairable_codes(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return []
    return sorted(
        _unique_strings(
            [
                str(code)
                for code in values
                if str(code).strip() and str(code) not in _NON_STAGE3_VIOLATION_CODES
            ]
        )
    )


def _string_values(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return []
    return sorted(_unique_strings([str(value) for value in values if str(value).strip()]))


def _repair_actions(codes: list[str]) -> list[str]:
    return _unique_strings(
        [
            _STAGE3_REPAIR_ACTIONS.get(
                code,
                f"correct the Stage 4 flagged issue: {code}",
            )
            for code in codes
        ]
    )


def _feedback_modality(candidate_feedback: list[dict[str, Any]]) -> str:
    modalities = _unique_strings(
        [str(item.get("modality")) for item in candidate_feedback if item.get("modality")]
    )
    return modalities[0] if len(modalities) == 1 else "mixed"


def _feedback_facts(feedback: Mapping[str, Any]) -> list[str]:
    facts = [
        "Regenerate safer candidates using only graph-supported facts.",
        "Preserve entity identity, supported core attributes, and selected relation roles.",
    ]
    actions = feedback.get("repair_actions", [])
    if isinstance(actions, (list, tuple)) and actions:
        facts.append("Apply these Stage 3 repair actions: " + "; ".join(str(action) for action in actions))
    if feedback.get("operations"):
        facts.append("Candidate-specific repair data (not a source of new facts): " + json.dumps({
            key: feedback[key] for key in ("operations", "previous_content", "previous_prompt", "preserve") if key in feedback
        }, ensure_ascii=False))
    return facts


def _regeneration_candidate_metadata(feedback: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stage3_regeneration": True,
        "regeneration_attempt": int(feedback.get("attempt", 1) or 1),
        "regeneration_hard_violations": list(feedback.get("hard_violations", [])),
        "regeneration_soft_violations": list(feedback.get("soft_violations", [])),
    }


def _unique_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = str(value)
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
