"""Scope image extraction batches and merge their source-bound triples."""
from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from mmkgc.adapters.image_knowledge import image_modeling_entries
from mmkgc.stages.triples import apply_triple_response


def image_batch_input(inputs: dict[str, Any], original_refs: set[str]) -> dict[str, Any]:
    """Expose only descriptions and image IDs whose originals accompany this request."""
    result = deepcopy(inputs)
    entries = image_modeling_entries(inputs.get("image_modeling", {}))
    inactive = {ref for entry in entries if entry["original_image_ref"] not in original_refs
                for ref in (entry["original_image_ref"], entry["description_evidence_ref"])}
    result["evidence_catalog"] = [item for item in result["evidence_catalog"]
                                  if item["evidence_id"] not in inactive]
    modeling = result.get("image_modeling", {})
    if "images" in modeling:
        modeling["images"] = [entry for entry in modeling["images"] if entry["original_image_ref"] in original_refs]
        context = result["existing_modalities"]
        context["image_summaries"] = [entry for entry in context["image_summaries"]
                                      if entry["original_image_ref"] in original_refs]
        context["image_paths"] = [entry["original_image"]["asset"] for entry in modeling["images"]]
    return result


def merge_image_batches(inputs: dict[str, Any], batches: list[dict[str, Any]]) -> dict[str, Any]:
    """Rebind all batches once, assigning stable fact IDs and unioning exact duplicates."""
    if len(batches) == 1:
        return batches[0]
    source_refs = {item["evidence_id"] for item in inputs["evidence_catalog"]
                   if item.get("source") == "existing_modality"}
    triples, gaps, seen_gaps = [], [], set()
    profile = deepcopy(batches[0]["stage1_v3"]["entity_profile"])
    for batch in batches:
        for fact in batch["relation_facts"]:
            refs = [ref for ref in fact["evidence_refs"] if ref in source_refs]
            if refs:
                triples.append({**{key: fact[key] for key in ("subject", "relation", "object")},
                                "evidence_refs": refs})
        for gap in batch["uncertainties"]:
            key = json.dumps(gap, sort_keys=True, ensure_ascii=False)
            if key not in seen_gaps:
                gaps.append(deepcopy(gap))
                seen_gaps.add(key)
        other = batch["stage1_v3"]["entity_profile"]
        if all(other[key] == profile[key] for key in ("primary_type", "core_identity")):
            profile["evidence_refs"] = sorted(set(profile["evidence_refs"] + other["evidence_refs"]))
    result = apply_triple_response(inputs, {"entity_profile": profile,
        "extracted_triples": triples, "uncertain_aspects": gaps})
    if "semantic_refinement" in batches[0]:
        result["semantic_refinement"] = deepcopy(batches[0]["semantic_refinement"])
    support = [batch["source_fact_validation"] for batch in batches if "source_fact_validation" in batch]
    if support:
        from mmkgc.adapters.source_fact_validation import SCHEMA
        if len(support) != len(batches) or any(report["target"] != inputs["entity"] for report in support):
            raise ValueError("Text extraction batches must all carry source support validation")
        result["source_fact_validation"] = {
            "schema_version": SCHEMA, "target": deepcopy(inputs["entity"]),
            "sources": list({source["evidence_id"]: deepcopy(source) for report in support
                             for source in report["sources"]}.values()),
            "reviews": [deepcopy(record) for report in support for record in report["reviews"]],
            "review_requests": sum(report["review_requests"] for report in support),
            'review_cache_hits': sum(report.get('review_cache_hits', 0) for report in support),
        }
    reports = [deepcopy(batch['source_extraction']) for batch in batches if 'source_extraction' in batch]
    if reports:
        partial = any(report['status'] == 'partial' for report in reports)
        result['source_extraction'] = {'schema_version': 'source_extraction_report_v1',
            'status': 'partial' if partial else 'applied', 'batches': reports,
            'accepted_triple_count': sum(any(ref in source_refs for ref in fact['evidence_refs']) for fact in result['relation_facts']),
            'rejected_triple_count': sum(report['rejected_triple_count'] for report in reports),
            'unresolved_span_count': sum(report.get('unresolved_span_count', 0) for report in reports),
            'unresolved_spans': [deepcopy(span) for report in reports for span in report.get('unresolved_spans', [])],
            'excluded_triples': [item for report in reports for item in report.get('excluded_triples', [])]}
        if partial and 'semantic_refinement' in result:
            result['semantic_refinement']['status'] = 'partial'
    audits = [batch['image_fact_audit'] for batch in batches if 'image_fact_audit' in batch]
    if audits:
        from mmkgc.text_completion.image_facts import IMAGE_FACT_POLICY, annotate_image_facts
        # A wrong or unidentified image cannot decide the entity's type.
        if any(audit.get('contract') == IMAGE_FACT_POLICY for audit in audits):
            profiles = [batch['stage1_v3']['entity_profile'] for batch in batches
                        if batch.get('image_fact_audit', {}).get('image_match', {}).get('status') == 'matched']
            types = {value['primary_type'] for value in profiles}
            profile = ({'primary_type': 'entity', 'core_identity': inputs['entity']['label'], 'evidence_refs': []}
                       if len(types) != 1 else {**deepcopy(profiles[0]), 'evidence_refs': sorted({
                           ref for value in profiles for ref in value['evidence_refs']})})
            result['stage1_v3']['entity_profile'] = deepcopy(profile)
            result['entity_profile'].update(profile, entity_type=profile['primary_type'], type=profile['primary_type'],
                                            type_evidence=list(profile['evidence_refs']))
        failed = any(audit['status'] in {'failed', 'budget_exhausted', 'partial'} for audit in audits)
        annotate_image_facts(result, inputs, {
            'policy_version': IMAGE_FACT_POLICY, 'status': 'partial' if failed else 'checked_batches',
            'review_requests': sum(audit.get('review_requests', 0) for audit in audits),
            'batches': [{'fact_id_scope': 'batch_local', **deepcopy(audit)} for audit in audits],
            'observations': [item for audit in audits for item in audit.get('observations', [])],
            'image_coverage': [item for audit in audits for item in audit.get('image_coverage', [])],
        })
    return result
