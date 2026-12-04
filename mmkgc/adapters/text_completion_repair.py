"""Field-only Stage 1 repairs for text completion using original images."""
from __future__ import annotations

from copy import deepcopy
import json
import re

from mmkgc.adapters.json_contract import local_semantic_json_schema
from mmkgc.adapters.stage1_repair import KnowledgeRepairTask, TASK_KIND
from mmkgc.stages.triples import TRIPLE_SCHEMAS


def targeted_text_image_repair(inputs, response, errors):
    """Freeze successful fields; let the model repair only invalid source-bound fields.

    Unknown response shapes fall back to the caller's complete repair. No source
    citation, entity name, relation or direction is filled in by this function.
    """
    if (inputs.get("target_modality") != "text" or not inputs.get("image_modeling")
            or inputs.get("schema") not in TRIPLE_SCHEMAS
            or not isinstance(response, dict) or not errors):
        return None
    allowed = {
        "invalid_profile", "empty_profile_text", "invalid_evidence_refs",
        "unknown_evidence_ref", "invalid_triple_fields", "empty_triple_term",
        "unrelated_triple", "missing_original_image_ref", "missing_original_video_ref",
        "missing_original_audio_ref", "invalid_uncertainties", "invalid_uncertainty",
        "evidence_id_as_entity", "unknown_entity_id", "profile_target_mismatch",
    }
    fields = set()
    for error in errors:
        path = error.get("path", "")
        if error.get("code") not in allowed or not path.startswith("/"):
            return None
        fields.add(path)
    # A row replacement already owns any errors in that row's child fields.
    fields = tuple(sorted(path for path in fields
                          if not any(path.startswith(parent + "/") for parent in fields)))
    full_schema = local_semantic_json_schema("INPUT_JSON:\n" + json.dumps(inputs, ensure_ascii=False))
    field_schemas = {}
    for path in fields:
        node, current = full_schema, response
        parts = path.strip("/").split("/")
        for index, part in enumerate(parts):
            if node.get("type") == "array" and part.isdigit():
                node = node.get("items")
                if not isinstance(current, list) or int(part) >= len(current):
                    return None
                current = current[int(part)]
            else:
                node = node.get("properties", {}).get(part)
                if not isinstance(current, dict):
                    return None
                # The final field may be missing; its parent must already exist.
                if index < len(parts) - 1 and part not in current:
                    return None
                current = current.get(part)
            if not isinstance(node, dict):
                return None
        field_schemas[path] = deepcopy(node)
    deletable = tuple(path for path in fields if re.fullmatch(r"/extracted_triples/\d+", path))
    for path in deletable:
        field_schemas[path] = {"anyOf": [field_schemas[path], {"type": "null"}]}

    def obj(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    schema = obj({"fields": obj(field_schemas), "facts": obj({})})
    payload = {
        "repair_kind": TASK_KIND,
        "target_modality": "text",
        "source_input": inputs,
        "validation_errors": errors,
        "fields_to_replace": list(fields),
        "facts_to_replace": [],
        "invalid_fields": {path: _value_at(response, path) for path in fields},
        "response_schema": schema,
        "response_template": {"fields": {path: None for path in fields}, "facts": {}},
    }
    prompt = (
        "Repair ONLY the requested Stage 1 fields for TEXT completion using the attached original images "
        "and source_input. invalid_fields is a rejected draft, NEVER evidence. All other response fields "
        "are frozen; do not repeat or change them. Return exactly fields and facts as shown in "
        "response_template, with facts: {}. Field keys are exact JSON pointers. Repair each value using "
        "its response_schema and the original evidence. Preserve subject/relation/object roles and "
        "negation; the target must keep its exact supplied label. Each description citation must "
        "include its OWN supporting original image ID. Do not fabricate a citation to satisfy format: "
        "reinspect the attached original and return only evidence-supported values. If an invalid triple "
        "cannot be supported, return null for its whole-row pointer to withdraw it. Valid rows stay "
        "frozen; never invent a replacement or use an evidence ID as an entity. Return compact JSON only, no Markdown.\n"
        "INPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False)
    )
    return KnowledgeRepairTask(fields=fields, facts=(), schema=schema, prompt=prompt, deletable_fields=deletable)


def targeted_observation_repair(inputs, response, errors):
    """A rejected row may be replaced or withdrawn; accepted rows stay frozen."""
    from mmkgc.text_completion.image_observations import CONTRACT, FIELDS, WIRE_FIELDS, response_schema
    if not isinstance(response, dict) or set(response) not in (FIELDS, WIRE_FIELDS) or not errors:
        return None
    fields = set()
    for error in errors:
        path = error.get("path", "")
        row = re.match(r"/observations/(\d+)(?:/|$)", path)
        if row:
            if not isinstance(response["observations"], list) or int(row[1]) >= len(response["observations"]):
                return None
            fields.add("/observations/" + row[1])
        elif path.startswith("/entity_profile"):
            fields.add("/entity_profile")
        elif path.startswith("/image_match"):
            fields.add("/image_match")
        elif path.startswith("/uncertain_aspects"):
            fields.add("/uncertain_aspects")
        else:
            return None
    fields = tuple(sorted(fields))
    root = response_schema()["properties"]
    root["entity_profile"] = {"type": "object", "properties": {"primary_type": {"type": "string"},
        "core_identity": {"type": "string"}, "evidence_refs": {"type": "array", "items": {"type": "string"}}},
        "required": ["primary_type", "core_identity", "evidence_refs"], "additionalProperties": False}
    deletable = tuple(path for path in fields if path.startswith("/observations/"))
    schemas = {path: ({"anyOf": [root["observations"]["items"], {"type": "null"}]} if path in deletable
                      else root[path[1:]]) for path in fields}
    def obj(properties):
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    schema = obj({"fields": obj(schemas), "facts": obj({})})
    payload = {"repair_kind": TASK_KIND, "image_observation_contract": CONTRACT,
        "target_modality": "text", "source_input": inputs, "validation_errors": errors,
        "fields_to_replace": list(fields), "facts_to_replace": [],
        "invalid_fields": {path: _value_at(response, path) for path in fields},
        "response_schema": schema, "response_template": {"fields": {path: None for path in fields}, "facts": {}}}
    prompt = (
        "Reinspect the attached original image. Repair only fields_to_replace. All other fields and "
        "observations are frozen. For each invalid observation either replace its entire object with "
        "a supported observation, or return null to withdraw it; never invent a claim to avoid deletion. "
        "An observation has observed_subject, relation, object, evidence_refs. Use a descriptive depicted "
        "subject such as a person in the poster; E IDs name only supplied entities, I/D/S IDs are evidence "
        "references only. Do not assign a person's clothes to the film itself. A face cannot establish "
        "identity or biography. For profile keep the exact target name and use type entity if uncertain. "
        "Report a different visible identifying title as image_match mismatched; uncertain identity still "
        "allows neutral image observations. Cite the actual supporting original. Return exactly fields "
        "and facts, with facts: {}, following response_schema. Return compact JSON only.\nINPUT_JSON:\n"
        + json.dumps(payload, ensure_ascii=False))
    return KnowledgeRepairTask(fields, (), schema, prompt, deletable)


def _value_at(response, path):
    current = response
    for part in path.strip("/").split("/"):
        current = current[int(part)] if isinstance(current, list) else current.get(part)
    return current
