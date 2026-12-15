"""Program-owned type, evidence and per-observation admission rules."""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import re
import unicodedata


FAMILIES = ("person", "place", "organization", "work", "concrete_object", "occupation",
            "object_class", "action", "property", "abstract_concept", "other")
SCOPES = ("individual", "class", "concept", "unknown")
CATEGORIES = ("subject_appearance", "clothing_accessory", "background", "other_subject",
              "lighting_composition", "text_symbol")
SUBJECTS = ("person", "place", "building", "object", "animal", "plant", "symbol", "text", "scene", "none", "unknown")
PERMISSIONS = ("allow", "forbid", "context_required")

# These are constraints on collected P31 statements, not an inferred ontology closure.
# Unmapped types remain subject to the cited model assessment.
TYPE_CONSTRAINTS = {
    "Q5": ("person", "individual"),
    "Q28640": ("occupation", "class"),
    "Q58635633": ("occupation", "class"),
    "Q4164871": ("occupation", "class"),
    "Q188451": ("abstract_concept", "concept"),
    "Q862597": ("abstract_concept", "concept"),
    "Q47154513": ("object_class", "class"),
    "Q136908428": ("object_class", "class"),
    "Q11424": ("work", "individual"),
}
TYPE_LABEL_CONSTRAINTS = {
    "human": ("person", "individual"), "profession": ("occupation", "class"),
    "occupation": ("occupation", "class"), "media profession": ("occupation", "class"),
    "position": ("occupation", "class"), "music genre": ("abstract_concept", "concept"),
    "musical form": ("abstract_concept", "concept"), "musical technique": ("abstract_concept", "concept"),
    "structural class of chemical entities": ("object_class", "class"),
    "nutrient group": ("object_class", "class"),
}
YEAR = re.compile(r"(?<!\d)(?:1\d{3}|2\d{3})(?!\d)")
HUE = re.compile(r"\b(?:red|blue|green|yellow|orange|pink|purple|brown|cyan|magenta)\b|红色|蓝色|绿色|黄色|紫色|棕色", re.I)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def names_in_caption(row, caption):
    """A conservative name anchor; name presence alone never proves visible identity."""
    alignment = row["alignment"]
    names = [row["label"], *alignment.get("labels", {}).values()]
    names.extend(name for aliases in alignment.get("aliases", {}).values() for name in aliases)
    caption = normalized(caption)
    for name in names:
        name = normalized(name)
        if len(name) < (3 if name.isascii() else 2):
            continue
        if name.isascii():
            if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", caption):
                return True
        elif name in caption:
            return True
    return False


def constrain_source(source, evidence):
    result = deepcopy(source)
    result["program_reasons"] = []
    for entry in evidence:
        if entry["kind"] != "wikidata_type":
            continue
        expected = TYPE_CONSTRAINTS.get(entry.get("qid")) or TYPE_LABEL_CONSTRAINTS.get(normalized(entry.get("label", "")))
        if expected and (source["entity_family"], source["entity_scope"]) != expected:
            result["program_reasons"].append("source_type_conflict:" + entry["id"])
    if result["program_reasons"] and source["status"] == "pass":
        result.update(status="uncertain", model_status=source["status"])
    return result


def temporal_evidence_groups(evidence):
    asset_ids, target_ids = [], []
    for entry in evidence:
        if not YEAR.search(entry["text"]):
            continue
        if entry["kind"] == "asset_metadata" and entry.get("field") in {"DateTimeOriginal", "ImageDescription"}:
            asset_ids.append(entry["id"])
        elif entry["kind"] == "asset_statement" and entry.get("has_time_qualifier"):
            asset_ids.append(entry["id"])
        elif entry["kind"] == "local_description":
            target_ids.append(entry["id"])
        elif entry["kind"] == "wikidata_attribute" and entry.get("property") in {"P569", "P570", "P571", "P576", "P577"}:
            target_ids.append(entry["id"])
    return asset_ids, target_ids


def pixel_color_mode(pixels):
    from PIL import Image, ImageChops

    with Image.open(BytesIO(pixels)) as image:
        red, green, blue = image.convert("RGB").split()
        difference = max(ImageChops.difference(red, green).getextrema()[1],
                         ImageChops.difference(red, blue).getextrema()[1])
    return "monochrome" if difference <= 2 else "color"


def visual_conflicts(visual, color_mode):
    reasons = []
    if visual["subject_count"] == "none" and visual["subject_category"] != "none":
        reasons.append("subject_count_category_conflict")
    if color_mode == "monochrome":
        if visual["color_mode"] == "color":
            reasons.append("pixel_color_mode_conflict")
        if any(obs["attribute"] == "color" and HUE.search(obs["text"]) for obs in visual["observations"]):
            reasons.append("monochrome_image_has_chromatic_claim")
    if visual["face_visibility"] in {"not_visible", "not_applicable"} and any(
            obs["attribute"] == "face" and obs["subject"] == "main_subject" for obs in visual["observations"]):
        reasons.append("face_detail_without_visible_face")
    return reasons


def material_decision(source, visual, usage, asset, evidence):
    """Return a use, effective time status and auditable reasons; never grant auto-use."""
    decision, reasons = usage["decision"], []
    time_status = usage["temporal_status"]
    asset_time, target_time = temporal_evidence_groups(evidence)
    if time_status != "unknown" and not (
            set(usage["asset_time_evidence_ids"]) & set(asset_time)
            and set(usage["target_time_evidence_ids"]) & set(target_time)):
        time_status = "unknown"
        reasons.append("temporal_conclusion_not_grounded")
    captions = {entry["id"] for entry in evidence if entry["kind"] == "asset_metadata"
                and entry.get("field") in {"ImageDescription", "ObjectName"}}
    anchored = {entry["id"] for entry in evidence if entry["id"] in captions and entry.get("target_name_match")}

    def restrict(value, reason):
        reasons.append(reason)
        return value, time_status, reasons

    if source["status"] != "pass":
        reasons.extend(source.get("program_reasons", []))
        return restrict("reject" if source["status"] == "reject" else "uncertain", "source_semantics_not_passed")
    if decision == "reject" or usage["subject_relation"] == "conflict":
        return restrict("reject", "subject_or_usage_rejected")
    if usage["subject_relation"] == "related_subject":
        return restrict("reject", "related_subject_cannot_replace_target")
    if decision == "uncertain" or usage["subject_relation"] == "unknown":
        return restrict("uncertain", "subject_relation_unconfirmed")
    if not set(usage["subject_evidence_ids"]) & captions:
        return restrict("uncertain", "subject_requires_caption_evidence")
    if usage["subject_relation"] == "exact_target" and (
            usage["subject_binding"] != "explicit_caption" or not set(usage["subject_evidence_ids"]) & anchored):
        return restrict("uncertain", "exact_subject_not_grounded")
    if visual.get("program_reasons"):
        reasons.extend(visual["program_reasons"])
        return restrict("uncertain", "visual_observation_conflict")
    if visual["subject_count"] in {"none", "unknown"} or visual["subject_category"] in {"none", "unknown"}:
        return restrict("uncertain", "visible_subject_unconfirmed")
    if visual["visibility"] != "clear":
        return restrict("uncertain", "usable_material_requires_clear_subject")
    if time_status == "mismatch":
        return restrict("uncertain", "temporal_context_mismatch")

    symbolic = bool(set(asset["kinds"]) & {"logo", "poster"}) or visual["media_kind"] in {"logo", "poster"}
    example = source["entity_scope"] in {"class", "concept"} or source["entity_family"] in {
        "occupation", "object_class", "action", "property", "abstract_concept"}
    example = example or usage["subject_relation"] in {"example", "target_part", "associated_place"}
    if decision == "appearance_reference":
        if symbolic:
            decision = "identity_material"
            reasons.append("symbolic_media_is_not_appearance")
        elif example or visual["media_kind"] in {"map", "diagram"}:
            decision = "scene_example"
            reasons.append("example_cannot_define_entity_appearance")
        elif source["entity_scope"] != "individual" or source["entity_family"] not in {"person", "place", "concrete_object"}:
            return restrict("uncertain", "appearance_requires_concrete_target")
        elif visual["media_kind"] != "photograph":
            return restrict("uncertain", "appearance_requires_clear_photo")
        else:
            expected = {"person": {"person"}, "place": {"place", "building", "scene"},
                        "concrete_object": {"object", "building", "animal", "plant"}}[source["entity_family"]]
            if visual["subject_category"] not in expected:
                return restrict("uncertain", "target_visible_category_conflict")
            if source["entity_family"] == "person" and visual["subject_count"] != "one":
                return restrict("uncertain", "person_appearance_requires_single_subject")
            if time_status != "compatible":
                return restrict("uncertain", "appearance_requires_grounded_time")
    if decision == "identity_material":
        if not symbolic or visual["media_kind"] not in {"logo", "poster"}:
            return restrict("uncertain", "identity_material_requires_symbolic_media")
        if usage["subject_relation"] != "exact_target":
            return restrict("uncertain", "identity_material_requires_exact_target")
    return decision, time_status, reasons


def detail_permissions(decision, visual, usage, observations, time_status):
    permissions = {item["observation_id"]: item for item in usage["detail_permissions"]}
    result = []
    for observation in observations:
        requested = permissions[observation["id"]]
        item = {**observation, "requested_permission": requested["permission"], "permission": requested["permission"],
                "reason": requested["reason"], "program_reasons": [],
                "applicable_period": {"scope": observation["temporal_scope"], "status": time_status,
                    "asset_evidence_ids": usage["asset_time_evidence_ids"],
                    "target_evidence_ids": usage["target_time_evidence_ids"]}}

        def limit(permission, reason):
            if item["permission"] != "forbid":
                item["permission"] = permission
            item["program_reasons"].append(reason)

        if decision == "reject":
            limit("forbid", "material_rejected")
        elif observation["visibility"] != "clear" or observation["subject"] in {"unknown", "other_subject"}:
            limit("forbid", "detail_not_clearly_on_target")
        elif observation["category"] == "other_subject":
            limit("forbid", "other_subject_cannot_transfer")
        elif observation["attribute"] == "face" and visual["face_visibility"] != "clear":
            limit("forbid", "face_not_clearly_visible")
        elif decision == "uncertain":
            limit("context_required", "material_not_admitted")
        elif time_status != "compatible" or observation["temporal_scope"] == "unknown":
            limit("context_required", "detail_period_requires_context")
        elif decision == "scene_example":
            limit("context_required", "example_requires_generation_context")
        elif observation["subject"] != "main_subject":
            limit("context_required", "background_requires_generation_context")
        elif decision == "identity_material" and observation["category"] != "text_symbol":
            limit("context_required", "identity_use_limited_to_symbol")
        elif decision == "appearance_reference" and (observation["category"] != "subject_appearance"
                or observation["attribute"] in {"pose", "text", "style", "lighting"}):
            limit("context_required", "detail_requires_generation_context")
        result.append(item)
    return result
