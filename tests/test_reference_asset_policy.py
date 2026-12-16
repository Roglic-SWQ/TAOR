"""Regressions for observed identity, observation and detail-permission failures."""
from copy import deepcopy
import json

from PIL import Image
import pytest

from mmkgc.reference_assets.client import digest
from mmkgc.reference_assets.review import QwenReferenceReviewer, review_row, source_evidence
from test_reference_asset_review import observation, prepared


@pytest.mark.parametrize("qid,label,family", [
    ("Q28640", "profession", "person"),
    ("Q58635633", "media profession", "person"),
    ("Q188451", "music genre", "work"),
    ("Q862597", "musical form", "work"),
    ("Q47154513", "structural class of chemical entities", "work"),
])
def test_collected_types_block_professions_and_classes_misread_as_individuals(prepared, qid, label, family):
    root, row, reviewer, server = prepared
    row["alignment"]["types"] = {qid: {"en": {"value": label}}}
    server.family = family
    reviewed = review_row(row, reviewer, root)
    source = reviewed["reference_review"]["source"]
    assert source["status"] == "uncertain" and source["model_status"] == "pass"
    assert any(reason.startswith("source_type_conflict:") for reason in source["program_reasons"])
    assert not reviewed["assets"][0]["appearance_reference_approved"]
    assert reviewed["assets"][0]["review"]["allowed_details"] == []


def test_correctly_classified_profession_is_only_a_scene_example(prepared):
    root, row, reviewer, server = prepared
    row["alignment"]["types"] = {"Q28640": {"en": {"value": "profession"}}}
    server.family, server.relation = "occupation", "example"
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "scene_example"
    assert not review["appearance_reference_approved"] and not review["allowed_details"]
    assert review["detail_permissions"][0]["permission"] == "context_required"


def test_matching_names_alone_cannot_pass_source_review_or_populate_cache(prepared):
    root, row, reviewer, server = prepared

    def names_only(task, result, inputs):
        if task == "source_semantics":
            for side in ("local", "wikidata"):
                result[side + "_evidence_ids"] = [next(e["id"] for e in inputs["evidence"] if e["kind"] == side + "_label")]
        return result

    server.transform = names_only
    reviewed = review_row(row, reviewer, root)
    assert reviewed["reference_review"]["status"] == "error"
    assert "Review JSON contract failed" in reviewed["reference_review"]["error_message"]
    assert len(server.requests) == 2
    assert not list(reviewer.cache_dir.glob("*.json"))


def test_person_target_with_chair_in_pixels_cannot_be_appearance_reference(prepared):
    root, row, reviewer, server = prepared
    server.subject_category, server.face_visibility = "object", "not_applicable"
    server.observations = [observation("A wooden chair is visible.", attribute="shape")]
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain"
    assert "target_visible_category_conflict" in review["program_reasons"]
    assert not review["allowed_details"]


def test_place_with_no_visible_subject_cannot_be_admitted(prepared):
    root, row, reviewer, server = prepared
    row["alignment"]["types"] = {"Q515": {"en": {"value": "city"}}}
    server.family, server.subject_category, server.count = "place", "none", "none"
    server.face_visibility = "not_applicable"
    server.observations = [observation("A blank white surface is visible.", attribute="shape")]
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain"
    assert "visible_subject_unconfirmed" in review["program_reasons"]


def test_monochrome_portrait_cannot_authorize_invented_clothing_colors(prepared):
    root, row, reviewer, server = prepared
    asset = row["assets"][0]
    path = root / asset["local_path"]
    Image.new("RGB", (128, 128), "gray").save(path, format="PNG")
    asset["download"]["sha256"] = digest(path.read_bytes())
    server.color_mode = "monochrome"
    server.observations.append(observation("The shirt has red, white and black checks.",
                                           category="clothing_accessory", attribute="color"))
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain" and not review["allowed_details"]
    assert "monochrome_image_has_chromatic_claim" in review["program_reasons"]


@pytest.mark.parametrize("visibility", ["not_visible", "not_applicable", "partial", "unknown"])
def test_face_detail_requires_a_clearly_visible_face(prepared, visibility):
    root, row, reviewer, server = prepared
    server.face_visibility = visibility
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert not review["appearance_reference_approved"]
    assert review["detail_permissions"][0]["permission"] == "forbid"


@pytest.mark.parametrize("kind", ["asset_title", "asset_statement"])
def test_filename_or_p18_link_alone_cannot_establish_visible_identity(prepared, kind):
    root, row, reviewer, server = prepared

    def source_link_only(task, result, inputs):
        if task == "reference_usage":
            result["subject_evidence_ids"] = []
            result["evidence_ids"] = [next(e["id"] for e in inputs["evidence"] if e["kind"] == kind)]
        return result

    server.transform = source_link_only
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain"
    assert "subject_requires_caption_evidence" in review["program_reasons"]


def test_parent_studio_caption_cannot_prove_subsidiary_identity(prepared):
    root, row, reviewer, server = prepared
    row["label"] = "Fox Searchlight Pictures"
    row["alignment"]["labels"] = {"en": row["label"]}
    row["alignment"]["types"] = {"Q658255": {"en": {"value": "subsidiary company"}}}
    row["assets"][0]["metadata"]["ImageDescription"] = {
        "value": "Entrance to the studio lot of Fox Broadcasting Company in Century City in 2010."}
    server.family, server.decision = "organization", "identity_material"
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain"
    assert "exact_subject_not_grounded" in review["program_reasons"]


def test_campus_can_be_an_associated_place_example_but_not_the_organization(prepared):
    root, row, reviewer, server = prepared
    row["alignment"]["types"] = {"Q875538": {"en": {"value": "public university"}}}
    server.family, server.relation, server.binding = "organization", "associated_place", "association_only"
    server.subject_category, server.face_visibility = "building", "not_applicable"
    server.observations = [observation("The building has two towers.", attribute="shape")]
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "scene_example" and not review["allowed_details"]
    assert review["context_required_details"] == ["The building has two towers."]


def test_identity_material_cannot_be_a_generic_photograph(prepared):
    root, row, reviewer, server = prepared
    server.decision = "identity_material"
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain"
    assert "identity_material_requires_symbolic_media" in review["program_reasons"]


def test_unknown_time_cannot_approve_appearance(prepared):
    root, row, reviewer, server = prepared
    server.temporal = "unknown"
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["temporal_status"] == "unknown" and review["decision"] == "uncertain"
    assert "appearance_requires_grounded_time" in review["program_reasons"]
    assert not review["allowed_details"]


@pytest.mark.parametrize("side", ["asset_time_evidence_ids", "target_time_evidence_ids"])
def test_compatible_time_requires_separate_evidence_for_both_sides(prepared, side):
    root, row, reviewer, server = prepared

    def omit_period(task, result, inputs):
        if task == "reference_usage":
            result[side] = []
        return result

    server.transform = omit_period
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["usage_review"]["temporal_status"] == "compatible"
    assert review["temporal_status"] == "unknown" and not review["allowed_details"]
    assert "temporal_conclusion_not_grounded" in review["program_reasons"]


def test_upload_date_does_not_substitute_for_capture_date(prepared):
    root, row, reviewer, _ = prepared
    metadata = row["assets"][0]["metadata"]
    metadata.pop("DateTimeOriginal")
    metadata["ImageDescription"] = {"value": "Portrait of Alice Example."}
    metadata["DateTime"] = {"value": "2010-01-01"}
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["temporal_status"] == "unknown" and not review["appearance_reference_approved"]


def test_per_detail_permissions_separate_identity_clothing_background_and_other_people(prepared):
    root, row, reviewer, server = prepared
    server.observations += [
        observation("A checked shirt.", category="clothing_accessory", attribute="shape"),
        observation("A bookshelf behind the subject.", category="background", subject="background", attribute="shape"),
        observation("Soft studio lighting.", category="lighting_composition", attribute="lighting"),
        observation("Another person has a beard.", category="other_subject", subject="other_subject", attribute="hair"),
        observation("A badge reads STAFF.", category="text_symbol", attribute="text"),
    ]
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["appearance_reference_approved"]
    assert review["allowed_details"] == ["The person has an oval face."]
    assert [item["permission"] for item in review["detail_permissions"]] == [
        "allow", "context_required", "context_required", "context_required", "forbid", "context_required"]
    assert all(item["applicable_period"]["asset_evidence_ids"] and item["applicable_period"]["target_evidence_ids"]
               for item in review["detail_permissions"])


def test_unclear_detail_is_forbidden_even_if_model_allows_it(prepared):
    root, row, reviewer, server = prepared
    server.observations.append(observation("An indistinct mark.", visibility="uncertain", attribute="shape"))
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["detail_permissions"][1]["permission"] == "forbid"
    assert "An indistinct mark." not in review["allowed_details"]


def test_model_forbidden_detail_cannot_be_promoted_by_program(prepared):
    root, row, reviewer, server = prepared
    server.permissions = [{"observation_id": "V001", "permission": "forbid", "reason": "Do not transfer."}]
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert not review["appearance_reference_approved"]
    assert review["forbidden_details"] == ["The person has an oval face."]


def test_duplicate_permission_ids_are_repaired_once_and_never_cached(prepared):
    root, row, reviewer, server = prepared
    server.observations.append(observation("Short hair.", attribute="hair"))
    server.permissions = [
        {"observation_id": "V001", "permission": "allow", "reason": "Visible."},
        {"observation_id": "V001", "permission": "forbid", "reason": "Conflicting."}]
    reviewed = review_row(row, reviewer, root)
    assert reviewed["assets"][0]["review_status"] == "error"
    assert "exactly one" in reviewed["assets"][0]["review"]["error_message"]
    assert len(server.requests) == 4
    assert len(list(reviewer.cache_dir.glob("*.json"))) == 2  # Only source and visual contracts are reusable.


def test_identical_detail_text_cannot_be_both_allowed_and_forbidden(prepared):
    root, row, reviewer, server = prepared
    server.observations.append(deepcopy(server.observations[0]))
    server.permissions = [
        {"observation_id": "V001", "permission": "allow", "reason": "Visible."},
        {"observation_id": "V002", "permission": "forbid", "reason": "Forbidden."}]
    reviewed = review_row(row, reviewer, root)
    assert reviewed["assets"][0]["review_status"] == "error"
    assert "conflicting permissions" in reviewed["assets"][0]["review"]["error_message"]


def test_previous_v5_responses_cannot_restore_stale_permissions_offline(prepared):
    root, row, reviewer, server = prepared
    first = review_row(row, reviewer, root)
    for path in reviewer.cache_dir.glob("*.json"):
        saved = json.loads(path.read_text())
        saved["audit"]["prompt"]["version"] = "reference_asset_review_v5"
        saved["key"] = "v5-" + saved["key"]
        path.with_name("v5-" + path.name).write_text(json.dumps(saved))
        path.unlink()
    offline = QwenReferenceReviewer(reviewer.cache_dir, offline=True)
    result = review_row(first, offline, root)
    assert result["reference_review"]["status"] == "error"
    assert result["reference_review"]["error_type"] == "OfflineCacheMiss"
    assert not result["assets"][0]["appearance_reference_approved"]
    assert "review" not in result["assets"][0]


def test_caption_name_anchors_match_multilingual_aliases_not_partial_names(prepared):
    _, row, _, _ = prepared
    asset = row["assets"][0]
    row["alignment"]["aliases"]["ja"] = ["アリス"]
    asset["metadata"]["ImageDescription"] = {"value": "アリスの肖像"}
    caption = next(e for e in source_evidence(row, asset) if e.get("field") == "ImageDescription")
    assert caption["target_name_match"]
    asset["metadata"]["ImageDescription"] = {"value": "Portrait of Alice Exampleson."}
    caption = next(e for e in source_evidence(row, asset) if e.get("field") == "ImageDescription")
    assert not caption["target_name_match"]


def test_missing_types_can_remain_uncertain_but_cannot_pass(prepared):
    root, row, reviewer, server = prepared
    row["alignment"]["types"] = {}
    server.source_status = "uncertain"
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "uncertain" and not review["allowed_details"]
    server.source_status = "pass"
    reviewer.force = True
    failed = review_row(row, reviewer, root)
    assert failed["reference_review"]["status"] == "error"
    assert "explicit type evidence" in failed["reference_review"]["error_message"]


def test_invalid_cached_permissions_are_revalidated_and_replaced_online(prepared):
    root, row, reviewer, server = prepared
    server.observations.append(observation("Short hair.", attribute="hair"))
    review_row(row, reviewer, root)
    for path in reviewer.cache_dir.glob("*.json"):
        saved = json.loads(path.read_text())
        if saved["audit"]["task"] == "reference_usage":
            saved["result"]["detail_permissions"][1]["observation_id"] = "V001"
            path.write_text(json.dumps(saved))
    calls = len(server.requests)
    result = review_row(row, reviewer, root)
    assert result["assets"][0]["appearance_reference_approved"]
    assert len(server.requests) == calls + 1
    assert result["reference_review"]["calls"][-1]["cache_hit"] is False


def test_new_detail_columns_escape_model_text_and_permission_reasons(prepared):
    root, row, reviewer, server = prepared
    text = "<script>alert('detail')</script>"
    reason = "<img src=x onerror=alert('reason')>"
    server.observations = [observation(text)]
    server.permissions = [{"observation_id": "V001", "permission": "allow", "reason": reason}]
    result = review_row(row, reviewer, root)
    from mmkgc.reference_assets.report import write_reports
    from mmkgc.reference_assets.service import summarize
    write_reports(root, [result], summarize([result], 1))
    report = (root / "review.html").read_text()
    assert text not in report and reason not in report
    assert "&lt;script&gt;alert" in report and "&lt;img src=x" in report
    assert "逐项细节权限与适用时期" in report and "可借鉴" in report


def test_monochrome_visible_text_may_literally_contain_a_color_word(prepared):
    root, row, reviewer, server = prepared
    asset = row["assets"][0]
    path = root / asset["local_path"]
    Image.new("RGB", (128, 128), "gray").save(path, format="PNG")
    asset["download"]["sha256"] = digest(path.read_bytes())
    asset["kinds"] = ["logo"]
    server.media, server.subject_category, server.face_visibility = "logo", "symbol", "not_applicable"
    server.color_mode = "monochrome"
    server.observations = [observation("The word RED is visible.", category="text_symbol", attribute="text")]
    review = review_row(row, reviewer, root)["assets"][0]["review"]
    assert review["decision"] == "identity_material"
    assert not review["visual"]["program_reasons"]


def test_explicit_subject_citations_are_collected_without_requiring_duplicate_model_copying(prepared):
    root, row, reviewer, server = prepared

    def omit_repeated_subject_id(task, result, inputs):
        if task == "reference_usage":
            result["evidence_ids"] = [e["id"] for e in inputs["evidence"] if e["kind"] == "asset_statement"]
        return result

    server.transform = omit_repeated_subject_id
    result = review_row(row, reviewer, root)
    assert result["assets"][0]["appearance_reference_approved"]
    call = result["reference_review"]["calls"][-1]
    assert len(call["attempts"]) == 1
    assert "evidence_ids: included explicitly selected subject citations" in call["attempts"][0]["normalizations"]
    assert set(call["result"]["subject_evidence_ids"]) <= set(call["result"]["evidence_ids"])


def test_collecting_subject_citations_never_hides_unknown_ids(prepared):
    root, row, reviewer, server = prepared

    def invent_subject_id(task, result, inputs):
        if task == "reference_usage":
            result["subject_evidence_ids"] = ["S999"]
        return result

    server.transform = invent_subject_id
    result = review_row(row, reviewer, root)
    assert result["assets"][0]["review_status"] == "error"
    assert not result["assets"][0]["appearance_reference_approved"]
    assert len(server.requests) == 4
