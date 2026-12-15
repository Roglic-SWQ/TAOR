"""Review admission gates, exact evidence IDs, blind observations and cache binding."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from urllib import error

from PIL import Image
import pytest

from mmkgc.reference_assets.client import WikimediaClient
from mmkgc.reference_assets.review import (
    QwenReferenceReviewer, checked_image, review_row, run_reviews, source_evidence, validate_source, validate_usage,
    normalize_lists,
)
from mmkgc.reference_assets.service import retrieve_entity, run_collection
from mmkgc.reference_assets.policy import temporal_evidence_groups
from test_reference_assets import WikiFixture, Response, claim, dataset_fixture, target


def observation(text="The person has an oval face.", **changes):
    return {"text": text, "category": "subject_appearance", "subject": "main_subject", "visibility": "clear",
            "attribute": "face", "temporal_scope": "capture_only", **changes}


def person_row(row):
    row.update(label="Alice Example", description="Alice Example is an actor portrayed in 2010.")
    row["alignment"].update(labels={"en": "Alice Example"}, aliases={}, descriptions={"en": "American actor"},
                            types={"Q5": {"en": {"value": "human"}}})
    row["alignment"]["key_attributes"]["P31"] = [claim("P31", {"id": "Q5"})]
    for asset in row["assets"]:
        asset["metadata"]["ImageDescription"] = {"value": "Portrait of Alice Example taken in 2010."}
        asset["metadata"]["DateTimeOriginal"] = {"value": "2010-01-01"}
    return row


class ReviewServer:
    def __init__(self):
        self.requests = []
        self.family = "person"
        self.source_status = "pass"
        self.relation = "exact_target"
        self.temporal = "compatible"
        self.decision = "appearance_reference"
        self.count = "one"
        self.scope = None
        self.subject_category = "person"
        self.media = "photograph"
        self.face_visibility = "clear"
        self.color_mode = "color"
        self.visibility = "clear"
        self.binding = "explicit_caption"
        self.observations = [observation()]
        self.permissions = None
        self.transform = lambda task, result, inputs: result
        self.invalid_ids = False
        self.timeout_task = None

    def __call__(self, req, timeout):
        body = json.loads(req.data)
        self.requests.append(body)
        prompt = json.loads(body["messages"][1]["content"][0]["text"].split("INPUT_JSON:\n", 1)[-1])
        task, inputs = prompt["task"], prompt["input"]
        if task == self.timeout_task:
            raise TimeoutError("test service timeout")
        if task == "source_semantics":
            ids = [next(row["id"] for row in inputs["evidence"] if row["kind"] == kind)
                   for kind in ("local_description", "wikidata_description")]
            result = {"status": self.source_status, "entity_family": self.family,
                      "entity_scope": self.scope or ("concept" if self.family in {"abstract_concept", "action", "property"}
                                                     else "class" if self.family in {"occupation", "object_class"} else "individual"),
                      "local_evidence_ids": ids[:1], "wikidata_evidence_ids": ids[1:],
                      "type_evidence_ids": [row["id"] for row in inputs["evidence"] if row["kind"] == "wikidata_type"][:1],
                      "reason": "本地描述与条目语义相符。"}
        elif task == "blind_visual_observation":
            result = {"media_kind": self.media, "main_subject": "Visible subject", "subject_category": self.subject_category,
                      "subject_count": self.count, "color_mode": self.color_mode, "face_visibility": self.face_visibility,
                      "visibility": self.visibility, "observations": self.observations,
                      "limitations": ["无法仅凭面部确认姓名或拍摄年代。"]}
        else:
            evidence = next(row["id"] for row in inputs["evidence"] if row["kind"] == "asset_statement")
            captions = [row["id"] for row in inputs["evidence"] if row["kind"] == "asset_metadata"
                        and row.get("field") in {"ImageDescription", "ObjectName"}]
            asset_time, target_time = temporal_evidence_groups(inputs["evidence"])
            result = {"subject_relation": self.relation, "subject_binding": self.binding,
                "temporal_status": self.temporal, "decision": self.decision,
                "evidence_ids": [evidence] + captions, "subject_evidence_ids": captions,
                "asset_time_evidence_ids": asset_time[:1] if self.temporal != "unknown" else [],
                "target_time_evidence_ids": target_time[:1] if self.temporal != "unknown" else [],
                "detail_permissions": self.permissions if self.permissions is not None else [
                    {"observation_id": row["id"], "permission": "allow", "reason": "Visible detail."} for row in inputs["observations"]],
                "limitations": ["生成前仍需核对提示词和时期。"], "reason": "来源与可见主体相符。"}
            if self.invalid_ids:
                result["evidence_ids"] = ["invented_quote"]
        result = self.transform(task, result, inputs)
        payload = {"model": body["model"], "choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(result, ensure_ascii=False)}}], "usage": {"total_tokens": 100}}
        return Response(json.dumps(payload).encode(), req.full_url)


@pytest.fixture
def prepared(tmp_path):
    wiki = WikiFixture()
    wiki.items["Q1"]["claims"].pop("P3383")
    client = WikimediaClient(tmp_path / "http", opener=wiki, interval=0)
    root = tmp_path / "run"
    row = person_row(retrieve_entity(target(), client, root))
    server = ReviewServer()
    reviewer = QwenReferenceReviewer(root / "review_cache", opener=server)
    return root, row, reviewer, server


def test_blind_stage_has_pixels_but_no_target_title_source_or_prior_decision(prepared):
    root, row, reviewer, server = prepared
    reviewed = review_row(row, reviewer, root)
    assert reviewed["reference_review"]["status"] == "reviewed"
    assert reviewed["assets"][0]["appearance_reference_approved"]
    assert not reviewed["auto_use_allowed"] and reviewed["accepted_reference_count"] == 0
    visual = next(body for body in server.requests if "blind_visual_observation" in body["messages"][1]["content"][0]["text"])
    serialized = json.dumps(visual)
    assert row["label"] not in serialized and row["entity_key"] not in serialized
    assert row["assets"][0]["requested_title"] not in serialized
    assert len(visual["messages"][1]["content"]) == 2
    assert visual["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    review = reviewed["assets"][0]["review"]
    assert review["allowed_details"] == ["The person has an oval face."]
    assert review["future_context_review_required"]


@pytest.mark.parametrize("family,relation,decision,expected", [
    ("abstract_concept", "example", "appearance_reference", "scene_example"),
    ("action", "example", "appearance_reference", "scene_example"),
    ("organization", "related_subject", "appearance_reference", "reject"),
    ("organization", "exact_target", "appearance_reference", "uncertain"),
    ("person", "unknown", "uncertain", "uncertain"),
    ("person", "conflict", "reject", "reject"),
])
def test_concepts_and_related_subjects_cannot_be_admitted_as_appearance(prepared, family, relation, decision, expected):
    root, row, reviewer, server = prepared
    server.family, server.relation, server.decision = family, relation, decision
    if family != "person":
        row["alignment"]["types"] = {"Q999999": {"en": {"value": "unmapped test type"}}}
    reviewed = review_row(row, reviewer, root)
    asset = reviewed["assets"][0]
    assert asset["review"]["decision"] == expected
    assert not asset["appearance_reference_approved"] and not asset["auto_use_allowed"]


def test_logo_property_overrides_model_appearance_recommendation(prepared):
    root, row, reviewer, server = prepared
    row["assets"][0]["kinds"] = ["logo"]
    server.media, server.subject_category, server.face_visibility = "logo", "symbol", "not_applicable"
    server.observations = [observation("A wordmark is visible.", category="text_symbol", attribute="text")]
    reviewed = review_row(row, reviewer, root)
    assert reviewed["assets"][0]["usage"] == "identity_material"
    assert not reviewed["assets"][0]["appearance_reference_approved"]


def test_temporal_mismatch_and_person_group_photo_are_blocked(prepared):
    root, row, reviewer, server = prepared
    server.temporal = "mismatch"
    mismatch = review_row(row, reviewer, root)
    assert mismatch["assets"][0]["usage"] == "uncertain"
    assert "temporal_context_mismatch" in mismatch["assets"][0]["review"]["program_reasons"]
    server.temporal, server.count = "compatible", "multiple"
    reviewer.force = True
    group = review_row(row, reviewer, root)
    assert not group["assets"][0]["appearance_reference_approved"]
    assert "person_appearance_requires_single_subject" in group["assets"][0]["review"]["program_reasons"]


def test_rejected_source_cannot_be_overridden_by_usage_model(prepared):
    root, row, reviewer, server = prepared
    server.source_status = "reject"
    reviewed = review_row(row, reviewer, root)
    assert reviewed["assets"][0]["usage"] == "reject"
    assert not reviewed["assets"][0]["appearance_reference_approved"]


def test_hallucinated_evidence_id_fails_closed_after_one_format_repair(prepared):
    root, row, reviewer, server = prepared
    server.invalid_ids = True
    reviewed = review_row(row, reviewer, root)
    assert reviewed["reference_review"]["status"] == "partial"
    assert reviewed["assets"][0]["review_status"] == "error"
    assert not reviewed["assets"][0]["appearance_reference_approved"]
    assert len(server.requests) == 4
    assert len(reviewed["reference_review"]["calls"][-1]["attempts"]) == 2


def test_model_timeout_is_not_retried_and_old_permission_is_cleared(prepared):
    root, row, reviewer, server = prepared
    row["assets"][0]["appearance_reference_approved"] = True
    server.timeout_task = "blind_visual_observation"
    reviewed = review_row(row, reviewer, root)
    assert reviewed["assets"][0]["review_status"] == "error"
    assert not reviewed["assets"][0]["appearance_reference_approved"]
    assert len(server.requests) == 2


def test_tampered_image_revokes_permissions_and_is_never_sent_to_model(prepared):
    root, row, reviewer, server = prepared
    asset = row["assets"][0]
    asset["appearance_reference_approved"] = True
    (root / asset["local_path"]).write_bytes(b"tampered")
    reviewed = review_row(row, reviewer, root)
    assert not reviewed["assets"][0]["appearance_reference_approved"]
    assert reviewed["assets"][0]["review"]["error_type"] == "ValueError"
    assert len(server.requests) == 1  # Source review does not inspect pixels.


def test_validated_cache_can_be_replayed_offline_and_changes_in_evidence_invalidate_it(prepared):
    root, row, reviewer, server = prepared
    first = review_row(row, reviewer, root)
    offline = QwenReferenceReviewer(reviewer.cache_dir, offline=True,
        opener=lambda *args, **kwargs: pytest.fail("Offline review attempted a request"))
    replay = review_row(row, offline, root)
    assert replay["assets"][0]["usage"] == first["assets"][0]["usage"]
    assert all(call["cache_hit"] for call in replay["reference_review"]["calls"])
    row["description"] += " An added qualification."
    changed = review_row(row, offline, root)
    assert changed["reference_review"]["status"] == "error"
    assert changed["reference_review"]["error_type"] == "OfflineCacheMiss"
    assert not changed["assets"][0]["appearance_reference_approved"]


def test_visual_review_is_reused_for_duplicate_content_but_usage_is_source_specific(prepared):
    root, row, reviewer, server = prepared
    asset = deepcopy(row["assets"][0])
    asset.update(asset_id="asset_002", kinds=["poster"], requested_title="File:Other source.png")
    row["assets"].append(asset)
    reviewed = review_row(row, reviewer, root)
    tasks = [json.loads(body["messages"][1]["content"][0]["text"].split("INPUT_JSON:\n", 1)[-1])["task"] for body in server.requests]
    assert tasks.count("blind_visual_observation") == 1
    assert tasks.count("reference_usage") == 2
    assert reviewed["assets"][1]["usage"] == "uncertain"  # A P3383 claim cannot turn photographed people into a poster.


def test_transparent_black_logo_is_composited_on_white_without_changing_source(tmp_path):
    root = tmp_path / "run"
    (root / "assets").mkdir(parents=True)
    path = root / "assets/logo.png"
    image = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    image.putpixel((64, 64), (0, 0, 0, 255))
    image.save(path)
    from mmkgc.reference_assets.client import digest
    checksum = digest(path.read_bytes())
    asset = {"local_path": "assets/logo.png", "download": {"sha256": checksum}}
    pixels = checked_image(root, asset)
    with Image.open(BytesIO(pixels)) as prepared_image:
        assert prepared_image.getpixel((0, 0)) == (255, 255, 255)
        assert prepared_image.getpixel((64, 64)) == (0, 0, 0)
    assert digest(path.read_bytes()) == checksum


def test_review_command_updates_reports_and_resumes_without_new_calls(tmp_path):
    wiki, server = WikiFixture(), ReviewServer()
    client = WikimediaClient(tmp_path / "http", opener=wiki, interval=0)
    dataset, root = dataset_fixture(tmp_path / "dataset"), tmp_path / "run"
    run_collection(dataset, root, client)
    checkpoint = root / "entities/m_a.json"
    checkpoint.write_text(json.dumps(person_row(json.loads(checkpoint.read_text()))))
    reviewer = QwenReferenceReviewer(root / "review_cache", opener=server)
    result = run_reviews(root, reviewer)
    assert result["reviewed_entities"] == 1
    assert result["appearance_eligible_count"] == 1
    assert result["review_decision_counts"] == {"appearance_reference": 1, "uncertain": 1}
    calls = len(server.requests)
    run_reviews(root, reviewer)
    assert len(server.requests) == calls
    report = (root / "review.html").read_text()
    assert "外观参考候选" in report and "逐项细节权限" in report and "禁止带入" in report
    assert "原文由程序还原" in report
    summary = json.loads((root / "summary.json").read_text())
    assert summary["accepted_reference_count"] == 0 and not summary["generation_connected"]


def test_source_spans_and_asset_temporal_qualifiers_are_in_program_owned_evidence(prepared):
    _, row, _, _ = prepared
    row["description"] = "First sentence. Second sentence.\\nLast sentence."
    row["assets"][0]["source_claims"][0]["statement"]["qualifiers"] = {"P580": [{"time": "+2023-00-00"}]}
    evidence = source_evidence(row, row["assets"][0])
    spans = [entry for entry in evidence if entry["kind"] == "local_description"]
    assert len(spans) >= 3
    assert all(row["description"][entry["start"]:entry["end"]] == entry["text"] for entry in spans)
    assert any("2023" in entry["text"] and entry["kind"] == "asset_statement" for entry in evidence)


def test_id_alignment_alone_cannot_pass_source_semantics(prepared):
    _, row, _, _ = prepared
    evidence = source_evidence(row)
    mid = next(entry["id"] for entry in evidence if entry["kind"] == "wikidata_mid")
    with pytest.raises(ValueError, match="semantic Wikidata evidence"):
        validate_source({"status": "pass", "entity_family": "person", "evidence_ids": [mid], "reason": "ID 相符"}, evidence)


def test_entity_description_cannot_substitute_for_file_evidence(prepared):
    _, row, _, _ = prepared
    evidence = source_evidence(row, row["assets"][0])
    local = next(entry["id"] for entry in evidence if entry["kind"] == "local_description")
    usage = {"decision": "appearance_reference", "evidence_ids": [local], "allowed_observation_ids": ["V001"]}
    with pytest.raises(ValueError, match="file-source evidence"):
        validate_usage(usage, evidence, [{"id": "V001", "kind": "visual_observation", "text": "可见人物"}])


def test_review_errors_and_reasons_are_escaped_in_report(prepared):
    root, row, reviewer, _ = prepared
    reviewed = review_row(row, reviewer, root)
    reviewed["assets"][0]["review"]["usage_review"]["reason"] = "<script>alert('reason')</script>"
    from mmkgc.reference_assets.report import write_reports
    from mmkgc.reference_assets.service import summarize
    write_reports(root, [reviewed], summarize([reviewed], 1))
    document = (root / "review.html").read_text()
    assert "<script>alert('reason')</script>" not in document
    assert "&lt;script&gt;alert" in document


def test_exact_duplicate_normalization_does_not_hide_unknown_evidence_ids():
    value = {"evidence_ids": ["S001", "S001", "invented"], "limitations": ["Same limitation", "Same limitation"]}
    result, changes = normalize_lists(value)
    assert result["evidence_ids"] == ["S001", "invented"]
    assert result["limitations"] == ["Same limitation"]
    assert len(changes) == 2
    assert value["evidence_ids"] == ["S001", "S001", "invented"]


def test_current_code_recomputes_admission_from_exact_legacy_model_response_cache(prepared):
    root, row, reviewer, server = prepared
    first = review_row(row, reviewer, root)
    paths = list(reviewer.cache_dir.glob("*.json"))
    for path in paths:
        data = json.loads(path.read_text())
        data["key"] = "legacy-" + data["key"]
        old_path = reviewer.cache_dir / ("legacy-" + path.name)
        old_path.write_text(json.dumps(data))
        path.unlink()
    offline = QwenReferenceReviewer(reviewer.cache_dir, offline=True,
        opener=lambda *args, **kwargs: pytest.fail("Compatible review cache was not reused"))
    replay = review_row(row, offline, root)
    assert replay["assets"][0]["usage"] == first["assets"][0]["usage"]
    assert all(call["cache_hit"] for call in replay["reference_review"]["calls"])
