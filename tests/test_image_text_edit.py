"""Exact wording, source boundaries, recognition gates and masked image edits."""
from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image, ImageChops, ImageDraw
import pytest

from mmkgc.adapters import GeneratedImageArtifact
from mmkgc.adapters.sdxl import SDXLConfig, SDXLImageGenerator
from mmkgc.image_text_edit import (VERSION, OCR_VERSION, contains_text, plan_digest,
    render_text_edit, text_verification_failure, validate_text_plan)
from mmkgc.ranking.image_input import ImageInput
from mmkgc.ranking.image_text_edit import validate_bound_plan, text_edit_requested
from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
from mmkgc.stages.image_text_edit import (add_text_edit_feedback, verify_text_edit_candidates,
                                         text_verified_scoring_payload)
from test_image_expression_review import Client, fixture
from test_image_reflection_revision import paired_fixture


def png(size=(480, 320)):
    image = Image.new("RGB", size, "ivory")
    ImageDraw.Draw(image).text((65, 240), "WRONG OLD LETTERING", fill="black")
    buffer = BytesIO(); image.save(buffer, format="PNG")
    return buffer.getvalue()


def plan(text="1932", quote="The publication year is 1932."):
    return {"version": VERSION, "source_candidate_id": "image_001",
        "annotation_scope": "source_illustration_only", "edits": [{
            "check_id": "year", "fact_id": "f:year", "expected": quote,
            "source_quote": quote, "evidence_refs": ["source:year"], "text": text,
            "region": [.1, .7, .9, .95], "operation": "add", "confidence": .95,
            "reason": "A clear lower margin can hold this sourced annotation."}]}


def audit(candidate, *, transcription="1932", confidence=.95):
    p = candidate["image_text_edit"]
    edit = p["edits"][0]
    return {"version": OCR_VERSION, "candidate_id": candidate["candidate_id"],
        "source_candidate_id": candidate["source_candidate_id"], "plan_sha256": plan_digest(p),
        "status": "passed", "checks": [{"check_id": edit["check_id"], "expected": edit["text"],
            "region": edit["region"], "transcription": transcription, "confidence": confidence}]}


def bound_fixture():
    context, candidate, _, image = fixture()
    row = plan(text="red", quote="The tower has a red facade.")
    row["edits"][0].update(check_id="color", fact_id="f:color", evidence_refs=["source:color"])
    task = {"modality": "image", "candidate_id": "image_001", "previous_candidate": candidate,
        "repair_route": "resample", "operations": [{"action": "replace", "check_id": "color",
            "observed": "The printed text says blue, not red."}]}
    row["edits"][0]["operation"] = "replace"
    return context, candidate, task, row


@pytest.mark.parametrize("expected,actual,match", [
    ("GRIZZLY BEAR", "Grizzly Bear", True), ("Headz Up", "HEADZ-UP", True),
    ("1932", "19321", False), ("GRIZZLY BEAR", "GRIZZLY BEARD", False),
    ("GRIZZLY BEAR", "GRIZZLY WOLFF", False), ("", "", False)])
def test_recognition_requires_complete_wording(expected, actual, match):
    assert contains_text(actual, expected) is match


@pytest.mark.parametrize("mutation", [
    {"text": "1933"}, {"source_quote": "1931"}, {"confidence": .79},
    {"text": "year\n1932"}, {"region": [0, 0, 1, 2]}, {"operation": "guess"},
    {"text": "Poor the Table", "source_quote": "The Table of the Poor"}])
def test_invalid_or_invented_text_rejected(mutation):
    p = plan(); p["edits"][0].update(mutation)
    with pytest.raises(ValueError): validate_text_plan(p)


def test_role_credit_uses_sourced_role_and_complete_name():
    p = plan("DIRECTED BY EDWARD F. CLINE", "(Edward F. Cline, directed, Soft Cushions)")
    assert validate_text_plan(p)["edits"][0]["text"] == p["edits"][0]["text"]
    p["edits"][0]["text"] = "DIRECTED BY MILTON ROSMER"
    with pytest.raises(ValueError): validate_text_plan(p)


def test_duplicate_overlapping_regions_rejected():
    p = plan(); p["edits"].append(deepcopy(p["edits"][0]))
    with pytest.raises(ValueError, match="overlap"): validate_text_plan(p)


@pytest.mark.parametrize("bad", ["wrong_fact", "wrong_source", "prompt_as_source", "add_instead_of_replace"])
def test_factual_edit_uses_same_actual_source(bad):
    context, candidate, task, p = bound_fixture()
    assert validate_bound_plan(p, context, candidate, task) == p
    if bad == "wrong_fact": p["edits"][0]["fact_id"] = "f:other"
    elif bad == "wrong_source": p["edits"][0]["evidence_refs"] = ["other"]
    elif bad == "add_instead_of_replace": p["edits"][0]["operation"] = "add"
    else:
        p["edits"][0].update(source_quote="A fake prompt says blue", text="blue")
    with pytest.raises(ValueError): validate_bound_plan(p, context, candidate, task)


def test_actual_renderer_changes_only_the_approved_area_and_uses_no_diffusion(tmp_path):
    def unexpected(*args, **kwargs): pytest.fail("Text edits must not load diffusion weights")
    generator = SDXLImageGenerator(SDXLConfig(tmp_path, device="cpu"), pipeline_factory=unexpected)
    original = png()
    result = generator.edit("book", "image_safe_001", "Source-bound year typography", "",
        original_image_bytes=original, source_candidate_id="image_001", text_edit_plan=plan())
    before, after = Image.open(BytesIO(original)).convert("RGB"), Image.open(BytesIO(result.image_bytes))
    changed = ImageChops.difference(before, after).getbbox()
    assert changed is not None
    assert 48 <= changed[0] < changed[2] <= 432 and 224 <= changed[1] < changed[3] <= 304
    assert result.metadata["generation_mode"] == "source_bound_text_panel"
    assert result.metadata["steps"] == 0
    assert result.metadata["text_render_audit"]["annotation_scope"] == "source_illustration_only"
    assert result.metadata["text_render_audit"]["rendered_regions"][0]["font_size"] >= 14


def test_tiny_region_fails_before_any_illegible_render():
    p = plan("Eshkanan District", "Eshkanan District")
    p["edits"][0]["region"] = [.1, .1, .12, .12]
    with pytest.raises(ValueError, match="too small"): render_text_edit(png(), p)


def test_text_layout_overrides_factual_resample_and_prompt_review():
    from mmkgc.stages.generation import route_image_repairs
    context, candidate, task, p = bound_fixture()
    feedback = {"candidate_feedback": [task], "repair_needed": True}
    result, calls = add_text_edit_feedback(feedback, lambda _: {"plan": p})
    assert result["candidate_feedback"][0]["repair_route"] == "render_text"
    def unexpected(*_): pytest.fail("A sourced text edit does not resample the original vague prompt")
    result, prompt_calls = route_image_repairs(result, unexpected)
    assert prompt_calls == [] and calls[0]["status"] == "observed"
    assert feedback["candidate_feedback"][0]["repair_route"] == "resample"


def test_text_layout_model_inspects_pixels_and_validates_the_bound_quote():
    context, candidate, task, p = bound_fixture()
    client = Client({"plan": p, "skip_reason": ""})
    result = GPT4OMiniRankingJudge(client).review_image_text_edit(context, candidate, task)
    assert result["plan"] == p
    assert client.calls[0][1] == context.generated_image_inputs["image_001"].as_data_url()


def test_missing_text_layout_abstains_instead_of_generating_another_wrong_name():
    *_, task, p = bound_fixture()
    result, calls = add_text_edit_feedback({"candidate_feedback": [task]},
        lambda _: {"plan": None, "skip_reason": "no_safe_region"})
    assert not result["repair_needed"]
    assert result["skipped_repairs"][0]["skip_reason"] == "no_safe_region"
    from mmkgc.stages.generation import route_image_repairs
    routed, _ = route_image_repairs(result, None)
    assert routed["skipped_repairs"] == result["skipped_repairs"]


@pytest.mark.parametrize("transcription,confidence,passed", [("1932", .95, True), ("1933", .99, False),
                                                          ("1932", .79, False), ("1932 1933", .99, False)])
def test_separate_transcription_never_receives_the_expected_answer(transcription, confidence, passed):
    image = ImageInput.from_bytes(entity_key="book", candidate_id="image_safe_001", image_bytes=png())
    context = SimpleNamespace(entity_key="book", generated_image_inputs={"image_safe_001": image})
    candidate = {"candidate_id": "image_safe_001", "source_candidate_id": "image_001", "image_text_edit": plan()}
    client = Client({"regions": [{"index": 0, "transcription": transcription, "confidence": confidence}]})
    result = GPT4OMiniRankingJudge(client).verify_image_text(context, candidate)
    assert (result["status"] == "passed") is passed
    assert "1932" not in client.calls[0][0]
    assert "source_quote" not in client.calls[0][0] and "book" not in client.calls[0][0]
    candidate["image_text_verification"] = result
    assert (text_verification_failure(candidate) is None) is passed


@pytest.mark.parametrize("bad", ["missing", "wrong_word", "wrong_candidate", "changed_plan", "wrong_region", "low_confidence"])
def test_successful_paired_judge_cannot_bypass_a_bad_text_check(bad):
    from mmkgc.ranking.image_reflection_review import comparison_acceptance
    original, revised, _ = paired_fixture()
    revised["image_text_edit"] = plan()
    revised["image_text_verification"] = audit(revised)
    assert comparison_acceptance(original, revised)[0]
    if bad == "missing": revised.pop("image_text_verification")
    elif bad == "wrong_word": revised["image_text_verification"]["checks"][0]["transcription"] = "1933"
    elif bad == "wrong_candidate": revised["image_text_verification"]["candidate_id"] = "image_other"
    elif bad == "changed_plan": revised["image_text_edit"]["edits"][0]["reason"] = "Changed after recognition"
    elif bad == "wrong_region": revised["image_text_verification"]["checks"][0]["region"] = [0, 0, .1, .1]
    else: revised["image_text_verification"]["checks"][0]["confidence"] = .7
    assert not comparison_acceptance(original, revised)[0]


def test_failed_recognition_is_retained_but_filtered_before_stage4():
    row = {"candidate_id": "image_safe_001", "source_candidate_id": "image_001", "image_text_edit": plan()}
    payload = {"image_candidates": [row]}
    calls = verify_text_edit_candidates(payload, lambda candidate: audit(candidate, transcription="1933"))
    assert calls[0]["status"] == "observed"
    assert row["metadata"]["text_edit_skip_reason"] == "text_wording_not_verified"
    assert len(payload["image_candidates"]) == 1
    assert text_verified_scoring_payload(payload)["image_candidates"] == []


def test_local_visual_repair_sends_mask_into_diffusion_and_can_switch_modes(tmp_path):
    calls = []
    def pipeline(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (480, 320), "blue")])
    generator = SDXLImageGenerator(SDXLConfig(tmp_path, device="cpu"),
        pipeline_factory=lambda _: object(), edit_pipeline_factory=lambda _: pipeline)
    result = generator.edit("book", "image_safe_001", "Restore paper texture", "",
        original_image_bytes=png(), source_candidate_id="image_001", edit_region=[.1, .7, .9, .95])
    assert calls[0]["mask_image"].getpixel((100, 250)) == 255
    assert calls[0]["mask_image"].getpixel((0, 0)) == 0
    assert result.metadata["generation_mode"] == "masked_inpaint_composite"
    generator.edit("book", "image_safe_002", "Show paper texture", "",
        original_image_bytes=png(), source_candidate_id="image_001")
    assert "mask_image" not in calls[1]


@pytest.mark.parametrize("kind", ["fact_repair", "expression"])
@pytest.mark.parametrize("recognized,accepted", [("red", True), ("blue", False)])
def test_pipeline_recognizes_before_stage4_and_retains_original_on_failure(tmp_path, recognized, accepted, kind):
    from mmkgc.pipeline import MMKGCPipeline, PreparedEntity
    from mmkgc.ranking.engine import _plain
    from test_fact_observation import setup, observed_candidate, ranked
    record, coarse, knowledge, selection, reasoning, targets = setup()
    original = observed_candidate(targets, status="supported")
    original["positive_prompt"] = "A tower with lettering."
    original["observation"]["fact_checks"][1].update(status="contradicted", observed="The printed text says blue.")
    original["metadata"] = {"status": "generated"}
    goal = original["observation"]["fact_checks"][1]
    if kind == "expression":
        goal.update(status="unverifiable", verification_mode="unverifiable")
        original["judge_rubrics"] = {"fact_expression_checks": [{
            "check_id": goal["check_id"], "status": "not_expressed"}]}
    p = plan("red", goal["expected"])
    p["edits"][0].update(check_id=goal["check_id"], fact_id=goal["fact_id"],
        evidence_refs=goal["evidence_refs"], operation="replace")
    events = []
    class Engine:
        def rank(self, context):
            events.append("rank")
            row = _plain(context.image_candidates[0])
            if row["candidate_id"] == "image_001": return ranked(deepcopy(original))
            assert events[-2] == "recognize"
            row.update(observation=deepcopy(original["observation"]), hard_gate={"decision": "pass"}, final_score=.9)
            row["observation"]["fact_checks"][1].update(status="unverifiable", verification_mode="unverifiable")
            return ranked(row)
        def review_image_text_edit(self, context, candidate, task):
            events.append("layout")
            assert validate_bound_plan(p, context, candidate, task) == p
            return {"plan": p}
        def review_image_expression(self, context, candidate):
            events.append("expression")
            return {"plan": {"check_id": goal["check_id"], "fact_id": goal["fact_id"],
                "expected": goal["expected"], "evidence_refs": goal["evidence_refs"],
                "source_quote": goal["expected"], "visual_detail": "red",
                "visual_edit": 'Add the readable source color label "red" in the lower margin.',
                "before_status": "missing", "confidence": .95, "reason": "The label is absent."}}
        def review_image_prompt(self, *args): pytest.fail("Text repair must not reuse a vague original prompt")
        def verify_image_text(self, context, candidate):
            events.append("recognize")
            return audit(candidate, transcription=recognized)
        def review_image_reflection(self, context, before, after):
            events.append("paired")
            _, row, payload = paired_fixture(before, after)
            payload["goals"][0]["before_status"] = "conflicting"
            return row["image_reflection_review"]
    def no_diffusion(*_): pytest.fail("Text repair must not load SDXL")
    generator = SDXLImageGenerator(SDXLConfig(tmp_path, device="cpu"), pipeline_factory=no_diffusion)
    initial_bytes = png()
    generation = {"relation_alternation_generation": {"target_modalities": ["image"],
        "image_candidates": [original], "text_candidates": [], "candidate_budget": 1},
        "generated_image_artifacts": [GeneratedImageArtifact("Q1", "image_001", "generated_images/image_001.png",
            "generated_images/image_001.json", initial_bytes, {}, {})]}
    pipeline = MMKGCPipeline(candidate_budget=1, image_generator=generator, ranking_engine=Engine())
    result = pipeline.finish(PreparedEntity(record, "image", coarse, knowledge, selection, reasoning, []),
                             generation_result=generation)
    expected = "image_safe_001" if accepted else "image_001"
    assert result["final"]["best_image_candidate_id"] == expected
    prefix = ["rank", "expression"] if kind == "expression" else ["rank"]
    assert events == prefix + ["layout", "recognize"] + (["rank", "paired"] if accepted else [])
    generated = result["relation_alternation_generation"]["relation_alternation_generation"]["image_candidates"]
    assert len(generated) == 2
    assert generated[-1]["image_text_verification"]["checks"][0]["transcription"] == recognized
    assert len(result["generated_image_artifacts"]) == 2
    assert result["generated_image_artifacts"][0].image_bytes == initial_bytes
    if accepted:
        row = result["kg_aware_candidate_consistency_ranking"]["image_ranking"]["ranked_candidates"][0]
        assert row["observation"]["fact_checks"][1]["status"] == "unverifiable"


def test_added_lettering_is_disclosed_to_the_stage4_judge():
    from mmkgc.ranking.scorers.gpt4omini_judge import _image_generation_context
    candidate = {"positive_prompt": "Typeset a sourced year.", "image_text_edit": plan()}
    intent = _image_generation_context(candidate)
    assert intent["annotation_scope"] == "source_illustration_only"
    assert intent["is_factual_evidence"] is False
    assert "not original documentary text" in intent["annotation_notice"]


def test_text_audit_survives_stage3_and_stage4_writer():
    from mmkgc.io.writer import _compact_stage3_candidate, _compact_stage4_candidate
    _, revised, _ = paired_fixture()
    revised["image_text_edit"] = plan()
    revised["image_text_verification"] = audit(revised)
    stage3, _ = _compact_stage3_candidate(revised)
    stage4 = _compact_stage4_candidate(revised, rank=1, fallback_modality="image")
    assert stage3["image_text_edit"] == stage4["image_text_edit"] == plan()
    assert stage3["image_text_verification"] == stage4["image_text_verification"] == audit(revised)


def test_text_audit_can_cross_the_frozen_candidate_scoring_boundary_twice():
    from mmkgc.ranking.context import _sanitize_candidate
    from mmkgc.ranking.contracts import freeze_value
    candidate = {"candidate_id": "image_safe_001", "source_candidate_id": "image_001",
                 "image_text_edit": plan()}
    candidate["image_text_verification"] = audit(candidate)
    frozen = freeze_value(candidate)
    rebuilt = _sanitize_candidate(frozen, "image")
    assert rebuilt["image_text_verification"] == candidate["image_text_verification"]
    rebuilt["image_text_verification"]["checks"][0]["transcription"] = "1933"
    assert frozen["image_text_verification"]["checks"][0]["transcription"] == "1932"


def test_failed_text_image_is_exported_without_a_fabricated_score(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mkgy_review_text_test",
        Path(__file__).resolve().parents[1] / "scripts/export_mkgy_image_review.py")
    exporter = importlib.util.module_from_spec(spec); spec.loader.exec_module(exporter)
    collect, candidate_html, flat_rows = exporter.collect, exporter.candidate_html, exporter.flat_rows
    job, entity = tmp_path / "job", tmp_path / "entity"
    (job / "checkpoints").mkdir(parents=True)
    (entity / "generated_images").mkdir(parents=True)
    def write(path, obj): path.write_text(json.dumps(obj))
    sources = []
    for i in range(1, 4):
        import hashlib
        image = png(); candidate_id = f"image_{i:03d}"
        path = entity / "generated_images" / (candidate_id + ".png")
        path.write_bytes(image)
        write(path.with_suffix(".json"), {"entity_key": "book", "candidate_id": candidate_id, "positive_prompt": "A book"})
        sources.append({"candidate_id": candidate_id, "image_sha256": hashlib.sha256(image).hexdigest()})
    candidate = {"candidate_id": "image_safe_001", "source_candidate_id": "image_001", "image_text_edit": plan()}
    failed_audit = audit(candidate, transcription="1933"); failed_audit["status"] = "failed"
    path = entity / "generated_images" / "image_safe_001.png"; path.write_bytes(png())
    write(path.with_suffix(".json"), {**candidate, "entity_key": "book", "positive_prompt": "Typeset 1932",
                                      "image_text_verification": failed_audit})
    write(job / "entity_manifest.json", [{"entity_key": "book", "entity_id": 1, "label": "Book", "source_images": sources}])
    write(job / "checkpoints" / "book.json", {"status": "completed", "artifact_dir": str(entity)})
    write(entity / "entity_description.json", {"description": "Book"})
    write(entity / "reflection_summary.json", {"attempted": True})
    (entity / "ranking_model_calls.jsonl").write_text("")
    write(entity / "4_kg_aware_candidate_consistency_ranking.json", {"data": {
        "ranking_profile": {"candidate_score_weights": {"image": {"clip": .2, "blip_itm": .3, "judge": .5}}},
        "image_ranking": {"best_candidate_id": "image_001", "ranked_candidates": [
            {"candidate_id": row["candidate_id"], "scores": {"components": {}}, "final_score": 0}
            for row in sources]}}})
    report = collect(job)
    assert report["summary"]["text_verification_skipped_count"] == 1
    candidate = report["entities"][0]["candidates"][-1]
    assert candidate["scoring_status"] == "not_evaluated" and candidate["final_score"] is None
    candidate.update(image_path="safe.png", _preview_url="data:image/png;base64,")
    rendered = candidate_html(candidate)
    assert "没有质量评分" in rendered and "文字排版指令" in rendered
    for candidate in report["entities"][0]["candidates"]:
        candidate.setdefault("image_path", "example.png")
    assert flat_rows(report)[-1][0]["评分状态"] == "文字检查未通过，未评分"
