"""Dataset export must preserve experiments, isolate files, and reject invalid input."""
from argparse import Namespace
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


SPEC = importlib.util.spec_from_file_location(
    "build_completed_mkgy_dataset",
    Path(__file__).resolve().parents[1] / "scripts/build_completed_mkgy_dataset.py",
)
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def judgment(cid="image_001", **extra):
    return {"candidate_id": cid, "gate": {"decision": "pass"},
            "scores": {"components": {"gpt4omini_judge": .7, "clip": .3, "blip_itm": .9}},
            "final_score": .7, **extra}


def ranked(row, modality="image"):
    return {"data": {modality + "_ranking": {
        "best_candidate_id": row["candidate_id"], "ranked_candidates": [row]}}}


@pytest.fixture
def tiny_export(tmp_path):
    source = tmp_path / "MKG-Y"
    source.mkdir()
    (source / "entity2id.txt").write_text(
        "AC/DC 0\nRecover 1\nRejected 2\nLegacy 3\nImage_only 4\n", encoding="utf-8")
    (source / "relation2id.txt").write_text("linked 0\n")
    (source / "train.txt").write_text("AC/DC linked Recover .\n")
    (source / "valid.txt").write_text("Rejected linked Legacy .\n")
    (source / "test.txt").write_text("Recover linked Image_only .\n")
    (source / "ent_links.tsv").write_text("AC/DC\tAC/DC\n")
    exporter.save(source / "relation_info.json", {"linked": {"label": "linked"}})
    descriptions = {"AC/DC": "A band", "Recover": "A disambiguation page", "Rejected": "",
                    "Legacy": "Existing description", "Image_only": "Retain this description"}
    exporter.save(source / "entity_info.json", {
        k: {"label": k.replace("_", " "), "description": text} for k, text in descriptions.items()})
    paths = {k: [] for k in descriptions}
    original_rows = []
    for key, eid, suffix in (("AC/DC", 0, "png"), ("Legacy", 3, "gif")):
        relative = f"images_by_id/{eid}/001.{suffix}"
        target = source / relative
        target.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8), "red").save(target)
        paths[key] = [relative]
        original_rows.append({"entity_name": key, "entity_id": eid, "image_path": relative,
                              "sha256": exporter.sha(target), "width": 8, "height": 8,
                              "format": suffix.upper()})
    exporter.save(source / "image_alignment/entity2images.json", paths)
    exporter.save(source / "image_alignment/entity_id2images.json",
                  {str(eid): paths[key] for eid, key in enumerate(descriptions)})
    exporter.tsv(source / "image_alignment/images_manifest.tsv", original_rows,
                 ("entity_name", "entity_id", "image_path", "sha256", "width", "height", "format"))

    def job(name):
        root = tmp_path / name
        exporter.save(root / "job_config.json", {
            "dataset_dir": str(source), "graph_split": "train",
            "input_sha256": {f: exporter.sha(source / f) for f in
                             ("entity2id.txt", "relation2id.txt", "train.txt", "entity_info.json")}})
        return root

    text_job, image_job, generation, reflection = [job(name) for name in
                                                  ("texts", "images", "generation", "reflection")]
    text_dir = text_job / "entities/Recover"
    exporter.save(text_job / "entity_status.json", {
        "Recover": {"status": "diversity_shortfall", "scoring_status": "partial",
                    "ranking_status": "completed", "best_text_candidate_id": "text_002",
                    "entity_dir": str(text_dir)},
        "Rejected": {"status": "insufficient_evidence"}})
    exporter.save(text_dir / "text_candidates.json", [
        {"candidate_id": "text_001", "generated_content": {"value": "Unselected text"}},
        {"candidate_id": "text_002", "generated_content": {"value": "Accepted\nnew description"}}])
    exporter.save(text_dir / "4_kg_aware_candidate_consistency_ranking.json", ranked(judgment("text_002"), "text"))
    exporter.save(image_job / "entity_manifest.json", [
        {"entity_key": key, "entity_id": eid} for key, eid in (("Recover", 1), ("Rejected", 2), ("Image_only", 4))])

    def candidate(root, key, cid, color, annotated=False):
        directory = root / "entities" / key
        image = directory / "generated_images" / (cid + ".png")
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color).save(image)
        metadata = {"candidate_id": cid, "entity_key": key, "positive_prompt": "Exact saved prompt " + key}
        if annotated:
            metadata.update(image_text_edit={"text": "Accepted visible label"},
                            image_text_verification={"status": "passed", "image_sha256": exporter.sha(image)})
        exporter.save(image.with_suffix(".json"), metadata)
        return directory, image

    for key in ("Recover", "Image_only"):
        directory, _ = candidate(image_job, key, "image_001", "blue")
        exporter.save(directory / "4_kg_aware_candidate_consistency_ranking.json", ranked(judgment()))
        exporter.save(image_job / "checkpoints" / (key + ".json"),
                      {"status": "completed", "artifact_dir": str(directory)})
    exporter.save(image_job / "checkpoints/Rejected.json", {"status": "no_valid_image"})
    recovery = reflection / "scoring_recovery_v2"
    _, image = candidate(reflection, "Recover", "image_safe_001", "green", annotated=True)
    exporter.save(recovery / "Recover/ranking.json", ranked(judgment(
        "image_safe_001", source_candidate_id="image_001", expression_eligible=True,
        image_reflection_review={"comparison": {"status": "observed"}})))
    exporter.save(recovery / "summary.json", {"status": "completed", "entities": [
        {"entity_key": "Recover", "accepted": True, "best_candidate_id": "image_safe_001",
         "new_image_sha256": exporter.sha(image)},
        {"entity_key": "Image_only", "accepted": False, "best_candidate_id": "image_001"}]})
    return Namespace(source_dataset=source, output_dataset=tmp_path / "MKG-Y-completed",
                     text_job=text_job, image_job=[image_job], image_generation_job=generation,
                     reflection_job=reflection, reflection_results=recovery, workers=2, plan_only=False)


def read_view(root, name):
    return [json.loads(line) for line in (root / f"experiment_inputs/{name}.jsonl").read_text().splitlines()]


def test_export_preserves_graph_and_isolates_modalities_and_ablation(tiny_export):
    args = tiny_export
    source_hashes = {str(f.relative_to(args.source_dataset)): exporter.sha(f)
                     for f in args.source_dataset.rglob("*") if f.is_file()}
    summary = exporter.build(args)
    output = args.output_dataset
    assert summary["added_text_entities"] == 1
    assert summary["added_image_entities"] == 2
    assert summary["remaining_missing_text_entities"] == 1
    assert summary["remaining_missing_image_entities"] == 1
    assert summary["annotated_reflection_images"] == 1
    assert summary["text_entities_with_candidate_budget_shortfall"] == 1
    assert summary["text_entities_with_partial_scoring"] == 1
    for file in exporter.CORE:
        assert (output / file).read_bytes() == (args.source_dataset / file).read_bytes()
    assert np.load(output / "triples_id/train.npy").tolist() == [[0, 0, 1]]
    assert (output / "triples_id/train.htr.txt").read_text() == "1\n0\t1\t0\n"
    assert np.load(output / "masks/generated_text.npy").tolist() == [False, True, False, False, False]
    assert np.load(output / "masks/generated_image.npy").tolist() == [False, True, False, False, True]
    assert np.load(output / "masks/image_annotation.npy").tolist() == [False, True, False, False, False]
    assert np.load(output / "triples_id/valid.touches_completed_entities.npy").tolist() == [False]

    original = read_view(output, "original")
    text_only = read_view(output, "text_only")
    image_only = read_view(output, "image_only")
    both = read_view(output, "both")
    plain = read_view(output, "both_no_annotations")
    assert original[1]["text"] == "" and original[1]["image_paths"] == []
    assert text_only[1]["text"] == "Accepted\nnew description" and text_only[1]["image_paths"] == []
    assert image_only[1]["text"] == "" and image_only[1]["has_image"]
    assert both[1]["image_has_program_added_text"]
    assert not plain[1]["image_has_program_added_text"]
    assert exporter.sha(output / plain[1]["primary_image"]) != exporter.sha(output / both[1]["primary_image"])
    assert not both[2]["has_text"] and not both[2]["has_image"]
    assert both[4]["text"] == "Retain this description" and not both[4]["image_has_program_added_text"]
    assert (output / "images/AC/DC/image.png").resolve() == output / "images_by_id/0/001.png"
    assert (output / "images/Legacy/image.png").is_file()
    assert (output / "images_by_id/3/001.gif").is_file()
    assert (output / "images_by_id/0/001.png").stat().st_ino != (args.source_dataset / "images_by_id/0/001.png").stat().st_ino
    assert exporter.load(output / "validation_report.json")["status"] == "passed"
    assert len((output / "completion_metadata/annotation_alternatives.jsonl").read_text().splitlines()) == 1
    for relative, expected in source_hashes.items():
        assert exporter.sha(args.source_dataset / relative) == expected


def test_never_overwrites_an_existing_output(tiny_export):
    args = tiny_export
    args.output_dataset.mkdir()
    marker = args.output_dataset / "keep.txt"
    marker.write_text("Existing experiment")
    with pytest.raises(FileExistsError):
        exporter.build(args)
    assert marker.read_text() == "Existing experiment"


def direct_annotation(args, *, missing_source=False):
    directory = args.image_job[0] / "entities/Image_only"
    image = directory / "generated_images/image_safe_001.png"
    Image.new("RGB", (8, 8), "yellow").save(image)
    exporter.save(image.with_suffix(".json"), {
        "entity_key": "Image_only", "candidate_id": "image_safe_001", "positive_prompt": "A labeled illustration",
        "image_text_edit": {"text": "Image only"},
        "image_text_verification": {"status": "passed", "image_sha256": exporter.sha(image)}})
    data = ranked(judgment("image_safe_001", source_candidate_id="image_001", expression_eligible=True))
    if not missing_source:
        data["data"]["image_ranking"]["ranked_candidates"].append(judgment())
    exporter.save(directory / "4_kg_aware_candidate_consistency_ranking.json", data)
    return image


def test_direct_scoring_annotation_exports_its_own_unannotated_source(tiny_export):
    args = tiny_export
    image = direct_annotation(args)
    summary = exporter.build(args)
    assert summary["annotated_reflection_images"] == 2
    output = args.output_dataset
    main, plain = read_view(output, "both"), read_view(output, "both_no_annotations")
    assert main[4]["image_has_program_added_text"] and not plain[4]["image_has_program_added_text"]
    assert exporter.sha(output / main[4]["primary_image"]) == exporter.sha(image)
    assert exporter.sha(output / plain[4]["primary_image"]) == exporter.sha(
        args.image_job[0] / "entities/Image_only/generated_images/image_001.png")
    assert len((output / "completion_metadata/annotation_alternatives.jsonl").read_text().splitlines()) == 2
    assert "2 个无标注对照资产" in (output / "README.md").read_text()


def test_direct_annotation_cannot_silently_remain_in_no_annotation_view(tiny_export):
    args = tiny_export
    direct_annotation(args, missing_source=True)
    with pytest.raises(ValueError, match="valid unannotated source candidate"):
        exporter.build(args)
    assert not args.output_dataset.exists()


def image_updater():
    spec = importlib.util.spec_from_file_location("update_mkgy_test", SPEC.origin.replace(
        "build_completed_mkgy_dataset.py", "update_completed_mkgy_images.py"))
    updater = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(updater)
    return updater


def new_image_job(args):
    root = args.source_dataset.parent / "new_image_job"
    exporter.save(root / "job_config.json", exporter.load(args.image_job[0] / "job_config.json"))
    exporter.save(root / "entity_manifest.json", [{"entity_key": "Rejected", "entity_id": 2}])
    directory = root / "entities/Rejected"
    image = directory / "generated_images/image_001.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), "purple").save(image)
    exporter.save(image.with_suffix(".json"), {"entity_key": "Rejected", "candidate_id": "image_001", "positive_prompt": "New grounded candidate"})
    exporter.save(directory / "4_kg_aware_candidate_consistency_ranking.json", ranked(judgment()))
    exporter.save(root / "checkpoints/Rejected.json", {"status": "completed", "artifact_dir": str(directory)})
    return root


def test_incremental_update_adds_images_in_place_and_retains_baselines_and_old_assets(tiny_export):
    args = tiny_export
    exporter.build(args)
    root = args.output_dataset
    old_files = {name: (root / name).read_bytes() for name in
                 (*exporter.CORE, "entity_info.json", "experiment_inputs/original.jsonl", "experiment_inputs/text_only.jsonl")}
    image = root / "images_by_id/1/generated.png"
    inode, digest = image.stat().st_ino, exporter.sha(image)
    directory_inode = root.stat().st_ino
    job = new_image_job(args)
    updater = image_updater()
    backup = root.parent / "update_backup"
    receipt = updater.update(root, [job], backup)
    assert receipt["status"] == "completed" and receipt["added_images"] == 1
    assert receipt["remaining_missing_image_entities"] == 0
    assert root.stat().st_ino == directory_inode and image.stat().st_ino == inode and exporter.sha(image) == digest
    assert all((root / name).read_bytes() == original for name, original in old_files.items())
    assert (root / "images/Rejected/image.png").resolve() == root / "images_by_id/2/generated.png"
    assert not read_view(root, "original")[2]["has_image"]
    assert read_view(root, "both")[2]["has_image"]
    assert np.load(root / "masks/generated_image.npy").tolist() == [False, True, True, False, True]
    assert exporter.load(root / "dataset_summary.json")["added_image_entities"] == 3
    assert len((root / "image_alignment/missing_images.tsv").read_text().splitlines()) == 1
    assert exporter.load(backup / "before/dataset_summary.json")["added_image_entities"] == 2
    assert updater.update(root, [job], root.parent / "unused")["status"] == "unchanged"


def test_incremental_failure_restores_original_files_and_removes_new_assets(tiny_export, monkeypatch):
    args = tiny_export
    exporter.build(args)
    root = args.output_dataset
    before = {str(f.relative_to(root)): f.read_bytes() for f in root.rglob("*") if f.is_file() and not f.is_symlink()}
    job = new_image_job(args)
    updater = image_updater()
    def fail(*args):
        raise ValueError("Simulated validation failure")
    monkeypatch.setattr(updater.export, "validate_export", fail)
    with pytest.raises(ValueError, match="Simulated validation failure"):
        updater.update(root, [job], root.parent / "update_backup")
    assert all((root / name).read_bytes() == original for name, original in before.items())
    assert not (root / "images_by_id/2/generated.png").exists()
    assert not (root / "images/Rejected/image.png").is_symlink()
    assert not (root / "completion_metadata/UPDATE_IN_PROGRESS.json").exists()


def test_changed_source_graph_is_rejected_before_creating_output(tiny_export):
    args = tiny_export
    (args.source_dataset / "train.txt").write_text("Recover linked AC/DC .\n")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        exporter.build(args)
    assert not args.output_dataset.exists()


def test_annotation_must_match_both_transcription_and_recovered_image(tiny_export):
    args = tiny_export
    image = args.reflection_job / "entities/Recover/generated_images/image_safe_001.png"
    Image.new("RGB", (8, 8), "yellow").save(image)
    with pytest.raises(ValueError, match="successful text recognition"):
        exporter.build(args)
    assert not args.output_dataset.exists()


def test_corrupt_original_image_does_not_publish_dataset(tiny_export):
    args = tiny_export
    (args.source_dataset / "images_by_id/0/001.png").write_bytes(b"corrupted image")
    with pytest.raises(ValueError, match="Copied image fingerprint mismatch"):
        exporter.build(args)
    assert not args.output_dataset.exists()


@pytest.mark.parametrize("relative", ["../escape.png", "/tmp/escape.png", "images/../../escape.png"])
def test_relative_asset_paths_cannot_escape_dataset(tmp_path, relative):
    with pytest.raises(ValueError):
        exporter.safe_path(tmp_path, relative)


@pytest.mark.parametrize("change", [
    {"gate": {"decision": "reject"}}, {"expression_eligible": False},
    {"repair_eligible": False}, {"final_score": float("nan")},
    {"scores": {"components": {"gpt4omini_judge": .7, "clip": .3}}},
])
def test_invalid_selected_candidates_cannot_enter_export(change):
    assert not exporter.selected_is_valid(judgment(**change), exporter.IMAGE_COMPONENTS)
