"""Sampling and replay must preserve source candidates and execute real scoring hooks."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from mmkgc.io import RunWriter
from test_missing_image_completion import record, result

PROJECT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("score_mkgy_images", PROJECT / "scripts/score_mkgy_generated_images.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
batch = runner.batch


def test_random_sample_reproducible_unique_and_does_not_exclude_first_entities(tmp_path):
    source = tmp_path / "source"
    batch.save(source / "job_config.json", {"skip_stage4": True, "candidate_budget": 3})
    manifest = [{"entity_id": i, "entity_key": f"Q{i}"} for i in range(80)]
    batch.save(source / "entity_manifest.json", manifest)
    for row in manifest:
        batch.save(source / "checkpoints" / (row["entity_key"] + ".json"), {
            "status": "generated" if row["entity_id"] < 75 else "failed", "generated_image_count": 3,
            "artifact_dir": str(source / "entities" / row["entity_key"]), "generated_images": []})
    selected, eligible, _ = runner.select_sample(source, 50, 20261121)
    repeated, _, _ = runner.select_sample(source, 50, 20261121)
    assert selected == repeated
    assert eligible == 75 and len({r['entity_id'] for r in selected}) == 50
    assert min(r['entity_id'] for r in selected) < 10
    assert max(r['entity_id'] for r in selected) < 75
    assert runner.select_sample(source, 50, 42)[0] != selected
    with pytest.raises(ValueError, match="Sample size"):
        runner.select_sample(source, 76, 20261121)
    selected, eligible, _ = runner.select_sample(source, 2, 0, include_keys={"Q2", "Q7"})
    assert eligible == 2 and [r["entity_key"] for r in selected] == ["Q2", "Q7"]
    with pytest.raises(ValueError, match="Requested reflection entities"):
        runner.select_sample(source, 1, 0, include_keys={"Q79"})


def stage4_failure_source(tmp_path):
    source = tmp_path / "source"
    batch.save(source / "job_config.json", {"skip_stage4": False, "candidate_budget": 3})
    manifest = [{"entity_id": i, "entity_key": f"Q{i}"} for i in range(4)]
    batch.save(source / "entity_manifest.json", manifest)
    for item, status, stage, count in zip(manifest, ("failed", "completed", "failed", "failed"),
                                         ("stage4", "stage4", "stage3", "stage4"), (3, 3, 3, 2)):
        directory = source / "entities" / item["entity_key"]
        batch.save(source / "checkpoints" / (item["entity_key"] + ".json"), {
            "status": status, "failed_stage": stage, "error_type": "RankingEvaluationError",
            "initial_image_count": count, "generated_image_count": count, "artifact_dir": str(directory)})
        batch.save(directory / "3_relation_alternation_generation.json", {"data": {
            "candidate_budget": 3, "image_candidates": [{"candidate_id": f"image_{i:03d}"} for i in range(1, 4)]}})
        images = directory / "generated_images"
        images.mkdir()
        for i in range(1, 4):
            (images / f"image_{i:03d}.png").write_bytes(f"original PNG {i}".encode())
    return source


def test_stage4_recovery_only_selects_full_preserved_failures_and_never_relabels_source(tmp_path):
    source = stage4_failure_source(tmp_path)
    paths = list(source.rglob("*"))
    before = {p: p.read_bytes() for p in paths if p.is_file()}
    with pytest.raises(ValueError, match="Stage 0-3"):
        runner.select_sample(source, 1, 0)
    selected, eligible, config = runner.select_sample(source, 1, 0, recover_failed_stage4=True)
    assert eligible == 1 and [r["entity_key"] for r in selected] == ["Q0"]
    assert config["skip_stage4"] is False
    assert selected[0]["source_failure"]["failed_stage"] == "stage4"
    images = selected[0]["source_images"]
    assert len(images) == 3
    assert all(batch.sha256(Path(i["image_path"])) == i["image_sha256"] for i in images)
    assert {p: p.read_bytes() for p in paths if p.is_file()} == before


@pytest.mark.parametrize("damage", ["missing_png", "duplicate_candidate", "escaping_directory"])
def test_stage4_recovery_rejects_incomplete_or_escaping_saved_images(tmp_path, damage):
    source = stage4_failure_source(tmp_path)
    directory = source / "entities/Q0"
    if damage == "missing_png":
        (directory / "generated_images/image_002.png").unlink()
    elif damage == "duplicate_candidate":
        path = directory / "3_relation_alternation_generation.json"
        data = batch.load(path)
        data["data"]["image_candidates"][1]["candidate_id"] = "image_001"
        batch.save(path, data)
    else:
        checkpoint = source / "checkpoints/Q0.json"
        data = batch.load(checkpoint)
        data["artifact_dir"] = str(tmp_path)
        batch.save(checkpoint, data)
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.select_sample(source, 1, 0, recover_failed_stage4=True)


def test_scoring_text_overrides_restore_generation_inputs_without_touching_other_entities():
    store = SimpleNamespace(entity_key=lambda i: f"Q{i}", entity_info={
        "Q1": {"description": "", "label": "one"}, "Q2": {"description": "original"}},
        entity_texts={"Q1": "stale", "Q2": "original"})
    original = store.entity_info["Q1"]
    runner.apply_record_text_overrides(store, [{"entity_key": "Q1", "entity_id": 1}], {
        "Q1": {"entity_id": 1, "text": "judged source text"}})
    assert store.entity_info["Q1"]["description"] == "judged source text"
    assert original["description"] == ""
    assert "Q1" not in store.entity_texts
    assert store.entity_info["Q2"]["description"] == store.entity_texts["Q2"] == "original"
    with pytest.raises(ValueError, match="outside the scoring manifest"):
        runner.apply_record_text_overrides(store, [{"entity_key": "Q1", "entity_id": 1}], {
            "Q2": {"entity_id": 2, "text": "unexpected"}})


def test_replay_scores_saved_images_and_checkpoints_round_without_initial_generation(tmp_path, monkeypatch):
    root = tmp_path / "job"
    batch.save(root / "job_config.json", {"candidate_budget": 3, "runtime_kwargs": {"candidate_budget": 3},
                                         "require_full_initial_budget": False})
    source_image = tmp_path / "source.png"
    source_image.write_bytes(b"original image")
    batch.save(root / "entity_manifest.json", [{"entity_key": "Q1", "entity_id": 1,
               "source_entity_dir": str(tmp_path / "source"),
               "source_images": [{"image_path": str(source_image), "image_sha256": batch.sha256(source_image)}]}])
    generated = {"saved": "all original candidates"}
    monkeypatch.setattr("mmkgc.io.resume.load_saved_image_run", lambda *args: ("prepared", generated))

    class Engine:
        def rank(self, context):
            return {"ranking_status": "completed", "image_ranking": {"best_candidate_id": "image_001", "ranked_candidates": []}}

    class Pipeline:
        ranking_engine = Engine()
        calls = 0

        def run(self, *args):
            pytest.fail("Initial Stage 0-3 must not be called")

        def finish(self, prepared, *, generation_result):
            assert prepared == "prepared" and generation_result is generated
            self.calls += 1
            self.ranking_engine.rank("original context")
            return result(record())

    pipeline = Pipeline()
    store = SimpleNamespace(build_record=lambda *args: record())
    runner.run_replay(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0001", {}))
    entity = root / "entities/Q1"
    assert (entity / "stage4_round_01.json").is_file()
    assert batch.load(entity / "scoring_rounds.json")[0]["best_candidate_id"] == "image_001"
    assert batch.load(entity / "source_generation.json")["initial_generation_reused"]
    assert batch.load(root / "checkpoints/Q1.json")["status"] == "completed"
    assert source_image.read_bytes() == b"original image"
    assert batch.load(root / "stage4_reflection_summary.json")["processed_entities"] == 1
    runner.run_replay(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0002", {}), True)
    assert pipeline.calls == 1


def test_excluded_entities_are_removed_before_reproducible_sampling(tmp_path):
    source = tmp_path / "source"
    batch.save(source / "job_config.json", {"skip_stage4": True, "candidate_budget": 3})
    manifest = [{"entity_id": i, "entity_key": f"Q{i}"} for i in range(10)]
    batch.save(source / "entity_manifest.json", manifest)
    for row in manifest:
        batch.save(source / "checkpoints" / (row["entity_key"] + ".json"), {
            "status": "generated" if row["entity_id"] < 9 else "failed", "generated_image_count": 3,
            "artifact_dir": str(source / "entities" / row["entity_key"]), "generated_images": []})
    excluded = {"Q0", "Q4", "Q8", "Q9", "not-in-source"}
    selected, eligible, _ = runner.select_sample(source, 3, 20261122, exclude_keys=excluded)
    repeated, repeated_eligible, _ = runner.select_sample(source, 3, 20261122, exclude_keys=tuple(excluded))
    assert (selected, eligible) == (repeated, repeated_eligible)
    assert eligible == 6
    keys = {row["entity_key"] for row in selected}
    assert len(keys) == 3 and not keys.intersection(excluded)
    assert [row["entity_id"] for row in selected] == sorted(row["entity_id"] for row in selected)
    remaining, _, _ = runner.select_sample(source, eligible, 20261122, exclude_keys=excluded)
    assert {row["entity_key"] for row in remaining} == {"Q1", "Q2", "Q3", "Q5", "Q6", "Q7"}
    with pytest.raises(ValueError, match="Sample size"):
        runner.select_sample(source, eligible + 1, 20261122, exclude_keys=excluded)


def test_completed_exclusions_skip_only_entities_that_completed_full_scoring(tmp_path):
    prior = tmp_path / "prior"
    batch.save(prior / "job_config.json", {"skip_stage4": False, "observation_only": False})
    manifest = [{"entity_id": i, "entity_key": key} for i, key in enumerate(
        ["scored", "failed", "pending", "missing-checkpoint"])]
    manifest_path = prior / "entity_manifest.json"
    batch.save(manifest_path, manifest)
    statuses = {"scored": "completed", "failed": "failed", "pending": "pending"}
    for key, status in statuses.items():
        batch.save(prior / "checkpoints" / (key + ".json"), {"entity_key": key, "status": status})
    excluded, inputs = runner.completed_exclusions(prior)
    assert excluded == {"scored"}
    inputs = {Path(path) for path in inputs}
    assert manifest_path in inputs
    assert prior / "checkpoints/scored.json" in inputs
    assert prior / "checkpoints/failed.json" not in inputs
    assert prior / "checkpoints/pending.json" not in inputs


@pytest.mark.parametrize("config", [
    {"skip_stage4": True, "observation_only": False},
    {"skip_stage4": False, "observation_only": True},
])
def test_exclusion_job_must_have_run_full_stage4_not_generation_or_observation_only(tmp_path, config):
    batch.save(tmp_path / "job_config.json", config)
    batch.save(tmp_path / "entity_manifest.json", [{"entity_key": "Q1", "entity_id": 1}])
    batch.save(tmp_path / "checkpoints/Q1.json", {"entity_key": "Q1", "status": "completed"})
    with pytest.raises(ValueError):
        runner.completed_exclusions(tmp_path)
