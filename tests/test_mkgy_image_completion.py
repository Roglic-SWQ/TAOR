"""MKG-Y full scope, three scored candidates, safe paths and frozen resume."""
from argparse import Namespace
from dataclasses import asdict
import importlib.util
import io
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

from PIL import Image
import pytest

from mmkgc.data import EntityRecord
from mmkgc.io import RunWriter
from mmkgc.io.writer import _entity_dir_name


PROJECT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("mkgy_images", PROJECT / "scripts/complete_mkgy_missing_images.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
batch = runner.batch


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    dataset = project / "datasets/MKG-Y"
    dataset.mkdir(parents=True)
    (dataset / "entity2id.txt").write_text("A_(person) 0\nPetar_Mudreša 1\nExisting 2\n")
    (dataset / "relation2id.txt").write_text("knows 0\n")
    (dataset / "train.txt").write_text("A_(person) knows Existing .\n")
    (dataset / "valid.txt").write_text("")
    # The other missing entity does not occur in test or train.
    (dataset / "test.txt").write_text("A_(person) knows Existing .\n")
    batch.save(dataset / "entity_info.json", {})
    alignment = dataset / "image_alignment"
    alignment.mkdir()
    (alignment / "missing_images.tsv").write_text(
        "entity_name\tentity_id\tlabel\treason\nA_(person)\t0\tA\tno_source_folder\n"
        "Petar_Mudreša\t1\tPetar Mudreša\tno_source_folder\n")
    batch.save(alignment / "entity2images.json", {"A_(person)": [], "Petar_Mudreša": [], "Existing": ["original.png"]})
    (dataset / "original.png").write_bytes(b"original is read only")
    shutil.copytree(PROJECT / "configs", project / "configs")
    (project / "mmkgc").mkdir()
    (project / "mmkgc/__init__.py").write_text("VERSION = 1\n")
    prompt = project / "mmkgc/ranking/prompts/image_judge_observations_v5.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("Inspect supplied pixels and return observations.\n")
    monkeypatch.setattr(runner, "PROJECT", project)
    monkeypatch.setattr(batch, "PROJECT", project)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return project


def args(project):
    return Namespace(dataset_dir=str(project / "datasets/MKG-Y"), expected_entities=2,
                     candidate_budget=3, job_dir=str(project / "outputs/test job"), serial_entities=True)


def test_all_original_missing_entities_not_only_test_and_source_unchanged(project):
    dataset = project / "datasets/MKG-Y"
    before = {str(p): batch.sha256(p) for p in dataset.rglob("*") if p.is_file()}
    rows = runner.missing_manifest(dataset)
    assert [row["entity_id"] for row in rows] == [0, 1]
    assert [row["train_degree"] for row in rows] == [1, 0]
    root = runner.prepare(args(project))
    job = runner.check(root)
    assert job.config["expected_initial_images"] == 6
    assert job.config["runtime_kwargs"]["candidate_budget"] == 3
    assert job.config["require_full_initial_budget"] is True
    assert job.config["skip_stage4"] is False
    assert job.config["code_frozen"] is True
    assert (root / "config_snapshots/complete_mkgw_missing_images.py").is_file()
    assert (root / "code_snapshot/mmkgc/ranking/prompts/image_judge_observations_v5.txt").read_text() == \
        "Inspect supplied pixels and return observations.\n"
    assert {str(p): batch.sha256(p) for p in dataset.rglob("*") if p.is_file()} == before
    # Editing the live project does not alter the frozen job.
    (project / "mmkgc/__init__.py").write_text("VERSION = 2\n")
    runner.check(root)
    (root / "code_snapshot/mmkgc/__init__.py").write_text("VERSION = 3\n")
    with pytest.raises(RuntimeError, match="Queued input changed"):
        runner.check(root)


def test_changed_scope_is_rejected_before_job_creation(project):
    batch.save(project / "datasets/MKG-Y/image_alignment/entity2images.json",
               {"A_(person)": ["new.png"], "Petar_Mudreša": [], "Existing": ["original.png"]})
    with pytest.raises(ValueError, match="coverage disagree"):
        runner.prepare(args(project))
    assert not (project / "outputs/test job").exists()


def test_explicit_retry_subset_is_bounded_by_original_missing_list(project):
    keys = project / 'keys.json'
    batch.save(keys, ['Petar_Mudreša'])
    options = args(project)
    options.entity_keys = keys
    options.expected_entities = 1
    root = runner.prepare(options)
    job = runner.check(root)
    assert [row['entity_key'] for row in job.manifest] == ['Petar_Mudreša']
    assert job.config['original_missing_entity_count'] == 2
    assert job.config['expected_initial_images'] == 3
    assert job.config['target_entity_keys'] == ['Petar_Mudreša']


@pytest.mark.parametrize('keys', [['Existing'], ['Petar_Mudreša', 'Petar_Mudreša'], []])
def test_invalid_retry_subset_is_rejected_before_output_creation(project, keys):
    path = project / 'keys.json'
    batch.save(path, keys)
    options = args(project)
    options.entity_keys = path
    with pytest.raises(ValueError, match='subset'):
        runner.prepare(options)
    assert not Path(options.job_dir).exists()


def test_completed_text_override_requires_selected_content_and_identical_graph(project):
    import hashlib
    source = project / 'datasets/MKG-Y'
    batch.save(source / 'entity_info.json', {'A_(person)': {'description': ''},
                                            'Petar_Mudreša': {'description': ''}, 'Existing': {'description': 'Original'}})
    completed = project / 'datasets/completed'
    completed.mkdir()
    for name in ('entity2id.txt', 'relation2id.txt', 'train.txt', 'valid.txt', 'test.txt'):
        shutil.copy2(source / name, completed / name)
    text = 'Petar Mudreša is a footballer.'
    batch.save(completed / 'entity_info.json', {'Petar_Mudreša': {'description': text}})
    manifest = completed / 'completion_metadata/generated_text_manifest.jsonl'
    manifest.parent.mkdir()
    row = {'entity_key': 'Petar_Mudreša', 'entity_id': 1, 'text': text,
           'text_sha256': hashlib.sha256(text.encode()).hexdigest(), 'evidence_file': 'completion_metadata/score.json'}
    manifest.write_text(json.dumps(row) + '\n')
    batch.save(completed / row['evidence_file'], {'selected_judgment': {'gate': {'decision': 'pass'}}})
    selected = [r for r in runner.missing_manifest(source) if r['entity_id'] == 1]
    assert runner.completed_text_overrides(source, completed, selected)['Petar_Mudreša']['text'] == text
    (completed / 'train.txt').write_text('Altered graph\n')
    with pytest.raises(ValueError, match='changes graph'):
        runner.completed_text_overrides(source, completed, selected)


def record():
    return EntityRecord(0, "A_(person)", "A", "Available text", [],
                        {"text": "Available text", "image": None}, {"text": "Available text", "image": None})


def result(entity, *, passed=True, count=3):
    artifacts, candidates = [], []
    for index, color in enumerate(("red", "green", "blue")[:count], 1):
        candidate_id = f"image_{index:03d}"
        stream = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(stream, format="PNG")
        artifacts.append({"candidate_id": candidate_id, "relative_image_path": f"generated_images/{candidate_id}.png",
                          "image_bytes": stream.getvalue()})
        candidates.append({"candidate_id": candidate_id, "target_modality": "image",
                           "final_score": 0.95 if index == 2 else 0.5,
                           "hard_gate": {"decision": "pass" if passed else "reject", "hard_reasons": []}})
    best = "image_002" if passed else None
    return {"entity": asdict(entity), "generated_image_artifacts": artifacts,
            "kg_aware_candidate_consistency_ranking": {"image_ranking": {
                "best_candidate_id": best, "ranked_candidates": candidates,
                "top_5_candidates": candidates if passed else [], "rejected_candidates": [] if passed else candidates}},
            "final": {"entity_key": entity.entity_key, "best_image_candidate_id": best,
                      "ranking_status": "completed" if passed else "rejected", "counts": {"image": count}}}


@pytest.mark.parametrize("passed,count,status", [(True, 3, "completed"), (False, 3, "no_valid_image"), (True, 2, "failed")])
def test_three_candidates_scored_best_export_special_name_and_resume(tmp_path, monkeypatch, passed, count, status):
    root = tmp_path / "job"
    batch.save(root / "job_config.json", {"runtime_kwargs": {"candidate_budget": 3}, "require_full_initial_budget": True,
                                         "qwen_endpoint": "http://test/v1"})
    batch.save(root / "entity_manifest.json", [{"entity_id": 0, "entity_key": "A_(person)", "label": "A"}])
    job = batch.Job(root)
    monkeypatch.setattr(batch, "qwen_health", lambda *_: None)
    calls = []

    def run(entity, mode):
        calls.append(entity.entity_key)
        assert mode == "image" and entity.image_paths == []
        return result(entity, passed=passed, count=count)

    pipeline = SimpleNamespace(run=run)
    store = SimpleNamespace(build_record=lambda *_: record())
    writer = RunWriter(root / "attempts", "attempt_0001", {})
    batch.run_entities(job, pipeline, store, writer)
    row = batch.load(root / "checkpoints/A_(person).json")
    assert row["status"] == status
    directory = _entity_dir_name("A_(person)")
    artifacts = root / "entities" / directory
    assert (artifacts / "final.json").is_file()
    assert len(list((artifacts / "generated_images").glob("*.png"))) == count
    best = root / "completed_images" / directory / "image.png"
    assert best.exists() == (status == "completed")
    if status == "completed":
        assert best.read_bytes() == (artifacts / "generated_images/image_002.png").read_bytes()
        assert row["initial_image_count"] == 3
        batch.run_entities(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0002", {}), True)
        assert len(calls) == 1
        # A damaged winner must be regenerated on resume.
        best.write_bytes(b"damaged")
        batch.run_entities(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0003", {}), True)
        assert len(calls) == 2


def test_frozen_worker_resolves_stage4_under_source_project(project, monkeypatch):
    root = runner.prepare(args(project))
    config = batch.load(root / "job_config.json")
    monkeypatch.setattr(batch, "qwen_health", lambda *_: None)
    monkeypatch.setattr(batch.os, "chdir", lambda *_: None)
    runtime_kwargs, ranker_roots = [], []
    pipeline = SimpleNamespace(skip_stage4=True)
    monkeypatch.setattr("mmkgc.defaults.build_default_mainline_runtime",
                        lambda **kwargs: runtime_kwargs.append(kwargs) or SimpleNamespace(pipeline=pipeline))
    monkeypatch.setattr("mmkgc.ranking.factory.build_model_fusion_engine",
                        lambda source, path: ranker_roots.append((source, path)) or object())
    monkeypatch.setattr(batch, "run_entities", lambda *a, **kw: None)
    assert batch.worker(root) == 0
    assert runtime_kwargs[0]["skip_stage4"] is True
    assert pipeline.skip_stage4 is False
    assert ranker_roots == [(str(project), config["runtime_kwargs"]["stage4_config"])]


def test_help_needs_no_models_or_conda():
    process = subprocess.run(["bash", str(PROJECT / "scripts/run_mkgy_image_completion.sh"), "--help"],
                             capture_output=True, text=True)
    assert process.returncode == 0
    assert "519" in process.stdout and "Stage 4" in process.stdout and "--resume" in process.stdout


def generation_args(project):
    options = args(project)
    options.skip_stage4 = True
    return options


def test_generation_preparation_needs_no_stage4_configs_and_rejects_scored_resume(project):
    for name in ("stage4-model-fusion-gpu1-visible.yaml", "openai-gpt4o-mini-judge.yaml"):
        (project / "configs" / name).unlink()
    root = runner.prepare(generation_args(project))
    job = runner.check(root, require_generation_only=True)
    assert job.config["skip_stage4"] is True
    assert job.config["runtime_kwargs"]["skip_stage4"] is True
    assert job.config["entity_pipeline"] is False
    assert not (root / "config_snapshots/openai-gpt4o-mini-judge.yaml").exists()
    assert not (root / "config_snapshots/stage4-model-fusion-gpu1-visible.yaml").exists()
    assert batch.load(root / "progress.json")["stage4_deferred"] is True
    # A saved scored job must not be silently resumed by the generation entry.
    config = job.config
    config["skip_stage4"] = False
    config["runtime_kwargs"]["skip_stage4"] = False
    batch.save(root / "job_config.json", config)
    with pytest.raises(ValueError, match="includes Stage 4"):
        runner.check(root, require_generation_only=True)


def test_generation_service_check_only_probes_qwen(project, monkeypatch):
    root = runner.prepare(generation_args(project))
    models, probes = [], []

    def load_model(path):
        models.append(Path(path).name)
        return SimpleNamespace(model_name="local-qwen", base_url="http://local-test/v1", api_key="EMPTY")

    class Response:
        def __enter__(self):
            return io.StringIO('{"choices":[{"message":{"content":"OK"}}]}')

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("mmkgc.adapters.qwen.load_qwen_config", load_model)
    monkeypatch.setattr("mmkgc.defaults.load_runtime_environment", lambda *_: None)
    monkeypatch.setattr("urllib.request.urlopen", lambda req, **kw: probes.append(req.full_url) or Response())
    monkeypatch.setattr("mmkgc.ranking.profiles.preflight_stage4_profile",
                        lambda *a, **kw: pytest.fail("Stage 4 resources must not be checked"))
    runner.check(root, services=True, require_generation_only=True)
    assert models == ["qwen7b-mainline.yaml"]
    assert probes == ["http://local-test/v1/chat/completions"]


def test_generation_worker_never_builds_ranker(project, monkeypatch):
    root = runner.prepare(generation_args(project))
    monkeypatch.setattr(batch, "qwen_health", lambda *_: None)
    monkeypatch.setattr(batch.os, "chdir", lambda *_: None)
    initialized = []
    pipeline = SimpleNamespace(skip_stage4=True)
    monkeypatch.setattr("mmkgc.defaults.build_default_mainline_runtime",
                        lambda **kwargs: initialized.append(kwargs) or SimpleNamespace(pipeline=pipeline))
    monkeypatch.setattr("mmkgc.ranking.factory.build_model_fusion_engine",
                        lambda *a, **kw: pytest.fail("Stage 4 ranker must not be constructed"))
    monkeypatch.setattr(batch, "run_entities", lambda *a, **kw: None)
    assert batch.worker(root) == 0
    assert initialized[0]["skip_stage4"] is True
    assert pipeline.skip_stage4 is True


def test_generation_saves_three_images_and_resumes_without_exporting_winner(tmp_path, monkeypatch):
    root = tmp_path / "job"
    batch.save(root / "job_config.json", {"runtime_kwargs": {"candidate_budget": 3, "skip_stage4": True},
                                         "skip_stage4": True, "require_full_initial_budget": True,
                                         "qwen_endpoint": "http://test/v1"})
    batch.save(root / "entity_manifest.json", [{"entity_id": 0, "entity_key": "A_(person)", "label": "A"}])
    monkeypatch.setattr(batch, "export_best", lambda *a: pytest.fail("No best image in Stage 0-3 mode"))
    calls = []

    def run(entity, mode):
        calls.append(entity.entity_key)
        payload = result(entity)
        payload["kg_aware_candidate_consistency_ranking"] = {"ranking_status": "not_evaluated", "evaluation_skipped": True}
        payload["final"].update(stage4_deferred=True, ranking_status="not_evaluated", best_image_candidate_id=None)
        return payload

    pipeline = SimpleNamespace(run=run)
    store = SimpleNamespace(build_record=lambda *_: record())
    batch.run_entities(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0001", {}))
    row = batch.load(root / "checkpoints/A_(person).json")
    assert row["status"] == "generated" and row["generated_image_count"] == 3
    assert row["stage4_deferred"] is True
    assert not (root / "completed_images").exists()
    assert batch.load(root / "progress.json")["generated_image_count"] == 3
    batch.run_entities(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0002", {}), True)
    assert len(calls) == 1
    Path(row["generated_images"][0]["image_path"]).write_bytes(b"damaged")
    batch.run_entities(batch.Job(root), pipeline, store, RunWriter(root / "attempts", "attempt_0003", {}), True)
    assert len(calls) == 2


def test_generation_launcher_uses_only_generation_mode_for_prepare_and_resume(tmp_path):
    project = tmp_path / "shell project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    for name in ("run_mkgy_image_generation.sh", "run_mkgy_image_completion.sh"):
        shutil.copy2(PROJECT / "scripts" / name, scripts / name)
    journal = tmp_path / "calls.jsonl"
    probe = tmp_path / "python-probe"
    probe.write_text("#!" + sys.executable + "\n" + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with Path(os.environ['PROBE_JOURNAL']).open('a') as stream:
    stream.write(json.dumps(args) + '\\n')
if '--job-dir' in args:
    root = Path(args[args.index('--job-dir') + 1])
    (root / 'config_snapshots').mkdir(parents=True)
    (root / 'job_config.json').write_text('{}')
    (root / 'config_snapshots/completion_runner.py').write_text('# probe')
''')
    probe.chmod(0o755)
    root = project / "outputs/job with spaces"
    env = {**os.environ, "MMKGC_PYTHON": str(probe), "PROBE_JOURNAL": str(journal), "JOB_DIR": str(root)}
    launcher = scripts / "run_mkgy_image_generation.sh"
    process = subprocess.run(["bash", str(launcher), "--prepare-only"], env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(calls) == 2
    assert all("--skip-stage4" in call for call in calls)
    assert all("--check-services" not in call and "--worker" not in call for call in calls)
    journal.write_text("")
    process = subprocess.run(["bash", str(launcher), "--resume", str(root), "--retry-failed"],
                             env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(calls) == 3
    assert all("--skip-stage4" in call for call in calls)
    assert "--retry-failed" in calls[-1] and "--launch" in calls[-1]


def test_generation_help_needs_no_conda():
    process = subprocess.run(["bash", str(PROJECT / "scripts/run_mkgy_image_generation.sh"), "--help"],
                             env={**os.environ, "MMKGC_PYTHON": "/nonexistent"}, capture_output=True, text=True)
    assert process.returncode == 0
    assert "519" in process.stdout and "Stage 0–3" in process.stdout
