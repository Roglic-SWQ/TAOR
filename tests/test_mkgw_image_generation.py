"""Verify current MKG-W QIDs, full missing scope, frozen resume and GPU routing."""
from argparse import Namespace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml


PROJECT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "mkgw_generation", PROJECT / "scripts/complete_mkgw_image_generation.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


@pytest.fixture
def project(tmp_path, monkeypatch):
    # Load the real package before prepare() places the synthetic project first.
    import mmkgc.data

    root = tmp_path / "project"
    dataset = root / "datasets/MKG-W"
    (dataset / "image_alignment").mkdir(parents=True)
    for name, content in {
        "entity2id.txt": "http://www.wikidata.org/entity/Q1 0\nhttp://www.wikidata.org/entity/Q2 1\nhttp://www.wikidata.org/entity/Q3 2\n",
        "relation2id.txt": "P31 0\n",
        "train.txt": "http://www.wikidata.org/entity/Q1 P31 http://www.wikidata.org/entity/Q3\n",
        "valid.txt": "",
        "test.txt": "http://www.wikidata.org/entity/Q1 P31 http://www.wikidata.org/entity/Q3\n",
        "entity_info.json": json.dumps({"Q1": {"label": "Missing one", "description": "Original text"}}),
        "image_alignment/missing_images.tsv": "entity_uri\tentity_qid\tentity_id\tlabel\treason\n"
            "http://www.wikidata.org/entity/Q1\tQ1\t0\tMissing one\tno_folder\n"
            "http://www.wikidata.org/entity/Q2\tQ2\t1\tMissing two\tno_folder\n",
        "image_alignment/qid2images.json": json.dumps({"Q1": [], "Q2": [], "Q3": ["original.png"]}),
        "original.png": "original data",
    }.items():
        (dataset / name).write_text(content)
    shutil.copytree(PROJECT / "configs", root / "configs")
    (root / "mmkgc").mkdir()
    (root / "mmkgc/__init__.py").write_text("VERSION = 1\n")
    monkeypatch.setattr(runner, "PROJECT", root)
    monkeypatch.setattr(runner.batch, "PROJECT", root)
    monkeypatch.setattr(sys, "path", list(sys.path))
    options = Namespace(dataset_dir=dataset, job_dir=root / "outputs/job", candidate_budget=3,
        expected_entities=2, qwen_endpoint="http://127.0.0.1:12345/v1", sdxl_seed=20261215,
        keep_image_models_on_gpu=True)
    return root, dataset, options


def test_all_qids_include_entity_outside_test_and_freeze_without_changing_sources(project):
    root, dataset, options = project
    before = {str(path): runner.batch.sha256(path) for path in dataset.rglob("*") if path.is_file()}
    job = runner.check(runner.prepare(options))
    assert [(row["entity_key"], row["entity_id"], row["train_degree"]) for row in job.manifest] == [
        ("Q1", 0, 1), ("Q2", 1, 0)]
    assert job.config["expected_initial_images"] == 6
    assert job.config["entity_pipeline"] is False
    kwargs = job.config["runtime_kwargs"]
    assert kwargs["skip_stage4"] is True
    assert "stage4_config" not in kwargs
    assert kwargs["stage1_reranker_device"] == kwargs["sdxl_device"] == "cuda:0"
    assert kwargs["keep_image_models_on_gpu"] is True
    assert kwargs["stage1_identity_mode"] == "semantic"
    assert (job.root / "config_snapshots/complete_mkgw_missing_images.py").is_file()
    assert not (job.root / "config_snapshots/openai-gpt4o-mini-judge.yaml").exists()
    for name in ("mainline", "stage1", "stage2"):
        model = yaml.safe_load((job.root / f"config_snapshots/qwen7b-{name}.yaml").read_text())
        assert model["lmm"]["base_url"] == options.qwen_endpoint
    assert before == {str(path): runner.batch.sha256(path) for path in dataset.rglob("*") if path.is_file()}
    (root / "mmkgc/__init__.py").write_text("VERSION = 2\n")
    runner.check(job.root)
    (job.root / "code_snapshot/mmkgc/__init__.py").write_text("VERSION = 3\n")
    with pytest.raises(RuntimeError, match="Queued input changed"):
        runner.check(job.root)


@pytest.mark.parametrize("change", ["id", "coverage", "count"])
def test_invalid_scope_is_rejected_before_creating_job(project, change):
    _, dataset, options = project
    if change == "id":
        path = dataset / "image_alignment/missing_images.tsv"
        path.write_text(path.read_text().replace("Q2\t1\t", "Q2\t2\t"))
    elif change == "coverage":
        runner.batch.save(dataset / "image_alignment/qid2images.json",
                         {"Q1": [], "Q2": ["unexpected.png"], "Q3": ["original.png"]})
    else:
        options.expected_entities = 1
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.job_dir.exists()


@pytest.fixture
def shell_fixture(tmp_path):
    root = tmp_path / "project with spaces"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    launcher = scripts / "run_mkgw_image_generation.sh"
    shutil.copyfile(PROJECT / "scripts" / launcher.name, launcher)
    probe = tmp_path / "python probe"
    probe.write_text("#!" + sys.executable + "\n" + '''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with Path(os.environ['PROBE_JOURNAL']).open('a') as stream:
    stream.write(json.dumps({'args': args, 'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'pipeline_gpu': os.environ.get('PIPELINE_GPU')}) + '\\n')
if '--job-dir' in args:
    root = Path(args[args.index('--job-dir') + 1])
    (root / 'config_snapshots').mkdir(parents=True)
    (root / 'job_config.json').write_text('{}')
    (root / 'config_snapshots/completion_runner.py').write_text('# frozen runner')
if '--worker' in args:
    raise SystemExit(int(os.environ.get('PROBE_WORKER_EXIT', '0')))
''')
    probe.chmod(0o755)
    journal = tmp_path / "journal.jsonl"
    job = root / "outputs/test job"
    env = {**os.environ, "MMKGC_PYTHON": str(probe), "PROBE_JOURNAL": str(journal),
           "JOB_DIR": str(job), "PIPELINE_GPU": "1", "CUDA_VISIBLE_DEVICES": "0,1",
           "QWEN_PORT": "12456", "DATASET_DIR": str(root / "data with spaces")}
    return launcher, job, journal, env


def test_prepare_does_not_call_services_and_resume_routes_frozen_worker_to_gpu1(shell_fixture):
    launcher, job, journal, env = shell_fixture
    result = subprocess.run(["bash", str(launcher), "--prepare-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(calls) == 2
    assert all("--check-services" not in call["args"] and "--worker" not in call["args"] for call in calls)
    args = calls[0]["args"]
    assert args[args.index("--qwen-endpoint") + 1] == "http://127.0.0.1:12456/v1"
    assert args[args.index("--dataset-dir") + 1] == env["DATASET_DIR"]
    journal.write_text("")
    result = subprocess.run(["bash", str(launcher), "--resume", str(job), "--retry-failed"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert all("--job-dir" not in call["args"] for call in calls)
    worker = calls[-1]
    assert str(job / "config_snapshots/completion_runner.py") in worker["args"]
    assert "--launch" in worker["args"] and "--retry-failed" in worker["args"]
    assert worker["gpu"] == worker["pipeline_gpu"] == "1"


def test_foreground_propagates_worker_failure_and_saves_log(shell_fixture):
    launcher, job, _, env = shell_fixture
    env["PROBE_WORKER_EXIT"] = "6"
    result = subprocess.run(["bash", str(launcher), "--foreground"], env=env, capture_output=True, text=True)
    assert result.returncode == 6
    assert (job / "worker.log").is_file()


def test_help_does_not_require_python_or_models():
    result = subprocess.run(["bash", str(PROJECT / "scripts/run_mkgw_image_generation.sh"), "--help"],
        env={**os.environ, "MMKGC_PYTHON": "/nonexistent"}, capture_output=True, text=True)
    assert result.returncode == 0 and "GPU 1" in result.stdout


@pytest.mark.parametrize("option,resident", [(None, True), ("--no-keep-image-models-on-gpu", False)])
def test_cli_defaults_to_resident_models_and_allows_offload(monkeypatch, tmp_path, option, resident):
    argv = ["runner", "--job-dir", str(tmp_path / "job")]
    if option:
        argv.append(option)
    monkeypatch.setattr(sys, "argv", argv)
    captured = []
    monkeypatch.setattr(runner, "prepare", lambda args: captured.append(args) or args.job_dir)
    assert runner.main() == 0
    assert captured[0].keep_image_models_on_gpu is resident
