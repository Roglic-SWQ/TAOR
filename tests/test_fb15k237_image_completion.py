from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest
import yaml
from mmkgc.data.fb15k237 import FB15k237DataStore

PROJECT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "fb15_images", PROJECT / "scripts/complete_fb15k237_missing_images.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    dataset = root / "datasets/FB15k-237"
    (dataset / "image_alignment").mkdir(parents=True)
    for name, text in {
        "entities.txt": "/m/missing\n/m/present\n",
        "relations.txt": "/music/artist/genre\n",
        "train.tsv": "/m/missing\t/music/artist/genre\t/m/present\n",
        "dev.tsv": "", "test.tsv": "",
        "entity2text.txt": "/m/missing\tA cappella\n/m/present\tMusic\n",
        "entity2textlong.txt": "/m/missing\tSinging without instruments.\n/m/present\tMusic.\n",
        "relation2text.txt": "/music/artist/genre\tartist genre\n",
        "image_alignment/missing_images.tsv": "entity_id\treason\n/m/missing\tno_source_image\n",
        "image_alignment/entity2images.json": json.dumps({"/m/missing": [], "/m/present": ["original.jpg"]}),
        "original.jpg": "source image untouched",
    }.items():
        (dataset / name).write_text(text)
    shutil.copytree(PROJECT / "configs", root / "configs")
    (root / "mmkgc").mkdir()
    (root / "mmkgc/__init__.py").write_text("FROZEN = True\n")
    monkeypatch.setattr(runner, "PROJECT", root)
    monkeypatch.setattr(runner.batch, "PROJECT", root)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return root, dataset


@pytest.mark.parametrize("resident", [False, True])
def test_fb15_generation_only_preserves_ids_safe_checkpoints_and_source_files(tmp_path, monkeypatch, resident):
    root, dataset = project(tmp_path, monkeypatch)
    before = {str(p): runner.batch.sha256(p) for p in dataset.rglob("*") if p.is_file()}
    options = Namespace(dataset_dir=str(dataset), expected_entities=1, candidate_budget=3,
        job_dir=root / "outputs/job", qwen_endpoint="http://127.0.0.1:12346/v1",
        reranker_device="cpu", sdxl_seed=20261213, keep_image_models_on_gpu=resident)
    job_dir = runner.prepare(options)
    job = runner.check(job_dir)
    assert job.manifest[0]["entity_key"] == "/m/missing"
    assert job.manifest[0]["checkpoint_key"] == "m_missing"
    assert job.config["skip_stage4"] is True
    assert job.config["runtime_kwargs"]["skip_stage4"] is True
    assert job.config["runtime_kwargs"]["stage1_reranker_device"] == "cpu"
    assert job.config["runtime_kwargs"]["keep_image_models_on_gpu"] is resident
    assert "stage4_config" not in job.config["runtime_kwargs"]
    assert job.config["expected_initial_images"] == 3
    assert not (job_dir / "config_snapshots/openai-gpt4o-mini-judge.yaml").exists()
    config = yaml.safe_load((job_dir / "config_snapshots/qwen7b-mainline.yaml").read_text())
    assert config["lmm"]["base_url"] == options.qwen_endpoint
    row = {**job.rows["/m/missing"], "status": "generated"}
    job.checkpoint(row)
    assert (job_dir / "checkpoints/m_missing.json").is_file()
    assert runner.batch.Job(job_dir).rows["/m/missing"]["status"] == "generated"
    assert before == {str(p): runner.batch.sha256(p) for p in dataset.rglob("*") if p.is_file()}


def test_fb15_scope_disagreement_rejected_before_job_creation(tmp_path, monkeypatch):
    root, dataset = project(tmp_path, monkeypatch)
    (dataset / "image_alignment/entity2images.json").write_text(json.dumps({"/m/missing": ["new.jpg"],
                                                                           "/m/present": ["original.jpg"]}))
    options = Namespace(dataset_dir=str(dataset), expected_entities=1, job_dir=root / "outputs/job")
    with pytest.raises(ValueError, match="coverage"):
        runner.prepare(options)
    assert not options.job_dir.exists()
