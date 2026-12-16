"""Check pending-only partition coverage, frozen subsets and portable launchers."""
from collections import Counter
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from test_mkgw_image_generation import PROJECT, project, runner, shell_fixture


spec = importlib.util.spec_from_file_location("split_mkgw_pending", PROJECT / "scripts/split_mkgw_pending_images.py")
splitter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(splitter)


def test_subset_is_frozen_and_another_partition_cannot_resume_it(project):
    root, _, options = project
    source = root / "selected.json"
    source.write_text(json.dumps([{"entity_key": "Q2", "entity_id": 1}]))
    options.entity_manifest = source
    options.expected_entities = 1
    job = runner.check(runner.prepare(options), entity_manifest=source, expected_entities=1)
    assert [row["entity_key"] for row in job.manifest] == ["Q2"]
    assert job.config["scope"] == "selected_original_missing_images"
    assert job.config["target_entity_keys"] == ["Q2"]
    assert job.config["original_missing_entity_count"] == 2
    assert job.config["expected_initial_images"] == 3
    frozen = Path(job.config["source_entity_manifest"])
    assert frozen.read_bytes() == source.read_bytes()
    source.write_text(json.dumps([{"entity_key": "Q1", "entity_id": 0}]))
    runner.check(job.root)
    with pytest.raises(ValueError, match="manifest differs"):
        runner.check(job.root, entity_manifest=source)
    with pytest.raises(ValueError, match="entity count"):
        runner.check(job.root, expected_entities=2)


@pytest.mark.parametrize("selected", [[], {}, [None],
    [{"entity_key": "Q1", "entity_id": 0}, {"entity_key": "Q1", "entity_id": 0}],
    [{"entity_key": "Q3", "entity_id": 2}], [{"entity_key": "Q2", "entity_id": 0}],
    [{"entity_key": "Q2", "entity_id": True}], [{"entity_key": "Q2", "entity_id": "1"}],
])
def test_bad_subset_rejected_before_creating_job(project, selected):
    root, _, options = project
    options.entity_manifest = root / "selected.json"
    options.entity_manifest.write_text(json.dumps(selected))
    options.expected_entities = None
    with pytest.raises(ValueError):
        runner.prepare(options)
    assert not options.job_dir.exists()


@pytest.fixture
def stopped_job(tmp_path):
    root = tmp_path / "old job"
    (root / "checkpoints").mkdir(parents=True)
    (root / "worker.lock").touch()
    manifest = [{"entity_key": f"Q{i}", "entity_id": i, "label": f"Entity {i}"} for i in range(1, 8)]
    counts = Counter()
    for row in manifest:
        status = {2: "generated", 3: "failed", 4: "interrupted"}.get(row["entity_id"], "pending")
        counts[status] += 1
        if status != "pending":
            (root / "checkpoints" / (row["entity_key"] + ".json")).write_text(json.dumps({**row, "status": status}))
    (root / "entity_manifest.json").write_text(json.dumps(manifest))
    (root / "progress.json").write_text(json.dumps({"status": "interrupted", "counts": dict(counts)}))
    return root, tmp_path / "partitions"


def test_only_pending_entities_exported_once_without_changing_old_job(stopped_job):
    root, destination = stopped_job
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    summary = splitter.split_pending(root, destination, first_size=2, expected_pending=4)
    parts = [json.loads((destination / row["manifest"]).read_text()) for row in summary["parts"]]
    assert [[row["entity_key"] for row in rows] for rows in parts] == [["Q1", "Q5"], ["Q6", "Q7"]]
    assert summary["pending_count"] == 4 and summary["excluded_count"] == 3
    assert all(splitter.digest(destination / row["manifest"]) == row["sha256"] for row in summary["parts"])
    assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        splitter.split_pending(root, destination, first_size=2, expected_pending=4)


@pytest.mark.parametrize("problem", ["counts", "expected", "size", "running", "identity", "duplicate"])
def test_inconsistent_or_wrong_pending_snapshot_is_rejected(stopped_job, problem):
    root, destination = stopped_job
    options = {"first_size": 2, "expected_pending": 4}
    progress = json.loads((root / "progress.json").read_text())
    if problem == "counts":
        progress["counts"]["pending"] = 5
    elif problem == "running":
        progress["status"] = "running"
    elif problem == "expected":
        options["expected_pending"] = 5
    elif problem == "size":
        options["first_size"] = 4
    elif problem == "identity":
        (root / "checkpoints/Q2.json").write_text(json.dumps({"entity_key": "Q8", "entity_id": 2, "status": "generated"}))
    elif problem == "duplicate":
        manifest = json.loads((root / "entity_manifest.json").read_text())
        manifest.append(manifest[0])
        (root / "entity_manifest.json").write_text(json.dumps(manifest))
    (root / "progress.json").write_text(json.dumps(progress))
    with pytest.raises(ValueError):
        splitter.split_pending(root, destination, **options)
    assert not destination.exists()


def test_live_worker_lock_prevents_export(stopped_job):
    root, destination = stopped_job
    with (root / "worker.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="worker is running"):
            splitter.split_pending(root, destination, 2, 4)
    assert not destination.exists()


@pytest.mark.parametrize("part,count", [(1, 3000), (2, 2553)])
def test_partition_launchers_prepare_offline_and_resume_same_job(shell_fixture, part, count):
    launcher, job, journal, env = shell_fixture
    name = f"run_mkgw_images_part{part}_{count}.sh"
    wrapper = launcher.with_name(name)
    shutil.copyfile(PROJECT / "scripts" / name, wrapper)
    manifest = launcher.parent.parent / "configs/mkgw-pending-20261216" / f"part{part}-{count}.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("[]")
    result = subprocess.run(["bash", str(wrapper), "--prepare-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(calls) == 2
    for call in calls:
        args = call["args"]
        assert args[args.index("--entity-manifest") + 1] == str(manifest)
        assert args[args.index("--expected-entities") + 1] == str(count)
        assert "--check-services" not in args and "--worker" not in args
    journal.write_text("")
    result = subprocess.run(["bash", str(wrapper), "--prepare-only"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(calls) == 1 and "--check" in calls[0]["args"]
    assert "--job-dir" not in calls[0]["args"]
    assert calls[0]["gpu"] == "1"


@pytest.fixture
def service_probe(shell_fixture, tmp_path):
    launcher, job, journal, env = shell_fixture
    interpreter = Path(env["MMKGC_PYTHON"])
    code = interpreter.read_text()
    code = code.replace("if '--job-dir' in args:", """if '-c' in args:
    print('http://127.0.0.1:12456/v1' if 'qwen_endpoint' in args[args.index('-c') + 1] else '12456')
    raise SystemExit(0)
if '--job-dir' in args:""")
    interpreter.write_text(code)
    fakebin = tmp_path / "fake bin"
    fakebin.mkdir()
    curl = fakebin / "curl"
    curl.write_text('#!/usr/bin/env bash\ntest -f "$READY_FILE"\n')
    curl.chmod(0o755)
    qwen = launcher.with_name("run_qwen7b.sh")
    qwen.write_text('#!/usr/bin/env bash\nprintf "%s %s" "$QWEN_GPU" "$QWEN_PORT" >"$SERVICE_RECORD"\ntouch "$READY_FILE"\n')
    env.update(PATH=str(fakebin) + os.pathsep + env["PATH"], READY_FILE=str(tmp_path / "ready"),
               SERVICE_RECORD=str(tmp_path / "service.txt"), QWEN_STARTUP_TIMEOUT_SECONDS="10")
    return launcher, job, journal, env, qwen


def test_auto_start_routes_qwen_to_gpu0_and_worker_to_gpu1(service_probe):
    launcher, _, journal, env, _ = service_probe
    result = subprocess.run(["bash", str(launcher), "--start-qwen"], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(env["SERVICE_RECORD"]).read_text() == "0 12456"
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    workers = [call for call in calls if "--worker" in call["args"]]
    assert len(workers) == 1 and workers[0]["gpu"] == "1"


def test_ready_service_is_reused(service_probe):
    launcher, _, _, env, qwen = service_probe
    Path(env["READY_FILE"]).touch()
    qwen.write_text("#!/usr/bin/env bash\nexit 42\n")
    result = subprocess.run(["bash", str(launcher), "--start-qwen"], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert not Path(env["SERVICE_RECORD"]).exists()


def test_failed_service_start_does_not_launch_worker(service_probe):
    launcher, _, journal, env, qwen = service_probe
    qwen.write_text("#!/usr/bin/env bash\nexit 42\n")
    result = subprocess.run(["bash", str(launcher), "--start-qwen"], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert not any("--worker" in call["args"] for call in calls)
