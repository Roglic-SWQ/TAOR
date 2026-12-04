"""Check text-completion scope, frozen jobs and shell launch without models."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'scripts/complete_mkgy_missing_texts.py'
LAUNCHER = ROOT / 'scripts/run_mkgy_text_completion.sh'
spec = importlib.util.spec_from_file_location('mkgy_text_completion', BACKEND)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / 'project with spaces'
    data = root / 'datasets/MKG-Y'
    data.mkdir(parents=True)
    (data / 'entity2id.txt').write_text('Empty 0\nPlaceholder 1\nAvailable 2\n')
    (data / 'relation2id.txt').write_text('relatedTo 0\n')
    (data / 'train.txt').write_text('Empty relatedTo Available\n')
    (data / 'test.txt').write_text('Placeholder relatedTo Available\n')
    (data / 'entity_info.json').write_text(json.dumps({
        'Empty': {'label': 'Empty', 'description': ''},
        'Placeholder': {'label': 'Placeholder', 'description': 'Wikimedia disambiguation page'},
        'Available': {'label': 'Available', 'description': 'A museum'},
    }))
    (root / 'configs').mkdir()
    for name in ('qwen7b-mainline.yaml', 'qwen7b-stage1.yaml', 'qwen7b-stage2.yaml',
                 'openai-gpt4o-mini-judge.yaml', 'stage4-model-fusion-gpu1-visible.yaml'):
        shutil.copyfile(ROOT / 'configs' / name, root / 'configs' / name)
    (root / 'mmkgc').mkdir()
    (root / 'mmkgc/__init__.py').write_text('# frozen implementation\n')
    (root / 'scripts').mkdir()
    shutil.copyfile(BACKEND, root / 'scripts' / BACKEND.name)
    shutil.copyfile(LAUNCHER, root / 'scripts' / LAUNCHER.name)
    return root


def test_missing_scope_uses_all_entities_without_requiring_an_abstract_file(project):
    rows = job.missing_text_manifest(project / 'datasets/MKG-Y')
    assert [row['entity_key'] for row in rows] == ['Empty', 'Placeholder']
    assert rows[1]['original_short_description'] == 'Wikimedia disambiguation page'
    assert rows[1]['short_description'] == ''
    assert [row['reason'] for row in rows] == ['empty_description', 'disambiguation_placeholder']
    assert len(job.missing_text_manifest(project / 'datasets/MKG-Y', text_policy='empty_description')) == 1
    assert [row['entity_key'] for row in job.missing_text_manifest(project / 'datasets/MKG-Y', scope='test')] == ['Placeholder']


def test_available_abstract_is_not_regenerated(project):
    (project / 'datasets/MKG-Y/entity_texts.tsv').write_text(
        'entity_key\tabstract_status\tabstract\nPlaceholder\tfound\tAn existing grounded description.\n')
    rows = job.missing_text_manifest(project / 'datasets/MKG-Y')
    assert [row['entity_key'] for row in rows] == ['Empty']


def test_preparation_freezes_two_metric_profile_and_checks_source_changes(project):
    root = project / 'outputs/text job'
    job.prepare(project, root, 3)
    config, rows = job.check_job(root)
    assert config['scope'] == 'all' and len(rows) == 2
    assert config['expected_initial_texts'] == 6
    assert config['missing_reason_counts'] == {'empty_description': 1, 'disambiguation_placeholder': 1}
    profile = yaml.safe_load((root / 'config_snapshots/stage4.yaml').read_text())
    assert profile['sentence_bert']['enabled'] is True
    for name in ('bertscore', 'clip', 'blip_itm'):
        assert profile[name]['enabled'] is False and profile[name]['required'] is False
    assert Path(profile['gpt4omini_judge']['model_config']).is_relative_to(root)
    assert profile['gpt4omini_judge']['max_concurrency'] == 3
    assert config['max_inflight_entities'] == 2
    assert config['max_judge_requests'] == 3
    assert (root / 'config_snapshots/completion_runner.py').is_file()
    assert (root / 'code_snapshot/mmkgc/__init__.py').is_file()
    (project / 'datasets/MKG-Y/entity_texts.tsv').write_text('new data')
    with pytest.raises(ValueError, match='input was added'):
        job.check_job(root)


def test_job_lock_rejects_another_worker(project):
    root = project / 'outputs/text job'
    job.prepare(project, root, 3)
    with (root / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='任务已在运行'):
            job.check_job(root)


@pytest.mark.parametrize('scoring', ['completed', 'partial'])
def test_new_job_skips_only_previous_successes_and_uses_current_code(project, scoring):
    previous = project / 'outputs/previous'
    job.prepare(project, previous, 3)
    (previous / 'entity_status.json').write_text(json.dumps({
        'Empty': {'status': 'completed', 'best_text_candidate_id': 'text_002',
                  'scoring_status': scoring, 'ranking_status': 'degraded' if scoring == 'partial' else 'completed'},
        'Placeholder': {'status': 'failed', 'best_text_candidate_id': 'text_001', 'scoring_status': 'failed'},
    }))
    (project / 'mmkgc/__init__.py').write_text('# current implementation\n')
    root = project / 'outputs/current'
    job.prepare(project, root, 3, skip_completed_from=previous)
    config, manifest = job.check_job(root)
    assert [r['entity_key'] for r in manifest] == ['Placeholder']
    assert config['original_expected_entities'] == 2 and config['skipped_completed_entities'] == 1
    assert config['expected_entities'] == 1 and config['expected_initial_texts'] == 3
    assert (root / 'code_snapshot/mmkgc/__init__.py').read_text() == '# current implementation\n'
    assert (previous / 'code_snapshot/mmkgc/__init__.py').read_text() == '# frozen implementation\n'
    skipped = json.loads((root / 'skipped_completed_entities.json').read_text())
    assert skipped['entities'][0]['entity_key'] == 'Empty'
    assert skipped['entities'][0]['scoring_status'] == scoring


def test_skip_does_not_treat_an_unselected_or_failed_score_as_success(project):
    previous = project / 'outputs/previous'
    job.prepare(project, previous, 3)
    (previous / 'entity_status.json').write_text(json.dumps({
        'Empty': {'status': 'completed', 'scoring_status': 'completed', 'ranking_status': 'completed'},
        'Placeholder': {'status': 'completed', 'best_text_candidate_id': 'text_001',
                        'scoring_status': 'failed', 'ranking_status': 'evaluation_failed'},
    }))
    root = project / 'outputs/current'
    job.prepare(project, root, 3, skip_completed_from=previous)
    assert len(job.check_job(root)[1]) == 2


def test_skip_source_requires_matching_budget_and_stopped_worker(project):
    previous = project / 'outputs/previous'
    job.prepare(project, previous, 3)
    (previous / 'entity_status.json').write_text('{}')
    with pytest.raises(ValueError, match='same candidate budget'):
        job.prepare(project, project / 'outputs/current', 4, skip_completed_from=previous)
    with (previous / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='任务已在运行'):
            job.prepare(project, project / 'outputs/current', 3, skip_completed_from=previous)


def test_skip_accumulates_successes_from_the_complete_source_chain(project):
    first = project / 'outputs/first'
    second = project / 'outputs/second'
    job.prepare(project, first, 3)
    success = {'status': 'completed', 'best_text_candidate_id': 'text_001',
               'scoring_status': 'completed', 'ranking_status': 'completed'}
    (first / 'entity_status.json').write_text(json.dumps({'Empty': success}))
    job.prepare(project, second, 3, skip_completed_from=first)
    (second / 'entity_status.json').write_text(json.dumps({'Placeholder': {
        **success, 'scoring_status': 'partial', 'ranking_status': 'degraded'}}))
    remaining, report = job.exclude_completed(job.missing_text_manifest(project / 'datasets/MKG-Y'),
                                              second, project / 'datasets/MKG-Y', 3)
    assert remaining == [] and report['skipped_count'] == 2
    by_key = {row['entity_key']: row for row in report['entities']}
    assert by_key['Empty']['source_job'] == str(first)
    assert by_key['Placeholder']['source_job'] == str(second)
    assert len(report['source_jobs']) == 2


def test_skip_checks_ancestor_locks_and_rejects_a_cycle(project):
    first = project / 'outputs/first'
    second = project / 'outputs/second'
    job.prepare(project, first, 3)
    (first / 'entity_status.json').write_text('{}')
    job.prepare(project, second, 3, skip_completed_from=first)
    (second / 'entity_status.json').write_text('{}')
    with (first / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='任务已在运行'):
            job.exclude_completed([], second, project / 'datasets/MKG-Y', 3)
    config = json.loads((first / 'job_config.json').read_text())
    config['skip_completed_from'] = str(second)
    (first / 'job_config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='cycle'):
        job.exclude_completed([], second, project / 'datasets/MKG-Y', 3)


def test_placeholder_is_removed_from_source_evidence(project):
    from mmkgc.data import MKGWDataStore
    rows = job.missing_text_manifest(project / 'datasets/MKG-Y')
    record, invalid = job.source_record(MKGWDataStore(project / 'datasets/MKG-Y'), rows[1])
    assert record.description == ''
    assert record.existing_modalities['text'] is None
    assert record.ground_truth_modalities['text'] is None
    assert record.modality_completion_policy['text']['status'] == 'real_missing'
    assert invalid == []


def test_prepare_only_launches_no_worker_and_resume_retains_scope(project):
    root = project / 'outputs/text job'
    launcher = project / 'scripts' / LAUNCHER.name
    env = {**os.environ, 'MMKGC_PYTHON': sys.executable, 'JOB_DIR': str(root), 'CANDIDATE_BUDGET': '3'}
    result = subprocess.run(['bash', str(launcher), '--prepare-only'], cwd=project,
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads((root / 'job_config.json').read_text())['expected_entities'] == 2
    assert not (root / 'launch.json').exists()
    env['CANDIDATE_BUDGET'] = '9'
    result = subprocess.run(['bash', str(launcher), '--resume', str(root), '--prepare-only'], cwd=project,
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads((root / 'job_config.json').read_text())['candidate_budget'] == 3


def test_unhealthy_service_cannot_launch_a_worker(project):
    root = project / 'outputs/text job'
    job.prepare(project, root, 3)
    (root / 'config_snapshots/completion_runner.py').write_text('''
import sys
if '--check-services' in sys.argv:
    raise SystemExit(7)
if '--worker' in sys.argv or '--launch' in sys.argv:
    raise SystemExit('Worker must not run')
''')
    result = subprocess.run(['bash', str(project / 'scripts' / LAUNCHER.name), '--resume', str(root)],
        env={**os.environ, 'MMKGC_PYTHON': sys.executable}, capture_output=True, text=True, timeout=10)
    assert result.returncode == 7
    assert not (root / 'launch.json').exists()


def test_detached_worker_uses_frozen_runner_and_gpu(project, monkeypatch):
    root = project / 'outputs/text job'
    job.prepare(project, root, 3)
    (root / 'config_snapshots/completion_runner.py').write_text('''
import json,os,sys
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--job-dir')+1])
(root/'started.json').write_text(json.dumps({'argv':sys.argv,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')}))
''')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    job.launch(root)
    deadline = time.monotonic() + 3
    while not (root / 'started.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    started = json.loads((root / 'started.json').read_text())
    assert started['gpu'] == '1' and '--worker' in started['argv']
    assert str(root / 'config_snapshots/completion_runner.py') == started['argv'][0]
    assert json.loads((root / 'launch.json').read_text())['pid'] > 0


@pytest.mark.parametrize('name', ['run_qwen7b.sh', 'run_mkgy_text_completion.sh'])
def test_help_is_available_without_conda_or_models(name):
    result = subprocess.run(['bash', str(ROOT / 'scripts' / name), '--help'],
        capture_output=True, text=True, env={**os.environ, 'MMKGC_PYTHON': '/absent/python'})
    assert result.returncode == 0 and 'kb' in result.stdout
