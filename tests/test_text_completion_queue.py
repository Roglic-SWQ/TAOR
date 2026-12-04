"""Local work/writes stay on one thread, with durable candidates before Judge."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from mmkgc.io import RunWriter
from mmkgc.pipeline import MMKGCPipeline, PreparedEntity
from mmkgc.text_completion.cache import ValidatedTextCache
from mmkgc.text_completion.runtime import run_text_queue, CachedTextJudge
from mmkgc.ranking.contracts import GateResult, ScoreResult
from mmkgc.ranking.scorers.gpt4omini_judge import TextJudgeResult
from test_mkgy_text_completion import job, project
from test_shared_fact_selection import selected, target


def test_queue_prefetches_one_entity_once_per_judge_wait_and_keeps_every_callback_on_caller():
    caller = threading.get_ident()
    events = []
    engine = SimpleNamespace(judge_wait_callback=None)
    remote_started = threading.Event()
    next_generated = threading.Event()
    def generate(row):
        assert threading.get_ident() == caller
        if row == 2:
            assert remote_started.wait(2)
        events.append(('generate', row))
        if row == 2:
            next_generated.set()
        return {'row': row}
    def score(entry):
        assert threading.get_ident() == caller
        key = entry['row']
        events.append(('score', key))
        if key == 1:
            def judge():
                remote_started.set()
                assert next_generated.wait(2)
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(judge)
                assert remote_started.wait(2)
                engine.judge_wait_callback()
                engine.judge_wait_callback()
                future.result(timeout=3)
        return key
    def persist(entry, result):
        assert threading.get_ident() == caller
        events.append(('persist', result))
    stats = run_text_queue([1, 2, 3], engine, generate, score, persist,
                           lambda *args: pytest.fail('unexpected failure'))
    assert stats['peak_inflight_entities'] == 2
    assert events.index(('generate', 2)) < events.index(('persist', 1))
    assert events.index(('persist', 1)) < events.index(('generate', 3))
    assert engine.judge_wait_callback is None


@pytest.mark.parametrize('phase', ['generation', 'scoring'])
def test_failure_keeps_other_entities_and_restores_callback(phase):
    original = lambda: None
    engine = SimpleNamespace(judge_wait_callback=original)
    failures, saved = [], []
    def generate(row):
        if row == 2 and phase == 'generation':
            raise ValueError('bad sources')
        return {'row': row}
    def score(entry):
        engine.judge_wait_callback()
        if entry['row'] == 2 and phase == 'scoring':
            raise TimeoutError('judge offline')
        return entry['row']
    run_text_queue([1, 2, 3], engine, generate, score, lambda entry, value: saved.append(value),
        lambda row, exc, where: failures.append((row, where)))
    assert failures == [(2, phase)] and saved == [1, 3]
    assert engine.judge_wait_callback is original


def test_keyboard_interrupt_restores_callback_and_never_starts_third_entity():
    engine = SimpleNamespace(judge_wait_callback=None)
    generated = []
    def generate(row):
        generated.append(row)
        return {'row': row}
    def score(entry):
        engine.judge_wait_callback()
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        run_text_queue([1, 2, 3], engine, generate, score, lambda *args: None, lambda *args: None)
    assert generated == [1, 2] and engine.judge_wait_callback is None


def test_real_text_engine_limits_judge_to_three_and_generates_next_entity_during_wait(tmp_path):
    from mmkgc.ranking.engine import ModelFusionRankingEngine
    from mmkgc.ranking.profiles import Stage4Profile, LocalScorerConfig, GPT4OMiniJudgeConfig
    from mmkgc.ranking.context import build_ranking_context
    disabled = LocalScorerConfig(False, False, None, None)
    enabled = LocalScorerConfig(True, True, tmp_path, 'cpu')
    profile = Stage4Profile('text-queue-test', enabled, disabled, disabled, disabled,
        GPT4OMiniJudgeConfig(True, tmp_path / 'judge.yaml', 2, max_concurrency=3))
    lock = threading.Lock()
    gate = threading.Barrier(3)
    generated_next = threading.Event()
    counts = {'active': 0, 'peak': 0}
    class Judge:
        model_name = 'test'
        def judge_text(self, context, candidate):
            assert threading.current_thread() is not threading.main_thread()
            with lock:
                counts['active'] += 1
                counts['peak'] = max(counts['peak'], counts['active'])
            try:
                gate.wait(3)
                assert generated_next.wait(3)
                return TextJudgeResult(ScoreResult(90, .9, 'scored', 'test'), GateResult('pass', 'test'))
            finally:
                with lock:
                    counts['active'] -= 1
    class SBert:
        def score_candidates(self, reference, texts):
            assert threading.current_thread() is threading.main_thread()
            return [ScoreResult(.8, .8, 'scored', 'sbert') for _ in texts]
    engine = ModelFusionRankingEngine(profile=profile, scorers={'gpt4omini_judge': Judge(), 'sentence_bert': SBert()})
    candidates = [{'candidate_id': f'text_{index:03d}', 'target_modality': 'text',
        'generated_content': {'type': 'text', 'value': 'Museum has a brick facade.'}} for index in range(1, 4)]
    context = build_ranking_context('A', 'Museum', 'text', {}, {'entity_profile': {'entity_type': 'building'}}, {},
        {'relation_alternation_generation': {'text_candidates': candidates}}, {})
    def generate(row):
        assert threading.current_thread() is threading.main_thread()
        if row == 'B':
            assert counts['active'] > 0
            generated_next.set()
        return {'row': row}
    def score(entry):
        return engine.rank(context) if entry['row'] == 'A' else None
    run_text_queue(['A', 'B'], engine, generate, score, lambda *args: None,
                   lambda *args: pytest.fail('remote scoring or prefetch failed'))
    assert counts['peak'] == 3 and counts['active'] == 0


def scored_item(candidate):
    return {**candidate, 'hard_gate': {'decision': 'pass'}, 'model_scores': {'gpt4omini_judge': .9}, 'final_score': .9}


def setup_pass(project, monkeypatch, fail=False, budget=1):
    root = project / 'outputs/queue'
    job.prepare(project, root, budget)
    config, rows = job.check_job(root)
    calls, prepared_calls, rank_calls = [], [], []
    records = {row['entity_key']: replace(target(), entity_key=row['entity_key'], entity_id=row['entity_id'],
        existing_modalities={'text': None, 'image': None}, image_paths=[], ground_truth_modalities={'text': None}) for row in rows}
    monkeypatch.setattr(job, 'source_record', lambda store, row: (records[row['entity_key']], []))
    class Text:
        uses_structured_prompts = True
        def generate_with_context(self, *args, context):
            assert threading.current_thread() is threading.main_thread()
            calls.append(context['identity_context'])
            return ['Museum has a red brick facade and an arched entrance.',
                    'An arched entrance and red brick facade distinguish Museum.',
                    'For Museum, the facade is red brick; its entrance is arched.'][(len(calls) - 1) % 3]
    class Engine:
        judge_wait_callback = None
        def rank(self, context):
            key = context.entity_key
            rank_calls.append(key)
            # The generation checkpoint and inspectable text export exist
            # BEFORE even the first Judge call.
            row = next(row for row in rows if row['entity_key'] == key)
            assert (root / 'checkpoints' / (str(row['entity_id']) + '_generation.json')).is_file()
            assert (root / 'entities' / key / 'text_candidates.json').is_file()
            assert len(json.loads((root / 'entities' / key / 'text_candidates.json').read_text())) == budget
            self.judge_wait_callback()
            self.judge_wait_callback()
            if fail:
                raise TimeoutError('judge offline')
            return {'ranking_status': 'completed', 'text_ranking': {
                'best_candidate_id': 'text_001', 'ranked_candidates': [scored_item(c) for c in context.text_candidates]},
                'ranking_model_calls': []}
    pipeline = MMKGCPipeline(candidate_budget=budget, text_generator=Text(), ranking_engine=Engine())
    def prepare(record, mode):
        prepared_calls.append(record.entity_key)
        knowledge, selection, reasoning = selected('text')
        return PreparedEntity(record, mode, {}, knowledge, selection, reasoning,
            [{'stage': 'stage1_knowledge', 'response_text': record.entity_key, 'entity_key': record.entity_key}])
    monkeypatch.setattr(pipeline, 'prepare', prepare)
    return root, config, rows, pipeline, calls, prepared_calls, rank_calls, records


def test_generation_is_saved_before_score_and_retry_only_scores_with_owned_logs(project, monkeypatch):
    root, config, rows, pipeline, calls, prepared_calls, rank_calls, records = setup_pass(project, monkeypatch, fail=True)
    states = {}
    cache = ValidatedTextCache(root / 'validated_cache')
    writer = RunWriter(root / 'attempts', 'first', config)
    stats = job.run_text_pass(root, config, rows, rows, states, pipeline, None, writer, cache)
    assert stats['peak_inflight_entities'] == 2
    assert len(calls) == len(prepared_calls) == 2 and all(state['status'] == 'failed' for state in states.values())
    assert len((root / 'candidates.tsv').read_text().splitlines()) == 3
    for row in rows:
        directory = root / 'entities' / row['entity_key']
        logged = [json.loads(line) for line in (directory / 'model_calls.jsonl').read_text().splitlines()]
        assert logged[0]['entity_key'] == row['entity_key']
        assert not any(call.get('entity_key') not in {None, row['entity_key']} for call in logged)
    class Success:
        judge_wait_callback = None
        def rank(self, context):
            self.judge_wait_callback()
            return {'ranking_status': 'completed', 'text_ranking': {
                'best_candidate_id': 'text_001', 'ranked_candidates': [scored_item(c) for c in context.text_candidates]},
                'ranking_model_calls': []}
    pipeline.ranking_engine = Success()
    writer2 = RunWriter(root / 'attempts', 'second', config)
    job.run_text_pass(root, config, rows, rows, states, pipeline, None, writer2, ValidatedTextCache(root / 'validated_cache'))
    assert len(calls) == len(prepared_calls) == 2
    assert all(state['status'] == 'completed' and state['generation_checkpoint_reused'] for state in states.values())
    assert len(writer2._processed) == 2  # Generation previews do not inflate finished entity counts.
    assert len((root / 'selected_texts.tsv').read_text().splitlines()) == 3


def test_changed_source_does_not_reuse_prepared_or_generated_checkpoint(project, monkeypatch):
    root, config, rows, pipeline, calls, prepared_calls, rank_calls, records = setup_pass(project, monkeypatch)
    states = {}
    job.run_text_pass(root, config, rows, rows, states, pipeline, None,
                      RunWriter(root / 'attempts', 'first', config), ValidatedTextCache(root / 'cache'))
    row = rows[0]
    records[row['entity_key']] = replace(records[row['entity_key']], description='Changed input source')
    job.run_text_pass(root, config, [row], rows, states, pipeline, None,
                      RunWriter(root / 'attempts', 'retry', config), ValidatedTextCache(root / 'cache'))
    assert len(calls) == len(prepared_calls) == 3


def test_interrupt_during_scoring_leaves_prefetched_texts_for_resume(project, monkeypatch):
    root, config, rows, pipeline, calls, prepared_calls, rank_calls, records = setup_pass(project, monkeypatch)
    states = {}
    class Interrupt:
        judge_wait_callback = None
        def rank(self, context):
            self.judge_wait_callback()
            raise KeyboardInterrupt()
    pipeline.ranking_engine = Interrupt()
    with pytest.raises(KeyboardInterrupt):
        job.run_text_pass(root, config, rows, rows, states, pipeline, None,
            RunWriter(root / 'attempts', 'interrupted', config), ValidatedTextCache(root / 'cache'))
    assert len(calls) == 2 and all(state['status'] == 'interrupted' for state in states.values())
    assert all((root / 'checkpoints' / (str(row['entity_id']) + '_generation.json')).is_file() for row in rows)
    assert pipeline.ranking_engine.judge_wait_callback is None


def test_judge_cache_reuses_only_successful_identical_candidate_results(tmp_path, monkeypatch):
    from mmkgc.ranking.context import build_ranking_context
    knowledge, selection, reasoning = selected('text')
    context = build_ranking_context('Q0', 'Museum', 'text', {}, knowledge, reasoning,
        {'relation_alternation_generation': {'text_candidates': []}}, {})
    calls = []
    class Judge:
        model_name = 'test'
        use_rubrics = False
        def judge_text(self, context, candidate):
            calls.append(candidate['candidate_id'])
            if candidate['candidate_id'] == 'failed':
                raise TimeoutError('offline')
            return TextJudgeResult(ScoreResult(90, .9, 'scored', 'test'), GateResult('pass', 'test'), None)
    cache = ValidatedTextCache(tmp_path)
    wrapper = CachedTextJudge(Judge(), cache)
    candidate = {'candidate_id': 'text_001', 'generated_content': {'type': 'text', 'value': 'Museum.'}}
    first = wrapper.judge_text(context, candidate)
    cache.flush()
    again = CachedTextJudge(Judge(), ValidatedTextCache(tmp_path)).judge_text(context, candidate)
    assert first.score.normalized_score == again.score.normalized_score and first.gate == again.gate
    assert again.score.details['text_completion_cache_hit'] is True and calls == ['text_001']
    changed = deepcopy(candidate)
    changed['generated_content']['value'] = 'Museum has a brick facade.'
    wrapper.judge_text(context, changed)
    assert len(calls) == 2
    with pytest.raises(TimeoutError):
        wrapper.judge_text(context, {**candidate, 'candidate_id': 'failed'})
    with pytest.raises(TimeoutError):
        wrapper.judge_text(context, {**candidate, 'candidate_id': 'failed'})
    assert calls[-2:] == ['failed', 'failed']


def test_real_rubric_judgment_preserves_observation_and_scores_after_cache_restart(tmp_path):
    from test_judge_rubrics import fixture, Client
    from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
    context, candidate, payload = fixture(values=(3, 4, 4, 4))
    client = Client(payload)
    cache = ValidatedTextCache(tmp_path)
    first = CachedTextJudge(GPT4OMiniRankingJudge(client, use_rubrics=True), cache).judge_text(context, candidate)
    cache.flush()
    again = CachedTextJudge(GPT4OMiniRankingJudge(client, use_rubrics=True),
                            ValidatedTextCache(tmp_path)).judge_text(context, candidate)
    assert len(client.calls) == 1
    assert first.observation == again.observation
    assert first.score.normalized_score == again.score.normalized_score == .75
    assert first.score.details['rubric_scores'] == again.score.details['rubric_scores']
    assert first.gate == again.gate


def test_completed_reflection_text_is_saved_before_its_scoring_and_reused(tmp_path, monkeypatch):
    from mmkgc.adapters.qwen import QwenConfig
    from mmkgc.text_completion.runtime import CachedTextRepairGenerator
    from test_image_knowledge import transport
    requests = transport(monkeypatch, ['Museum has a red brick facade.'])
    context = {'regeneration_feedback': {'previous_content': 'Museum is blue.', 'repair_actions': ['fix color']},
               'source_facts': [{'fact_id': 'rf:1', 'subject': 'Museum', 'relation': 'facade', 'object': 'red brick'}]}
    config = QwenConfig('Qwen/test', 'http://localhost/v1', 'EMPTY')
    generator = CachedTextRepairGenerator(config, cache=ValidatedTextCache(tmp_path))
    first = generator.generate_with_context('Museum', 'museum', 'facade', '', [], context=context)
    call = generator.consume_last_call('A', 'text_safe_001')
    assert first and call['response_text'] == first
    resumed = CachedTextRepairGenerator(config, cache=ValidatedTextCache(tmp_path))
    again = resumed.generate_with_context('Museum', 'museum', 'facade', '', [], context=context)
    assert first == again and len(requests) == 1
    assert resumed.consume_last_call('A', 'text_safe_001')['cache_hit'] is True


@pytest.mark.parametrize('failed_count', [1, 3])
def test_partial_judge_failure_selects_only_a_scored_survivor_and_all_failed_exports_nothing(project, monkeypatch, failed_count):
    import csv
    root, config, rows, pipeline, *_ = setup_pass(project, monkeypatch, budget=3)
    class Engine:
        judge_wait_callback = None
        def rank(self, context):
            self.judge_wait_callback()
            items = [scored_item(c) for c in context.text_candidates]
            failures = []
            for item in items[-failed_count:]:
                item['model_scores'] = {}
                item['hard_gate'] = {'decision': 'reject'}
                failures.append({'scorer': 'gpt4omini_judge', 'kind': 'text', 'candidate_id': item['candidate_id'],
                                 'status': 'failed', 'details': {'error_type': 'GPT4OMiniJudgeParseError'}})
            return {'ranking_status': 'degraded' if failed_count == 1 else 'evaluation_failed',
                'evaluation_failures': failures, 'ranking_model_calls': failures,
                'text_ranking': {'best_candidate_id': 'text_001' if failed_count == 1 else None,
                                 'ranked_candidates': items}}
    pipeline.ranking_engine = Engine()
    states = {}
    job.run_text_pass(root, config, rows, rows, states, pipeline, None,
                     RunWriter(root / 'attempts', 'partial', config), ValidatedTextCache(root / 'cache'))
    for state in states.values():
        assert state['status'] == ('completed' if failed_count == 1 else 'failed')
        assert state['scoring_status'] == ('partial' if failed_count == 1 else 'failed')
        assert state['total_texts'] == 3
        assert state['scored_texts'] == state['valid_scored_texts'] == 3 - failed_count
        assert state['failed_scoring_texts'] == failed_count
    exported = list(csv.DictReader((root / 'selected_texts.tsv').open(), delimiter='\t'))
    assert len(exported) == (2 if failed_count == 1 else 0)
    assert all(row['candidate_id'] == 'text_001' and row['scoring_status'] == 'partial' for row in exported)
    candidates = list(csv.DictReader((root / 'candidates.tsv').open(), delimiter='\t'))
    assert len(candidates) == 6
    assert all(row['is_selected'] == 'False' for row in candidates if row['candidate_id'] == 'text_003')
    progress = json.loads((root / 'progress.json').read_text())
    assert progress['partial_scoring_entities'] == (2 if failed_count == 1 else 0)
    assert progress['selected_entities'] == len(exported)
    assert progress['failed_scoring_text_count'] == 2 * failed_count


def test_legacy_failed_entity_with_a_tentative_best_is_not_exported_as_selected(project):
    import csv
    root = project / 'outputs/export'
    job.prepare(project, root, 1)
    _, rows = job.check_job(root)
    directory = root / 'diagnostics'
    directory.mkdir()
    (directory / 'text_candidates.json').write_text(json.dumps([{
        'candidate_id': 'text_001', 'generated_content': {'value': 'A tentative description.'}}]))
    states = {rows[0]['entity_key']: {'status': 'failed', 'entity_dir': str(directory), 'best_text_candidate_id': 'text_001'}}
    job.export(root, rows, states, 'running')
    assert list(csv.DictReader((root / 'selected_texts.tsv').open(), delimiter='\t')) == []
    candidates = list(csv.DictReader((root / 'candidates.tsv').open(), delimiter='\t'))
    assert len(candidates) == 1 and candidates[0]['is_selected'] == 'False'


def test_sentence_bert_only_cannot_make_a_failed_judge_candidate_eligible():
    candidate = {'candidate_id': 'text_001'}
    result = {'final': {'best_text_candidate_id': 'text_001'}, 'kg_aware_candidate_consistency_ranking': {
        'ranking_status': 'completed', 'text_ranking': {'ranked_candidates': [{**candidate,
            'hard_gate': {'decision': 'pass'}, 'model_scores': {'sentence_bert': .99}}]}}}
    assert job.text_scoring_summary(result, [candidate])['scoring_status'] == 'failed'


def test_reflection_keeps_original_evaluation_failures_with_a_usable_winner():
    from mmkgc.pipeline import _merge_reflection_ranking
    failure = {'scorer': 'gpt4omini_judge', 'kind': 'text', 'candidate_id': 'text_003', 'status': 'failed'}
    original = {'evaluation_failures': [failure], 'text_ranking': {
        'ranked_candidates': [scored_item({'candidate_id': 'text_001'})]}}
    repaired = {'text_ranking': {'ranked_candidates': []}}
    merged = _merge_reflection_ranking(original, repaired)
    assert merged['ranking_status'] == 'degraded'
    assert merged['evaluation_failures'] == [failure]
    assert merged['text_ranking']['best_candidate_id'] == 'text_001'
