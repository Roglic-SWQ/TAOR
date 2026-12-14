"""Replay Stage 1 image extraction independently of frozen completion jobs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from mmkgc.adapters.qwen import load_qwen_config
from mmkgc.data import MKGWDataStore
from mmkgc.defaults import load_runtime_environment
from mmkgc.io.writer import _stage_artifact
from mmkgc.stages.coarse import coarse_relation_filtering
from mmkgc.text_completion.adapters import TextCompletionKnowledgePlanner

DEFAULT_IDS = (1635, 2089, 2101, 2137, 2484, 2541, 2543, 2620, 1509, 1870, 1811)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--entity-id', type=int, action='append')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    load_runtime_environment(PROJECT)
    config = load_qwen_config(PROJECT/'configs/qwen7b-stage1.yaml')
    # Fail before writing any replay artifacts if the local endpoint is unreachable.
    with urlopen(config.base_url.rstrip('/') + '/models', timeout=5) as reply:
        json.load(reply)
    spec = importlib.util.spec_from_file_location('completion_recovery_runner', PROJECT/'scripts/complete_mkgy_missing_texts.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    dataset = PROJECT/'datasets/MKG-Y'
    ids = args.entity_id or DEFAULT_IDS
    rows = {row['entity_id']: row for row in runner.missing_text_manifest(dataset)}
    store = MKGWDataStore(dataset, graph_split='train')
    records = [(runner.source_record(store, rows[key]), key) for key in ids]
    args.output.mkdir(parents=True, exist_ok=True)

    def check(item):
        (record, bad), key = item
        client = TextCompletionKnowledgePlanner(config, dataset_root=dataset, knowledge_stage_timeout_seconds=180)
        destination = args.output/str(key)
        started = time.perf_counter()
        result = {'entity_id': key, 'entity_key': record.entity_key, 'invalid_images': bad}
        try:
            knowledge = client.build_knowledge(record, 'text', coarse_relation_filtering(record, 'text', catalogue_only=True))
            save(destination/'knowledge.json', _stage_artifact('knowledge_modeling', knowledge))
            facts = knowledge['relation_facts']
            audit = knowledge.get('image_fact_audit', {})
            result.update(status='completed', fact_count=len(facts),
                graph_fact_count=sum('graph' in fact['source_modalities'] for fact in facts),
                image_fact_count=sum('image' in fact['source_modalities'] for fact in facts),
                image_coverage=audit.get('coverage'), image_audit_status=audit.get('status'),
                image_observations=[{k: fact[k] for k in ('fact_id', 'claim', 'image_observation', 'observation_scope')
                                     if k in fact} for fact in facts if 'image' in fact['source_modalities']])
        except Exception as exc:
            result.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        finally:
            save(destination/'model_calls.json', client.calls)
        result.update(elapsed_seconds=round(time.perf_counter()-started, 2),
            requests=sum(len(call.get('network_attempts', [])) for call in client.calls),
            repair_requests=sum(call.get('contract_repair_retries', 0) for call in client.calls),
            failed_calls=sum(call.get('status') == 'failed' for call in client.calls))
        save(destination/'result.json', result)
        print(json.dumps({key: result[key] for key in ('entity_id', 'entity_key', 'status', 'elapsed_seconds', 'requests')},
                         ensure_ascii=False), flush=True)
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(check, item) for item in records]):
            results.append(future.result())
            save(args.output/'summary.json', sorted(results, key=lambda item: ids.index(item['entity_id'])))


if __name__ == '__main__':
    main()
