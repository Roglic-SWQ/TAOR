from types import SimpleNamespace
import pytest

from mmkgc.adapters.evidence_reranker import Qwen3EvidenceReranker
from mmkgc.data import EntityRecord
from mmkgc.pipeline import MMKGCPipeline
import mmkgc.pipeline as pipeline_module


class FakeModel:
    def __init__(self):
        self.devices = []

    def to(self, device):
        self.devices.append(device)
        return self


def test_gpu_reranker_weights_can_be_released_between_pipeline_stages():
    reranker = object.__new__(Qwen3EvidenceReranker)
    reranker.device = "cuda:0"
    reranker._model = FakeModel()

    reranker.offload_to_cpu()

    assert reranker._model.devices == ["cpu"]


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("oom", [False, True])
def test_image_pipeline_residency_and_cuda_oom_handoff(monkeypatch, resident, oom):
    events = []

    class Component:
        calls = []
        def offload_to_cpu(self):
            events.append(self.event)

    image = Component()
    image.event = "sdxl_offload"
    reranker = Component()
    reranker.event = "reranker_offload"
    planner = SimpleNamespace(calls=[], plan=lambda *_args: {"selection": "shared"})
    component = SimpleNamespace(calls=[], knowledge_schema=next(iter(pipeline_module.TRIPLE_SCHEMAS)))
    pipeline = MMKGCPipeline(
        text_generator=object(), image_prompt_generator=object(), image_generator=image,
        semantic_planner=component, knowledge_planner=component, evidence_reranker=reranker,
        relation_planner=planner, skip_stage4=True,
        keep_image_models_on_gpu=resident,
    )
    pipeline._validate_mainline_components = lambda _mode: None
    monkeypatch.setattr(pipeline_module, "coarse_relation_filtering", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(pipeline_module, "knowledge_modeling", lambda *_args, **_kwargs: {
        "schema_version": next(iter(pipeline_module.TRIPLE_SCHEMAS)), "relation_facts": [],
        "evidence_catalog": [],
    })
    monkeypatch.setattr("mmkgc.adapters.entity_identity.require_identity_grounding", lambda *_args: None)
    attempts = []
    def rank(*args, **kwargs):
        events.append("rerank")
        attempts.append(1)
        if oom and len(attempts) == 1:
            import torch
            raise torch.cuda.OutOfMemoryError("test CUDA memory exhaustion")
        return args[0]
    monkeypatch.setattr(pipeline_module, "rerank_knowledge_relevance", rank)
    monkeypatch.setattr(pipeline_module, "compile_plan_context", lambda _knowledge, selection, _mode:
                        (selection, {}))

    record = EntityRecord(1, "Q1", "Target", "private", [], {"text": "description"}, {})
    if oom and not resident:
        import torch
        with pytest.raises(torch.cuda.OutOfMemoryError):
            pipeline.prepare(record, "image")
    else:
        pipeline.prepare(record, "image")
    if resident and not oom:
        assert events == ["rerank"]
        pipeline.prepare(record, "image")
        assert events == ["rerank", "rerank"]
    elif resident and oom:
        assert events == ["rerank", "sdxl_offload", "rerank", "reranker_offload"]
        assert not pipeline.keep_image_models_on_gpu
    else:
        assert events == ["sdxl_offload", "rerank", "reranker_offload"]


def test_sdxl_oom_releases_resident_reranker_only_once():
    events = []
    generator = SimpleNamespace(set_cuda_oom_recovery=lambda callback: events.append(callback))
    pipeline = MMKGCPipeline(image_generator=generator,
        evidence_reranker=SimpleNamespace(offload_to_cpu=lambda: events.append("released")),
        skip_stage4=True, keep_image_models_on_gpu=True)
    recover = events[0]
    assert recover() is True
    assert not pipeline.keep_image_models_on_gpu
    assert recover() is False
    assert events[1:] == ["released"]
