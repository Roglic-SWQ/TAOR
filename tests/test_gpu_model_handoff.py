from types import SimpleNamespace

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


def test_image_pipeline_yields_sdxl_gpu_before_reranking_and_releases_reranker_after(monkeypatch):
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
    )
    pipeline._validate_mainline_components = lambda _mode: None
    monkeypatch.setattr(pipeline_module, "coarse_relation_filtering", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(pipeline_module, "knowledge_modeling", lambda *_args, **_kwargs: {
        "schema_version": next(iter(pipeline_module.TRIPLE_SCHEMAS)), "relation_facts": [],
        "evidence_catalog": [],
    })
    monkeypatch.setattr("mmkgc.adapters.entity_identity.require_identity_grounding", lambda *_args: None)
    monkeypatch.setattr(pipeline_module, "rerank_knowledge_relevance", lambda *args, **kwargs: (
        events.append("rerank") or args[0]))
    monkeypatch.setattr(pipeline_module, "compile_plan_context", lambda _knowledge, selection, _mode:
                        (selection, {}))

    record = EntityRecord(1, "Q1", "Target", "private", [], {"text": "description"}, {})
    pipeline.prepare(record, "image")

    assert events == ["sdxl_offload", "rerank", "reranker_offload"]
