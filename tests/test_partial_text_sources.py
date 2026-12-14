"""Existing short text may ground enhancement only when explicitly marked partial."""
from dataclasses import replace

from mmkgc.data.contracts import EntityRecord
from mmkgc.stages.sources import public_sources
from mmkgc.stages.triples import build_triple_prompt


def record(status):
    return EntityRecord(1, "E", "Example", "short description", [],
        {"text": "short description", "image": None}, {"text": None, "image": None},
        {"text": {"status": status}})


def test_partial_short_description_is_source_for_text_enhancement():
    context, catalog = public_sources(record("partial_missing"), "text")
    assert context["text"] == "short description"
    assert catalog == [{"evidence_id": "existing:text", "source": "existing_modality",
                        "modality": "text", "content": "short description"}]


def test_complete_or_masked_target_text_stays_excluded():
    for status in ("available", "masked_for_eval", "real_missing"):
        context, catalog = public_sources(record(status), "text")
        assert "text" not in context and not catalog
    empty = replace(record("partial_missing"), existing_modalities={"text": None})
    assert public_sources(empty, "text")[1] == []


def test_no_sources_prompt_requires_empty_extraction_but_keeps_graph_profile_evidence():
    inputs = {"entity": {"label": "Example", "entity_key": "E"}, "fact_candidates": [],
              "evidence_catalog": [], "existing_modalities": {}, "schema": "grounded_triples_v2"}
    prompt = build_triple_prompt(inputs)
    assert "NO EXISTING-MODALITY SOURCES ARE AVAILABLE" in prompt
    assert "exactly []" in prompt


def test_identical_text_is_retried_then_reported_as_a_shortfall():
    from mmkgc.pipeline import MMKGCPipeline, PreparedEntity
    from test_shared_fact_selection import selected, Text, target
    knowledge, selection, reasoning = selected("text")
    generator = Text()
    pipeline = MMKGCPipeline(candidate_budget=3, text_generator=generator, skip_stage4=True)
    result = pipeline.finish(PreparedEntity(target(), "text", {}, knowledge, selection, reasoning, []))
    candidates = result["relation_alternation_generation"]["relation_alternation_generation"]["text_candidates"]
    assert [c["candidate_id"] for c in candidates] == ["text_001"]
    assert len(generator.calls) == 7
    assert generator.calls[-1]["presentation_context"]["previous_candidates"] == []
    assert generator.calls[-1]["presentation_context"]["rewrite_feedback"]["rejected_texts"]
    search = result["relation_alternation_generation"]["relation_alternation_generation"]["text_presentation_search"]
    assert search["status"] == "diversity_shortfall" and search["shortfall"] == 2


