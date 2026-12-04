"""Stage 2 semantic review must recover useful facts without manufacturing a selection."""
from copy import deepcopy
import json
import time

import httpx
import pytest

from mmkgc.adapters.fact_selection_review import FactSelectionReviewIncomplete
from mmkgc.adapters.qwen import QwenConfig
from mmkgc.adapters.relation_planner import OpenAICompatibleRelationPlanner
from mmkgc.io.writer import _stage_artifact
from mmkgc.stages.candidate_planning import fact_selection_prompt
from mmkgc.text_completion.adapters import TextCompletionRelationPlanner
from test_candidate_fact_plan import source, target


def selection(ids=(), status="ready"):
    return {"status": status, "selected_fact_ids": list(ids)}


def reviewed(ids=(), status="ready", rejected=(), fact_ids=None):
    refs = fact_ids or list(dict.fromkeys(["rf:1", "rf:2", "rf:3", "rf:4", *ids, *rejected]))
    return {"fact_decisions": {ref: {
        "decision": "uncertain" if status == "review_incomplete" else "include" if ref in ids else "exclude",
        "reason": "The source qualification leaves this attribution unresolved." if status == "review_incomplete"
                  else "The supplied source states this relation." if ref in ids
                  else "The supplied source qualification makes this fact irrelevant to the current description.",
    } for ref in refs}}


def with_images(match="uncertain"):
    knowledge = source()
    ref = "existing:image:001:original"
    knowledge["evidence_catalog"].append({"evidence_id": ref, "source": "existing_modality",
        "modality": "image", "representation": "original_image"})
    knowledge["relation_facts"].append({"fact_id": "mf:1", "subject": "Museum",
        "relation": "image depicts: a person / wearing", "object": "a blue shirt", "direction": "out",
        "source_modalities": ["image"], "evidence_refs": [ref],
        "observation_scope": {"kind": "supplied_image", "original_image_refs": [ref], "target_match": match},
        "image_observation": {"observed_subject": "a person", "relation": "wearing", "object": "a blue shirt",
                              "evidence_refs": [ref]}})
    return knowledge


def run(monkeypatch, knowledge, responses, *, client_class=OpenAICompatibleRelationPlanner, mode="text", **options):
    client = client_class(QwenConfig("Qwen/test", "http://localhost/v1", "private-key"),
                          max_transport_retries=0, **options)
    replies = iter(responses)
    sent = []
    def complete(messages, schema):
        sent.append((deepcopy(messages), deepcopy(schema)))
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response)
    monkeypatch.setattr(client, "_complete", complete)
    result = client.plan(target(), mode, knowledge, 3)
    return result["fine_grained_relation_selection"], client, sent


def test_valid_empty_selection_is_reassessed_and_does_not_choose_the_first_fact(monkeypatch):
    knowledge = source()
    before = deepcopy(knowledge)
    result, client, sent = run(monkeypatch, knowledge, [selection(status="insufficient_evidence"), reviewed(["rf:4"])])
    assert result["selected_fact_ids"] == ["rf:4"]
    assert len(sent) == 2 and knowledge == before
    assert set(sent[0][1]["properties"]) == {"status", "selected_fact_ids"}
    assert set(sent[1][1]["properties"]) == {"fact_decisions"}
    assert result["selection_review"]["trigger"] == "empty_selection_with_sourced_facts"
    assert client.calls[-1]["selection_review_requests"] == 1
    assert client.calls[-1]["selection_review"]["original_selection"]["status"] == "insufficient_evidence"
    assert [event["request_kind"] for event in client.calls[-1]["network_attempts"]] == ["selection", "selection_review"]
    assert json.loads(client.calls[-1]["response_text"]) == selection(["rf:4"])
    assert "private-key" not in json.dumps(client.calls)
    artifact = _stage_artifact("fine_grained_relation_selection", {"fine_grained_relation_selection": result})
    assert artifact["data"]["selection_review"] == result["selection_review"]


@pytest.mark.parametrize("problem", ["no_facts", "missing_evidence", "outside_retrieval"])
def test_empty_selection_without_source_bound_retrieved_facts_needs_no_review(monkeypatch, problem):
    knowledge = source()
    if problem == "no_facts":
        knowledge["relation_facts"] = []
    elif problem == "missing_evidence":
        knowledge["evidence_catalog"] = []
    else:
        knowledge["relevance_selection"] = {"target_modality": "text", "selected_fact_ids": []}
    result, client, sent = run(monkeypatch, knowledge, [selection(status="insufficient_evidence")])
    assert result["status"] == "insufficient_evidence"
    assert len(sent) == 1 and client.calls[-1]["selection_review_requests"] == 0


def test_explained_genuine_insufficiency_is_preserved_without_a_graph_fallback(monkeypatch):
    knowledge = source()
    for fact in knowledge["relation_facts"]:
        fact["qualifiers"] = {"attribution": "unresolved source conflict"}
    refs = [fact["fact_id"] for fact in knowledge["relation_facts"]]
    result, _, sent = run(monkeypatch, knowledge, [selection(status="insufficient_evidence"),
        reviewed(status="insufficient_evidence", rejected=refs)])
    assert result["status"] == "insufficient_evidence" and result["selected_fact_ids"] == []
    assert len(sent) == 2 and len(result["selection_review"]["rejected_facts"]) == 4


def test_only_uncertain_image_observations_reconsiders_entity_relations_without_a_quota(monkeypatch):
    result, client, sent = run(monkeypatch, with_images(), [selection(["mf:1"]), reviewed(["rf:4", "mf:1"])])
    assert result["selected_fact_ids"] == ["rf:4", "mf:1"]
    assert len(sent) == 2
    assert client.calls[-1]["selection_review"]["trigger"] == "only_uncertain_image_observations"
    payload = json.loads(sent[1][0][1]["content"])
    assert payload["entity_fact_ids"] == ["rf:1", "rf:2", "rf:3", "rf:4"]
    assert "Graph facts do NOT require image confirmation" in sent[1][0][0]["content"]


def test_a_model_may_keep_image_only_selection_with_explicit_entity_fact_rejections(monkeypatch):
    refs = ["rf:1", "rf:2", "rf:3", "rf:4"]
    result, _, sent = run(monkeypatch, with_images(), [selection(["mf:1"]), reviewed(["mf:1"], rejected=refs)])
    assert result["selected_fact_ids"] == ["mf:1"] and len(sent) == 2


@pytest.mark.parametrize("ids", [[], ["mf:1"]])
def test_unresolved_empty_or_unresolved_entity_attribution_does_not_become_insufficient_evidence(monkeypatch, ids):
    response = reviewed(ids, fact_ids=["rf:1", "rf:2", "rf:3", "rf:4", "mf:1"])
    response["fact_decisions"]["rf:1"] = {"decision": "uncertain", "reason": "The source names two incompatible targets."}
    with pytest.raises(FactSelectionReviewIncomplete, match="Unresolved fact attribution"):
        run(monkeypatch, with_images(), [selection(status="insufficient_evidence"), response])


def test_uncertainty_about_an_unused_fact_does_not_discard_a_supported_entity_description(monkeypatch):
    response = reviewed(["rf:4"])
    response["fact_decisions"]["rf:1"] = {"decision": "uncertain", "reason": "The supplied type qualification conflicts with another source."}
    result, _, sent = run(monkeypatch, source(), [selection(status="insufficient_evidence"), response])
    assert result["selected_fact_ids"] == ["rf:4"] and len(sent) == 2
    assert result["selection_review"]["fact_decisions"]["rf:1"]["decision"] == "uncertain"


def test_review_over_limit_is_incomplete_and_never_truncated_to_a_top_fact(monkeypatch):
    with pytest.raises(FactSelectionReviewIncomplete, match="selection exceeds"):
        run(monkeypatch, source(), [selection(status="insufficient_evidence"), reviewed(["rf:1", "rf:4"])],
            max_selected_facts=1)


@pytest.mark.parametrize("case", ["normal", "matched_image", "no_entity_relations", "unrelated_relations", "image_target"])
def test_useful_normal_selections_do_not_receive_extra_requests(monkeypatch, case):
    knowledge = with_images("matched" if case == "matched_image" else "uncertain")
    ids = ["mf:1"]
    if case == "normal":
        ids = ["rf:4", "mf:1"]
    elif case == "no_entity_relations":
        knowledge["relation_facts"] = knowledge["relation_facts"][-1:]
    elif case == "unrelated_relations":
        for fact in knowledge["relation_facts"][:-1]:
            fact["subject"] = "Another entity"
    result, _, sent = run(monkeypatch, knowledge, [selection(ids)], mode="image" if case == "image_target" else "text")
    assert result["selected_fact_ids"] == ids and len(sent) == 1
    assert "selection_review" not in result


@pytest.mark.parametrize("response", [
    selection(status="insufficient_evidence"),
    {"fact_decisions": {}},
    reviewed(["made-up-fact"]),
    {"fact_decisions": {**reviewed(["rf:4"])["fact_decisions"], "rf:4": {"decision": "invalid", "reason": "Invalid decision"}}},
    {"fact_decisions": {**reviewed(["rf:4"])["fact_decisions"], "rf:4": {"decision": "include", "reason": " "}}},
    {"fact_decisions": {**reviewed(["rf:4"])["fact_decisions"], "rf:1": {"decision": "exclude", "reason": "Insufficient evidence"}}},
    "{",
    TimeoutError("Review request timed out"),
    reviewed(status="review_incomplete"),
])
def test_unfinished_or_invalid_reviews_are_separate_failures_with_no_arbitrary_selection(monkeypatch, response):
    client = OpenAICompatibleRelationPlanner(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"),
                                              max_transport_retries=0)
    replies = iter([selection(status="insufficient_evidence"), response])
    calls = []
    def complete(*args):
        calls.append(True)
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, str) else json.dumps(value)
    monkeypatch.setattr(client, "_complete", complete)
    with pytest.raises(FactSelectionReviewIncomplete) as captured:
        client.plan(target(), "text", source(), 3)
    assert len(calls) == 2
    assert captured.value.failure_code == "stage2_selection_review_incomplete"
    assert captured.value.model_call["selection_review"]["status"] == "incomplete"
    assert client.calls[-1]["status"] == "failed"


def test_retaining_only_uncertain_images_without_explaining_omitted_entity_facts_is_incomplete(monkeypatch):
    response = reviewed(["mf:1"])
    del response["fact_decisions"]["rf:1"]
    with pytest.raises(FactSelectionReviewIncomplete, match="every sourced fact"):
        run(monkeypatch, with_images(), [selection(["mf:1"]), response])


def test_semantic_review_uses_remaining_stage_budget_instead_of_restarting_the_deadline(monkeypatch):
    client = OpenAICompatibleRelationPlanner(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"),
        stage_timeout_seconds=10, max_transport_retries=0)
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    def complete(*args):
        if clock[0] == 0:
            clock[0] = 9
            return json.dumps(selection(status="insufficient_evidence"))
        clock[0] = 11
        return json.dumps(reviewed(["rf:4"]))
    monkeypatch.setattr(client, "_complete", complete)
    with pytest.raises(FactSelectionReviewIncomplete, match="total time budget"):
        client.plan(target(), "text", source(), 3)
    assert client.calls[-1]["network_attempts"][-1]["timeout_seconds"] == 1


def test_contract_repair_and_semantic_review_have_separate_bounded_counts(monkeypatch):
    result, client, sent = run(monkeypatch, source(), [selection(["unknown"]),
        selection(status="insufficient_evidence"), reviewed(["rf:4"])])
    assert result["selected_fact_ids"] == ["rf:4"] and len(sent) == 3
    assert client.calls[-1]["contract_repair_retries"] == 1
    assert client.calls[-1]["selection_review_requests"] == 1


def test_text_reference_bindings_apply_to_review_decisions_and_saved_rejection_reasons(monkeypatch):
    result, client, sent = run(monkeypatch, with_images(), [selection(["F5"]),
        reviewed([" f 05 "], fact_ids=[" f 01 ", "F2", "rf:3", "F4", " f 05 "])],
        client_class=TextCompletionRelationPlanner)
    assert len(sent) == 2 and result["selected_fact_ids"] == ["mf:1"]
    assert [item["fact_id"] for item in result["selection_review"]["rejected_facts"]] == ["rf:1", "rf:2", "rf:3", "rf:4"]
    assert client.calls[-1]["reference_bindings"]["facts"]["F5"] == "mf:1"
    assert json.loads(sent[1][0][1]["content"])["entity_label"] == "Museum"
    assert "Museum" in sent[1][0][0]["content"]


def test_local_review_transport_uses_its_own_small_schema_and_the_same_reference_dictionary(monkeypatch):
    replies = iter([selection(status="insufficient_evidence"), reviewed(["F4"], fact_ids=["F1", "F2", "F3", "F4"])])
    sent = []
    class Client:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, url, *, json, headers):
            if url.endswith("/tokenize"):
                return httpx.Response(200, json={"max_model_len": 16384, "count": 1000})
            sent.append(deepcopy(json))
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"content": __import__("json").dumps(next(replies))}}]})
    monkeypatch.setattr(httpx, "AsyncClient", Client)
    client = TextCompletionRelationPlanner(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    result = client.plan(target(), "text", source(), 3)
    assert result["fine_grained_relation_selection"]["selected_fact_ids"] == ["rf:4"]
    assert len(sent) == 2 and "guided_json" not in sent[0]
    assert set(sent[1]["guided_json"]["properties"]) == {"fact_decisions"}
    assert sent[1]["guided_decoding_backend"] == "lm-format-enforcer"
    assert "candidate_anchors" not in json.dumps(sent[1])
    assert "Museum" in sent[1]["messages"][0]["content"]


def test_compact_selection_keeps_full_facts_qualifiers_and_views_without_raw_context():
    knowledge = with_images()
    knowledge["relation_facts"][3]["valid_during"] = {"from": 1980, "to": 1982}
    knowledge["relation_facts"][3]["claim"] = "Jane is attributed as architect during 1980–1982, not currently."
    knowledge["evidence_catalog"].append({"evidence_id": "path:1", "source": "stage0_path",
        "content": {"path_depth": 2, "terminal_entities": ["RAW_PATH_SENTINEL"]}})
    knowledge["relation_facts"][3]["evidence_refs"].append("path:1")
    knowledge["evidence_catalog"][-2]["locator"] = {"asset": "/private/IMAGE_PATH_SENTINEL.jpg", "sha256": "HASH_SENTINEL"}
    knowledge["stage1_v3"]["text_visual_profile"]["visual_scene_cues"] = ["RAW_CAPTION_SENTINEL"]
    before = deepcopy(knowledge)
    system, raw = fact_selection_prompt("Museum", "text", knowledge, 8)
    payload = json.loads(raw)
    facts = payload["relation_facts"]
    assert len(facts) == 5 and payload["allowed_fact_ids"] == [fact["fact_id"] for fact in knowledge["relation_facts"]]
    assert facts[3]["valid_during"] == {"from": 1980, "to": 1982}
    assert facts[3]["claim"] == knowledge["relation_facts"][3]["claim"]
    assert facts[3]["evidence_refs"] == ["evidence:4"]
    assert facts[-1]["subject"] == "a person" and facts[-1]["relation"] == "wearing"
    assert facts[-1]["observation_scope"] == knowledge["relation_facts"][-1]["observation_scope"]
    assert all(text not in raw for text in ["RAW_PATH_SENTINEL", "IMAGE_PATH_SENTINEL", "HASH_SENTINEL", "RAW_CAPTION_SENTINEL"])
    assert "full biography" not in raw and "complete biography" in system
    assert knowledge == before


def test_compact_text_selection_respects_retrieval_without_adding_unshown_facts():
    knowledge = with_images()
    knowledge["relevance_selection"] = {"target_modality": "text", "selected_fact_ids": ["rf:4", "mf:1"]}
    _, raw = fact_selection_prompt("Museum", "text", knowledge, 8)
    payload = json.loads(raw)
    assert payload["allowed_fact_ids"] == ["rf:4", "mf:1"]
    assert [fact["fact_id"] for fact in payload["relation_facts"]] == ["rf:4", "mf:1"]
    assert payload["retrieval"] == {"catalog_fact_count": 5, "shown_fact_count": 2, "unshown_facts_retained": True}
