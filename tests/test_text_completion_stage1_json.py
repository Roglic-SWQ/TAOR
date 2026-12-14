"""Text-only JSON policy: unconstrained first reply, bounded checked field repairs."""
from copy import deepcopy
from dataclasses import replace
import json

import jsonschema
import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalSemanticStagePlanner
from mmkgc.adapters.text_completion_repair import targeted_text_image_repair
from mmkgc.stages.modeling import KnowledgeResponseValidationError
from mmkgc.stages.semantic import KNOWLEDGE_REQUEST_CONTEXT
from test_image_knowledge import fixture, extraction, transport, text_and_image
from test_stage1_multi_image import scene, response, original_ref, description_ref


def planner(root, model="Qwen/Qwen2-VL-7B-Instruct", endpoint="http://localhost/v1"):
    return QwenLocalSemanticStagePlanner(QwenConfig(model, endpoint, "EMPTY"), dataset_root=root)


def run(client, target, mode="text"):
    from mmkgc.stages.coarse import coarse_relation_filtering
    return client.build_knowledge(target, mode, coarse_relation_filtering(target, mode, catalogue_only=True))


def test_first_text_extraction_succeeds_without_server_constraints(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    requests = transport(monkeypatch, ["A blue circle.", json.dumps(extraction())])
    client = planner(tmp_path)
    result = run(client, target)
    assert len(requests) == 2 and result["relation_facts"][0]["object"] == "a blue circle"
    for body in requests:
        assert not {"response_format", "guided_json", "guided_decoding_backend"} & body.keys()
    assert "Return JSON only" in text_and_image(requests[1])[0]
    call = client.calls[-1]
    assert call["contract_repair_retries"] == 0
    assert call["network_attempts"][0]["text_completion_json_policy"] == "prompt_json_then_local_validation_v1"
    assert call["network_attempts"][0]["response_format"] == "text"
    assert KNOWLEDGE_REQUEST_CONTEXT.get() is None


def test_invalid_json_triggers_guided_repair_with_identical_original(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    requests = transport(monkeypatch, ["A blue circle.", '{"entity_profile":', json.dumps(extraction())])
    client = planner(tmp_path)
    run(client, target)
    assert "response_format" not in requests[1] and "guided_json" not in requests[1]
    assert "response_format" not in requests[2]
    assert requests[2]["guided_decoding_backend"] == "lm-format-enforcer"
    assert set(requests[2]["guided_json"]["properties"]) == {
        "entity_profile", "extracted_triples", "uncertain_aspects"}
    assert len({text_and_image(body)[1] for body in requests}) == 1
    assert client.calls[-1]["contract_repair_retries"] == 1
    assert client.calls[-1]["validation_attempts"][0]["errors"][0]["code"] == "invalid_json"


@pytest.mark.parametrize("bad_refs", [["existing:image_summary"], ["invented"]])
def test_evidence_failures_patch_only_invalid_field(tmp_path, monkeypatch, bad_refs):
    target, _ = fixture(tmp_path)
    bad = extraction(bad_refs)
    bad["extracted_triples"].append({"subject": "Scene", "relation": "background color", "object": "white",
                                     "evidence_refs": ["existing:image:original"]})
    good = deepcopy(bad["extracted_triples"][1])
    patch = {"fields": {"/extracted_triples/0/evidence_refs": ["existing:image:original"]}, "facts": {}}
    requests = transport(monkeypatch, ["A blue circle on white.", json.dumps(bad), json.dumps(patch)])
    client = planner(tmp_path)
    run(client, target)
    assert len(requests) == 3
    schema = requests[2]["guided_json"]
    jsonschema.validate(patch, schema)
    assert set(schema["properties"]["fields"]["properties"]) == {"/extracted_triples/0/evidence_refs"}
    assert requests[2]["guided_decoding_backend"] == "lm-format-enforcer"
    assert requests[2]["max_tokens"] < requests[1]["max_tokens"]
    assert len({text_and_image(body)[1] for body in requests}) == 1
    merged = json.loads(client.calls[-1]["response_text"])
    assert merged["entity_profile"] == bad["entity_profile"]
    assert merged["extracted_triples"][1] == good
    assert merged["extracted_triples"][0]["object"] == bad["extracted_triples"][0]["object"]
    assert client.calls[-1]["targeted_repairs"][0]["fields"] == ["/extracted_triples/0/evidence_refs"]
    assert client.calls[-1]["network_attempts"][-1]["guided_decoding_backend"] == "lm-format-enforcer"


def test_bad_repair_reference_still_fails_local_validation(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    patch = {"fields": {"/extracted_triples/0/evidence_refs": ["not-a-source"]}, "facts": {}}
    requests = transport(monkeypatch, ["A blue circle.", json.dumps(extraction(["existing:image_summary"])),
                                      json.dumps(patch)])
    client = planner(tmp_path)
    client.max_knowledge_repairs = 1
    with pytest.raises(KnowledgeResponseValidationError):
        run(client, target)
    assert len(requests) == 3 and client.calls[-1]["status"] == "failed"
    assert client.calls[-1]["validation_attempts"][-1]["errors"][0]["code"] == "unknown_evidence_ref"
    assert KNOWLEDGE_REQUEST_CONTEXT.get() is None


def test_multimage_patch_cannot_substitute_another_original(tmp_path, monkeypatch):
    target, _ = scene(tmp_path, 2)
    bad = response([1], descriptions=True)
    patch = {"fields": {"/extracted_triples/0/evidence_refs": [description_ref(1), original_ref(2)]}, "facts": {}}
    # The initial response lacks the original for its own description.
    bad["extracted_triples"][0]["evidence_refs"] = [description_ref(1)]
    requests = transport(monkeypatch, ["First image.", "Second image.", json.dumps(bad), json.dumps(patch)])
    client = planner(tmp_path)
    client.max_knowledge_repairs = 1
    with pytest.raises(KnowledgeResponseValidationError, match="OWN original_image_ref"):
        run(client, target)
    assert len(requests) == 4


def test_patch_cannot_change_successful_fields(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    patch = {"fields": {
        "/extracted_triples/0/evidence_refs": ["existing:image:original"],
        "/extracted_triples/0/object": "invented object",
    }, "facts": {}}
    transport(monkeypatch, ["A blue circle.", json.dumps(extraction(["existing:image_summary"])), json.dumps(patch)])
    client = planner(tmp_path)
    client.max_knowledge_repairs = 1
    with pytest.raises(KnowledgeResponseValidationError, match="must contain exactly"):
        run(client, target)
    assert KNOWLEDGE_REQUEST_CONTEXT.get() is None


def test_target_binding_patch_preserves_the_supplied_relation_direction(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    valid = extraction(["existing:image:original"])
    valid["extracted_triples"][0].update(subject="Artist", relation="painted", object="Scene")
    bad = deepcopy(valid)
    bad["extracted_triples"][0]["object"] = "Other Scene"
    patch = {"fields": {"/extracted_triples/0": valid["extracted_triples"][0]}, "facts": {}}
    requests = transport(monkeypatch, ["Artist painted Scene.", json.dumps(bad), json.dumps(patch)])
    client = planner(tmp_path)
    result = run(client, target)
    fact = result["relation_facts"][0]
    assert (fact["subject"], fact["relation"], fact["object"], fact["direction"]) == (
        "Artist", "painted", "Scene", "in")
    jsonschema.validate(patch, requests[-1]["guided_json"])


def test_malformed_patch_is_retried_without_overwriting_the_frozen_base(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    patch = {"fields": {"/extracted_triples/0/evidence_refs": ["existing:image:original"]}, "facts": {}}
    requests = transport(monkeypatch, ["A blue circle.", json.dumps(extraction(["existing:image_summary"])),
                                      '{"fields":', json.dumps(patch)])
    client = planner(tmp_path)
    run(client, target)
    assert len(requests) == 4
    assert client.calls[-1]["contract_repair_retries"] == 2
    assert requests[-1]["guided_decoding_backend"] == "lm-format-enforcer"
    merged = json.loads(client.calls[-1]["response_text"])
    assert merged["extracted_triples"][0]["object"] == "a blue circle"


@pytest.mark.parametrize("model,endpoint", [
    ("vision-test", "http://localhost/v1"),
    ("Qwen/Qwen2-VL-7B-Instruct", "http://remote.invalid/v1"),
])
def test_other_models_and_remote_endpoints_keep_their_json_mode(tmp_path, monkeypatch, model, endpoint):
    target, _ = fixture(tmp_path)
    requests = transport(monkeypatch, ["A blue circle.", json.dumps(extraction())])
    run(planner(tmp_path, model, endpoint), target)
    assert requests[1]["response_format"] == {"type": "json_object"}


def test_same_planner_does_not_leak_text_policy_to_image_completion(tmp_path, monkeypatch):
    target, _ = fixture(tmp_path)
    no_source = {"entity_profile": {"primary_type": "entity", "core_identity": "Scene", "evidence_refs": []},
                 "extracted_triples": [], "uncertain_aspects": []}
    requests = transport(monkeypatch, ["A blue circle.", json.dumps(extraction()), json.dumps(no_source)])
    client = planner(tmp_path)
    run(client, target)
    image_target = replace(target, description="", existing_modalities={"image": "not-available.png"})
    run(client, image_target, "image")
    assert len(requests) == 3 and isinstance(requests[2]["messages"][-1]["content"], str)
    assert not {"response_format", "guided_json", "guided_decoding_backend"} & requests[2].keys()
    assert "text_completion_json_policy" not in client.calls[-1]["network_attempts"][0]
    assert KNOWLEDGE_REQUEST_CONTEXT.get() is None


def test_targeted_patch_rejects_image_target_and_unknown_shapes():
    inputs = {"schema": "grounded_triples_v2", "target_modality": "image", "image_modeling": {"source": True}}
    assert targeted_text_image_repair(inputs, {}, [{"code": "invalid_profile", "path": "/entity_profile"}]) is None
    inputs["target_modality"] = "text"
    assert targeted_text_image_repair(inputs, {}, [{"code": "invalid_response_fields", "path": ""}]) is None
