from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
import httpx

from mmkgc.ranking import factory


@pytest.fixture
def captured_request(monkeypatch):
    captured = {}

    async def handle(req):
        captured.update(url=str(req.url), headers=dict(req.headers), body=json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    real_client = httpx.AsyncClient

    def client(**kwargs):
        captured["timeout"] = kwargs["timeout"]
        return real_client(**kwargs, transport=httpx.MockTransport(handle), trust_env=False)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return captured


def test_openai_compatible_completion_client_uses_judge_token_floor(captured_request) -> None:
    captured = captured_request
    client = factory._OpenAICompatibleCompletionClient(
        SimpleNamespace(
            base_url="http://localhost:12345/v1",
            model_name="Qwen/Qwen2-VL-7B-Instruct",
            api_key="",
            temperature=0.1,
            max_token=512,
        ),
        timeout_seconds=120,
    )

    assert client.complete("prompt") == "{}"
    assert captured["timeout"] == 120
    assert captured["body"]["max_tokens"] == 1024
    assert "response_format" not in captured["body"]


@pytest.mark.parametrize("mode", ["json_schema", "json_object"])
@pytest.mark.parametrize("multimodal", [False, True])
def test_completion_client_supports_explicit_structured_transport(mode, multimodal, captured_request):
    from mmkgc.adapters.qwen import QwenConfig
    config = QwenConfig("gpt-6-luna", "http://localhost/v1", "", structured_response_format=mode)
    client = factory._OpenAICompatibleCompletionClient(config, timeout_seconds=30)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    prompt = "Return JSON matching this schema: " + json.dumps(schema)
    if multimodal:
        client.complete_multimodal_structured(prompt, "data:image/png;base64,AAA=", schema)
    else:
        client.complete_structured(prompt, schema)
    response_format = captured_request["body"]["response_format"]
    assert response_format["type"] == mode
    if mode == "json_schema":
        assert response_format["json_schema"]["strict"] is True
        assert response_format["json_schema"]["schema"] == schema
    else:
        assert response_format == {"type": "json_object"}
    assert prompt in str(captured_request["body"]["messages"])


def test_structured_transport_mode_is_loaded_and_validated(tmp_path):
    from mmkgc.adapters.qwen import QwenConfig, load_qwen_config
    path = tmp_path / "judge.yaml"
    path.write_text("lmm:\n  model_name: gpt-6-luna\n  base_url: http://localhost/v1\ninference:\n  structured_response_format: json_object\n")
    assert load_qwen_config(path).structured_response_format == "json_object"
    assert QwenConfig("model", "http://localhost/v1", "").structured_response_format == "json_schema"
    with pytest.raises(ValueError, match="structured_response_format"):
        QwenConfig("model", "http://localhost/v1", "", structured_response_format="unsupported")


def test_openai_compatible_completion_client_can_target_gpt_4o_mini_api(
    captured_request,
) -> None:
    captured = captured_request
    client = factory._OpenAICompatibleCompletionClient(
        SimpleNamespace(
            base_url="https://api.openai.com/v1",
            model_name="gpt-4o-mini",
            api_key="env-openai-key",
            temperature=0.0,
            max_token=512,
        ),
        timeout_seconds=90,
    )

    assert client.complete("prompt") == "{}"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer env-openai-key"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["body"]["model"] == "gpt-4o-mini"
    assert captured["body"]["temperature"] == 0.0
    assert captured["body"]["max_tokens"] == 1024
    assert captured["timeout"] == 90


def test_openai_compatible_completion_client_sends_multimodal_image_url(
    captured_request,
) -> None:
    captured = captured_request
    client = factory._OpenAICompatibleCompletionClient(
        SimpleNamespace(
            base_url="http://localhost:12345/v1",
            model_name="Qwen/Qwen2-VL-7B-Instruct",
            api_key="",
            temperature=0.1,
            max_token=512,
        ),
        timeout_seconds=120,
    )

    assert client.complete_multimodal("prompt", "data:image/png;base64,AAA=") == "{}"

    messages = captured["body"]["messages"]
    assert messages[1]["content"] == [
        {"type": "text", "text": "prompt"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}},
    ]
    assert captured["body"]["max_tokens"] == 1024


def test_completion_client_keeps_original_and_revised_pixels_separate(captured_request):
    client = factory._OpenAICompatibleCompletionClient(SimpleNamespace(
        base_url="http://localhost:12345/v1", model_name="test", api_key="", temperature=0, max_token=1024),
        timeout_seconds=30)
    urls = ["data:image/png;base64,AAA=", "data:image/png;base64,BBB="]
    assert client.complete_multimodal_structured("Compare both images.", urls, {"type": "object"}) == "{}"
    content = captured_request["body"]["messages"][1]["content"]
    assert [row["image_url"]["url"] for row in content if row["type"] == "image_url"] == urls
    assert [row["text"] for row in content if row["type"] == "text"] == [
        "Compare both images.", "ORIGINAL IMAGE", "REVISED IMAGE"]


def test_recognition_crops_are_labeled_as_regions_of_one_image(captured_request):
    client = factory._OpenAICompatibleCompletionClient(SimpleNamespace(
        base_url="http://localhost/v1", model_name="test", api_key="", temperature=0, max_token=1024),
        timeout_seconds=30)
    client.complete_image_crops_structured("Transcribe visible text.",
        ["data:image/png;base64,AAA=", "data:image/png;base64,BBB="], {"type": "object"})
    content = captured_request["body"]["messages"][1]["content"]
    assert [row["text"] for row in content if row["type"] == "text"] == [
        "Transcribe visible text.", "TEXT CROP 0", "TEXT CROP 1"]


def test_openai_compatible_completion_client_enforces_hard_timeout(
    monkeypatch,
) -> None:
    cancelled = []

    async def slow_request(req):
        try:
            await asyncio.sleep(1)
        finally:
            cancelled.append(True)
        raise AssertionError("request deadline did not cancel the transport")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real_client(
        **kwargs, transport=httpx.MockTransport(slow_request), trust_env=False))
    client = factory._OpenAICompatibleCompletionClient(
        SimpleNamespace(
            base_url="http://localhost:12345/v1",
            model_name="gpt-4o-mini",
            api_key="",
            temperature=0.1,
            max_token=512,
        ),
        timeout_seconds=0.05,
    )

    started = time.monotonic()
    with pytest.raises(TimeoutError, match="ranking judge request timed out"):
        client.complete("prompt")
    assert time.monotonic() - started < 0.5
    assert cancelled
