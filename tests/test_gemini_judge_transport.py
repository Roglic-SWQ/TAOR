"""Gemini's native API must carry actual pixels and return fresh Judge JSON."""
import asyncio
import base64
import json

import httpx
import pytest

from mmkgc.adapters.qwen import QwenConfig, load_qwen_config
from mmkgc.ranking.factory import build_judge_completion_client


def client(**kwargs):
    options = dict(api_protocol="gemini_generate_content", structured_response_format="json_object", max_token=8192)
    options.update(kwargs)
    return build_judge_completion_client(QwenConfig("gemini-3.1-pro-preview", "https://example.test/v1beta",
        "test-only-secret", **options), timeout_seconds=30)


def install_transport(monkeypatch, response):
    captured = {}
    real = httpx.AsyncClient

    async def respond(req):
        captured.update(url=str(req.url), headers=dict(req.headers), body=json.loads(req.content))
        return httpx.Response(200, json=response)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(**kwargs,
        transport=httpx.MockTransport(respond), trust_env=False))
    return captured


def response(text="{\"ok\":true}", reason="STOP"):
    return {"candidates": [{"content": {"parts": [{"text": "private thinking", "thought": True},
        {"text": text}]}, "finishReason": reason}], "modelVersion": "gemini-3.1-pro-preview",
        "usageMetadata": {"totalTokenCount": 120}}


def test_native_images_auth_and_json_mode(monkeypatch):
    sent = install_transport(monkeypatch, response())
    c = client()
    data = base64.b64encode(b"original-image-bytes").decode()
    assert c.complete_multimodal_structured("Inspect actual pixels.",
        "data:image/png;base64,"+data, {"type": "object"}) == '{"ok":true}'
    assert sent["url"] == "https://example.test/v1beta/models/gemini-3.1-pro-preview:generateContent"
    assert sent["headers"]["x-goog-api-key"] == "test-only-secret"
    assert "key=" not in sent["url"]
    parts = sent["body"]["contents"][0]["parts"]
    assert parts == [{"text": "Inspect actual pixels."}, {"inlineData": {"mimeType": "image/png", "data": data}}]
    assert sent["body"]["generationConfig"] == {"temperature": 0.1, "maxOutputTokens": 8192,
        "responseMimeType": "application/json"}
    assert c.last_response_metadata["modelVersion"] == "gemini-3.1-pro-preview"


def test_multi_image_roles_and_explicit_json_schema(monkeypatch):
    sent = install_transport(monkeypatch, response())
    c = client(structured_response_format="json_schema")
    urls = ["data:image/jpeg;base64,YQ==", "data:image/png;base64,Yg=="]
    schema = {"type": "object"}
    c.complete_multimodal_structured("Compare.", urls, schema)
    parts = sent["body"]["contents"][0]["parts"]
    assert [p["text"] for p in parts if "text" in p] == ["Compare.", "ORIGINAL IMAGE", "REVISED IMAGE"]
    assert sent["body"]["generationConfig"]["responseJsonSchema"] == schema


def test_text_and_crop_interfaces(monkeypatch):
    sent = install_transport(monkeypatch, response())
    c = client()
    c.complete_structured("Check.", {"type": "object"})
    assert sent["body"]["contents"][0]["parts"] == [{"text": "Check."}]
    c.complete_image_crops_structured("Read.", ["data:image/png;base64,YQ=="], {"type": "object"})
    assert sent["body"]["contents"][0]["parts"][1] == {"text": "TEXT CROP 0"}


@pytest.mark.parametrize("payload,expected", [(response(reason="MAX_TOKENS"), "incomplete"),
    ({"promptFeedback": {"blockReason": "OTHER"}}, "no answer")])
def test_unavailable_or_truncated_responses_fail_honestly(monkeypatch, payload, expected):
    install_transport(monkeypatch, payload)
    with pytest.raises(RuntimeError, match=expected):
        client().complete("Check.")


def test_native_timeout_is_cancellable(monkeypatch):
    cancelled = []

    async def slow(req):
        try:
            await asyncio.sleep(1)
        finally:
            cancelled.append(True)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(**kwargs,
        transport=httpx.MockTransport(slow), trust_env=False))
    c = client()
    c.timeout_seconds = 0.02
    with pytest.raises(TimeoutError):
        c.complete("Check.")
    assert cancelled


def test_config_separates_native_protocol_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_JUDGE_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_JUDGE_BASE_URL", "https://example.test/v1beta")
    config = tmp_path / "gemini.yaml"
    config.write_text("lmm:\n  api_protocol: gemini_generate_content\n  model_name: gemini-3.1-pro-preview\n"
        "  api_key_env: GEMINI_JUDGE_API_KEY\n  base_url_env: GEMINI_JUDGE_BASE_URL\n")
    loaded = load_qwen_config(config)
    assert loaded.api_protocol == "gemini_generate_content"
    assert loaded.api_key == "test-gemini-key"
    assert "test-gemini-key" not in repr(loaded)
    with pytest.raises(ValueError, match="api_protocol"):
        QwenConfig("x", "http://localhost", "", api_protocol="invalid")
