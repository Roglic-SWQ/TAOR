"""Read local source extraction streams and stop degenerate triple loops."""
from __future__ import annotations

import json
import time

from mmkgc.adapters.source_text_triples import source_response_recovery_reason


def read_source_completion(response, *, deadline=None, event=None):
    """Return an OpenAI-shaped completion; partial repetition is for recovery only.

    The caller closes the HTTP response on early return, disconnecting the local
    vLLM stream. Non-streaming compatible servers and existing transports still
    return their ordinary JSON response.
    """
    headers = getattr(response, "headers", {}) or {}
    if "text/event-stream" not in headers.get("Content-Type", ""):
        return json.loads(response.read().decode("utf-8"))
    chunks = []
    model, usage, finish = None, {}, None
    for line in response:
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("Stage 1 total time budget exhausted during source streaming")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        payload = json.loads(data.decode("utf-8"))
        if payload.get("error"):
            raise ConnectionError("Source extraction stream failed: " + str(payload["error"]))
        model = payload.get("model", model)
        usage = payload.get("usage") or usage
        for choice in payload.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            content = choice.get("delta", {}).get("content") or ""
            chunks.append(content)
            finish = choice.get("finish_reason") or finish
            if "}" in content and source_response_recovery_reason("".join(chunks), []) == "repeated_triples":
                finish = "client_repetition"
                if event is not None:
                    event.update(client_stop_reason="repeated_triples", stream_disconnected=True)
                break
        if finish == "client_repetition":
            break
    if finish is None:
        raise TimeoutError("Source extraction stream ended without a terminal finish reason")
    return {"model": model, "usage": usage, "choices": [{"index": 0, "finish_reason": finish,
            "message": {"content": "".join(chunks)}}]}
