"""Factory for lazily building Stage 4 model-fusion ranking engines."""

from __future__ import annotations

import base64
import asyncio
from io import BytesIO
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING
from urllib import error, request

from mmkgc.ranking.profiles import (
    LocalScorerConfig,
    Stage4Profile,
    load_stage4_profile,
    preflight_stage4_profile,
)

if TYPE_CHECKING:
    from mmkgc.ranking.engine import ModelFusionRankingEngine


def build_model_fusion_engine(
    project_root: str | Path,
    stage4_config: str | Path,
) -> "ModelFusionRankingEngine":
    """Build a model-fusion engine only after profile validation and preflight."""
    root = Path(project_root).resolve()
    config_path = _resolve_under_root(stage4_config, root)
    profile = load_stage4_profile(config_path, project_root=root)
    failures = preflight_stage4_profile(profile, project_root=root)
    if failures:
        raise RuntimeError(
            "Stage 4 model-fusion preflight failed: " + "; ".join(failures)
        )
    from mmkgc.ranking.engine import ModelFusionRankingEngine

    return ModelFusionRankingEngine(
        profile=profile,
        scorers=_build_scorers(profile, project_root=root),
    )


def _build_scorers(
    profile: Stage4Profile,
    *,
    project_root: Path,
) -> dict[str, Any]:
    from mmkgc.adapters.qwen import load_qwen_config
    from mmkgc.evaluation.blip_itm import BlipITMConfig, BlipITMLocalScorer
    from mmkgc.evaluation.image_quality import ClipLocalConfig, ClipLocalImageQualityEvaluator
    from mmkgc.ranking.scorers.bertscore import BERTScoreAuxScorer
    from mmkgc.ranking.scorers.blip_itm import BLIPITMRankingScorer
    from mmkgc.ranking.scorers.clip import CLIPRankingScorer
    from mmkgc.ranking.scorers.gpt4omini_judge import GPT4OMiniRankingJudge
    from mmkgc.ranking.scorers.sentence_bert import SentenceBERTScorer

    scorers: dict[str, Any] = {}
    if profile.sentence_bert.enabled:
        scorers["sentence_bert"] = SentenceBERTScorer(
            _required_model_dir(profile.sentence_bert, "sentence_bert"),
            device=profile.sentence_bert.device,
        )
    if profile.bertscore.enabled:
        scorers["bertscore"] = BERTScoreAuxScorer(
            model_type=profile.bertscore.model_dir or "roberta-large",
            device=profile.bertscore.device,
        )
    if profile.clip.enabled:
        clip_evaluator = ClipLocalImageQualityEvaluator(
            ClipLocalConfig(
                model_dir=_required_model_dir(profile.clip, "clip"),
                device=profile.clip.device or "cuda",
                project_root=project_root,
            )
        )
        scorers["clip"] = CLIPRankingScorer(
            clip_evaluator,
            model_version=str(profile.clip.model_dir or ""),
        )
    if profile.blip_itm.enabled:
        blip_evaluator = BlipITMLocalScorer(
            BlipITMConfig(
                model_dir=_required_model_dir(profile.blip_itm, "blip_itm"),
                device=profile.blip_itm.device or "cuda",
                project_root=project_root,
            )
        )
        scorers["blip_itm"] = BLIPITMRankingScorer(
            blip_evaluator,
            model_version=str(profile.blip_itm.model_dir or ""),
        )
    judge_config = load_qwen_config(profile.gpt4omini_judge.model_config)
    scorers["gpt4omini_judge"] = GPT4OMiniRankingJudge(
        build_judge_completion_client(
            judge_config,
            timeout_seconds=profile.gpt4omini_judge.timeout_seconds,
        ),
        model_name=judge_config.model_name,
        max_retries=profile.gpt4omini_judge.max_retries,
        retry_backoff_seconds=profile.gpt4omini_judge.retry_backoff_seconds,
        use_rubrics=True,
        use_image_fact_expression=True,
    )
    return scorers


def build_judge_completion_client(config: Any, *, timeout_seconds: float):
    """Select the explicitly configured wire protocol, preserving the Judge rubric."""
    protocol = getattr(config, "api_protocol", "openai")
    if protocol == "gemini_generate_content":
        return _GeminiGenerateContentClient(config, timeout_seconds=timeout_seconds)
    if protocol == "openai":
        return _OpenAICompatibleCompletionClient(config, timeout_seconds=timeout_seconds)
    raise ValueError("Unsupported Judge API protocol")


def _required_model_dir(config: LocalScorerConfig, name: str) -> Path:
    if config.model_dir is None:
        raise RuntimeError(f"{name}.model_dir is required")
    return config.model_dir


def _resolve_under_root(path: str | Path, root: Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"stage4_config must be under project root {root}: {resolved}") from exc
    return resolved


def _compact_judge_image_url(image_data_url: str) -> str:
    """Reduce large RGB PNG uploads without resizing the image or its artifact."""
    prefix = "data:image/png;base64,"
    if not image_data_url.startswith(prefix):
        return image_data_url
    payload = base64.b64decode(image_data_url[len(prefix):], validate=True)
    if len(payload) <= 512 * 1024:
        return image_data_url
    from PIL import Image

    with Image.open(BytesIO(payload)) as image:
        # Preserve transparency and other modes exactly; SDXL artifacts are RGB.
        if image.mode != "RGB":
            return image_data_url
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    compact = buffer.getvalue()
    if len(compact) >= len(payload):
        return image_data_url
    return "data:image/jpeg;base64," + base64.b64encode(compact).decode("ascii")


class _OpenAICompatibleCompletionClient:
    """Minimal GPT-4o mini judge client that never exposes API keys in outputs."""

    def __init__(self, config: Any, *, timeout_seconds: float) -> None:
        self.config = config
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max(int(self.config.max_token), 1024)

    def complete(self, prompt: str, *, response_schema: dict[str, Any] | None = None) -> str:
        return self._chat_completion(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a strict JSON API for ranking. Return only one "
                        "valid JSON object that matches the requested schema."
                    ),
                },
                {"role": "user", "content": prompt},
            ], response_schema=response_schema,
        )

    def complete_multimodal(self, prompt: str, image_data_url: str | list[str], *, response_schema: dict[str, Any] | None = None,
                            image_labels: list[str] | None = None) -> str:
        urls = image_data_url if isinstance(image_data_url, list) else [image_data_url]
        if image_labels is not None and len(image_labels) != len(urls):
            raise ValueError("image labels must match attached images")
        content = [{"type": "text", "text": prompt}]
        for index, url in enumerate(urls):
            if image_labels is not None:
                content.append({"type": "text", "text": image_labels[index]})
            elif len(urls) > 1:
                content.append({"type": "text", "text": "ORIGINAL IMAGE" if index == 0 else "REVISED IMAGE"})
            content.append({"type": "image_url", "image_url": {"url": _compact_judge_image_url(url)}})
        return self._chat_completion(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a strict JSON API for visual ranking. Return only "
                        "one valid JSON object that matches the requested schema."
                    ),
                },
                {
                    "role": "user",
                    "content": content,
                },
            ], response_schema=response_schema,
        )

    def complete_structured(self, prompt: str, response_schema: dict[str, Any]) -> str:
        return self.complete(prompt, response_schema=response_schema)

    def complete_multimodal_structured(self, prompt: str, image_data_url: str | list[str], response_schema: dict[str, Any]) -> str:
        return self.complete_multimodal(prompt, image_data_url, response_schema=response_schema)

    def complete_image_crops_structured(self, prompt, image_data_urls, response_schema):
        return self.complete_multimodal(prompt, image_data_urls, response_schema=response_schema,
            image_labels=[f"TEXT CROP {index}" for index in range(len(image_data_urls))])

    def _chat_completion(self, messages: list[dict[str, Any]], *, response_schema: dict[str, Any] | None = None) -> str:
        endpoint = f"{str(self.config.base_url).rstrip('/')}/chat/completions"
        payload = {
                "model": self.config.model_name,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": self.max_tokens,
        }
        if response_schema is not None:
            if getattr(self.config, "structured_response_format", "json_schema") == "json_object":
                # The full contract remains in the prompt and is checked locally.
                payload["response_format"] = {"type": "json_object"}
            else:
                payload["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "stage4_judgment", "strict": True, "schema": response_schema,
                }}
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        req = request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            payload = self._open_json_with_timeout(req)
        except error.HTTPError as exc:
            if exc.code in {408, 429, 500, 502, 503, 504}:
                raise error.HTTPError(
                    endpoint, exc.code, "ranking judge service temporarily unavailable",
                    exc.headers, None,
                ) from exc
            raise RuntimeError(f"GPT-4o mini ranking judge HTTP error: {exc.code}") from exc
        content = (
            payload.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        return str(content)

    def _open_json_with_timeout(self, req: request.Request) -> dict[str, Any]:
        # Use the same cancellable request deadline on Windows, POSIX, and
        # worker threads, including when the server keeps trickling response data.
        return asyncio.run(self._open_json_async(req))

    async def _open_json_async(self, req: request.Request) -> dict[str, Any]:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("GPT requests require httpx; install requirements.txt") from exc

        async def fetch():
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout_seconds, follow_redirects=True,
                ) as client:
                    response = await client.request(
                        req.get_method(), req.full_url, content=req.data,
                        headers=dict(req.header_items()),
                    )
                    if response.status_code >= 400:
                        raise error.HTTPError(
                            req.full_url, response.status_code, response.reason_phrase,
                            response.headers, None,
                        )
                    return response.json()
            except httpx.TimeoutException as exc:
                raise TimeoutError("ranking judge request timed out") from exc
            except httpx.RequestError as exc:
                raise error.URLError(f"ranking judge transport error: {type(exc).__name__}") from exc

        try:
            return await asyncio.wait_for(fetch(), timeout=self.timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise TimeoutError("ranking judge request timed out") from exc


class _GeminiGenerateContentClient(_OpenAICompatibleCompletionClient):
    """Gemini native transport; keep image bytes, source boundaries and validation."""

    def complete_multimodal(self, prompt, image_data_url, *, response_schema=None, image_labels=None):
        urls = image_data_url if isinstance(image_data_url, list) else [image_data_url]
        if not urls or (image_labels is not None and len(image_labels) != len(urls)):
            raise ValueError("Image labels must match nonempty attached images")
        parts = [{"text": prompt}]
        for i, url in enumerate(urls):
            if image_labels is not None:
                parts.append({"text": image_labels[i]})
            elif len(urls) > 1:
                parts.append({"text": "ORIGINAL IMAGE" if i == 0 else "REVISED IMAGE"})
            if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
                raise ValueError("Gemini Judge requires local PNG/JPEG image bytes")
            header, data = url.split(",", 1)
            base64.b64decode(data, validate=True)
            parts.append({"inlineData": {"mimeType": header[5:].split(";", 1)[0], "data": data}})
        return self._generate_content(parts, response_schema)

    def complete(self, prompt, *, response_schema=None):
        return self._generate_content([{"text": prompt}], response_schema)

    def _generate_content(self, parts, response_schema):
        from urllib.parse import quote, urlsplit
        base = str(self.config.base_url).rstrip("/")
        parsed = urlsplit(base)
        if parsed.query or parsed.fragment or ":generateContent" in parsed.path or "/models/" in parsed.path:
            raise ValueError("Gemini base_url must be the API root ending in /v1beta, without model, key or action")
        model = quote(self.config.model_name.removeprefix("models/"), safe="-._")
        endpoint = base + "/models/" + model + ":generateContent"
        generation = {"temperature": self.config.temperature, "maxOutputTokens": self.max_tokens}
        if response_schema is not None:
            generation["responseMimeType"] = "application/json"
            if getattr(self.config, "structured_response_format", "json_object") == "json_schema":
                generation["responseJsonSchema"] = response_schema
        payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation}
        headers = {"Content-Type": "application/json"}
        if not self.config.api_key:
            raise ValueError("Gemini Judge API key is not configured")
        headers["x-goog-api-key"] = self.config.api_key
        req = request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        self.last_response_metadata = None
        try:
            result = self._open_json_with_timeout(req)
        except error.HTTPError as exc:
            if exc.code in {408, 429, 500, 502, 503, 504}:
                raise error.HTTPError(endpoint, exc.code, "Gemini Judge service temporarily unavailable", exc.headers, None) from exc
            raise RuntimeError(f"Gemini Judge HTTP error: {exc.code}") from exc
        candidates = result.get("candidates") or []
        first = candidates[0] if candidates else {}
        self.last_response_metadata = {"modelVersion": result.get("modelVersion"),
            "responseId": result.get("responseId"), "usageMetadata": result.get("usageMetadata"),
            "promptFeedback": result.get("promptFeedback"), "finishReason": first.get("finishReason")}
        if first.get("finishReason") not in {None, "STOP"}:
            raise RuntimeError("Gemini Judge incomplete response: " + str(first["finishReason"]))
        text = "".join(p.get("text", "") for p in first.get("content", {}).get("parts", [])
                       if not p.get("thought") and isinstance(p.get("text"), str))
        if not text.strip():
            raise RuntimeError("Gemini Judge returned no answer text; block reason: " +
                               str((result.get("promptFeedback") or {}).get("blockReason", "unspecified")))
        return text
