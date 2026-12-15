"""Local SDXL image generation adapter."""

from __future__ import annotations

import time
import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from .base import GeneratedImageArtifact


_GENERATOR = "sdxl-local"
_MODEL_NAME = "stable-diffusion-xl-base-1.0"
_MAX_TORCH_SEED = 2**63 - 1


def is_cuda_oom(exc: BaseException) -> bool:
    """Recognize CUDA OOM through the generator's diagnostic exception wrapper."""
    import torch
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        exc = exc.__cause__
    return False


@dataclass(frozen=True)
class SDXLConfig:
    """Configuration for local Stable Diffusion XL image generation."""

    model_dir: str | Path
    width: int = 1024
    height: int = 1024
    steps: int = 20
    seed: int = 20260708
    guidance_scale: float = 7.5
    device: str = "cuda"
    reflection_strength: float = 0.35


def _load_diffusers_pipeline(config: SDXLConfig):
    """Load the local SDXL pipeline, raising setup errors directly."""

    model_dir = Path(config.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"SDXL model directory does not exist: {model_dir}")

    import torch
    from diffusers import StableDiffusionXLPipeline

    pipeline = StableDiffusionXLPipeline.from_pretrained(
        str(model_dir),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return pipeline.to(config.device)


def _candidate_seed(base_seed: int, candidate_id: str) -> int:
    """Derive a stable per-candidate seed from the configured run seed."""

    match = re.search(r"(\d+)$", str(candidate_id or ""))
    if match:
        offset = int(match.group(1))
        if "_safe_" in str(candidate_id):
            # A repair of image_001 must not reuse image_001's random state.
            # Keep initial candidate seeds unchanged and repairs reproducible.
            digest = hashlib.sha256(str(candidate_id).encode("utf-8")).hexdigest()
            offset += 1 + int(digest[:8], 16)
    else:
        digest = hashlib.sha256(str(candidate_id).encode("utf-8")).hexdigest()
        offset = int(digest[:8], 16)
    return (int(base_seed) + offset) % _MAX_TORCH_SEED


def _attach_generator(kwargs: dict[str, Any], config: SDXLConfig, seed: int) -> dict[str, Any]:
    """Attach a deterministic torch generator when torch is available."""

    try:
        import torch

        kwargs["generator"] = torch.Generator(device=config.device).manual_seed(seed)
    except Exception:
        pass
    return kwargs


def _png_bytes(image) -> bytes:
    """Encode a PIL Image as PNG bytes."""

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class SDXLImageGenerator:
    """Generate PNG artifacts with a lazily loaded local SDXL pipeline."""

    def __init__(
        self,
        config: SDXLConfig,
        pipeline_factory: Callable[[SDXLConfig], Any] | None = None,
        edit_pipeline_factory: Callable[[Any], Any] | None = None,
    ):
        self.config = config
        self._pipeline_factory = pipeline_factory or _load_diffusers_pipeline
        self._pipeline = None
        self._pipeline_device = None
        self._edit_pipeline_factory = edit_pipeline_factory
        self._edit_pipeline = None
        self._cuda_oom_recovery = None

    def set_cuda_oom_recovery(self, callback: Callable[[], bool]) -> None:
        self._cuda_oom_recovery = callback

    def _get_pipeline(self):
        if self._pipeline is None:
            self._pipeline = self._pipeline_factory(self.config)
            self._pipeline_device = self.config.device
        elif self._pipeline_device != self.config.device:
            move = getattr(self._pipeline, "to", None)
            if not callable(move):
                raise RuntimeError("The cached SDXL pipeline cannot be moved to its configured device")
            move(self.config.device)
            self._pipeline_device = self.config.device
        return self._pipeline

    def offload_to_cpu(self) -> None:
        """Free the image GPU between entities so another local model can use it."""
        if self._pipeline is None or self._pipeline_device == "cpu":
            return
        move = getattr(self._pipeline, "to", None)
        if not callable(move):
            return
        move("cpu")
        if self._edit_pipeline is not None:
            edit_move = getattr(self._edit_pipeline, "to", None)
            if callable(edit_move):
                edit_move("cpu")
        self._pipeline_device = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _relative_image_path(self, candidate_id: str) -> str:
        return f"generated_images/{candidate_id}.png"

    def _relative_metadata_path(self, candidate_id: str) -> str:
        return f"generated_images/{candidate_id}.json"

    def _base_record(
        self,
        *,
        entity_key: str,
        candidate_id: str,
        positive_prompt: str,
        negative_prompt: str,
        status: str,
        elapsed_ms: int,
        fallback_used: bool,
        seed: int,
    ) -> dict[str, Any]:
        return {
            "entity_key": entity_key,
            "candidate_id": candidate_id,
            "modality": "image",
            "status": status,
            "generator": _GENERATOR,
            "model_name": _MODEL_NAME,
            "model_path": str(self.config.model_dir),
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "width": self.config.width,
            "height": self.config.height,
            "steps": self.config.steps,
            "guidance_scale": self.config.guidance_scale,
            "elapsed_ms": elapsed_ms,
            "fallback_used": fallback_used,
        }

    def _artifact(
        self,
        *,
        entity_key: str,
        candidate_id: str,
        image_bytes: bytes,
        metadata: dict[str, Any],
        model_call: dict[str, Any],
    ) -> GeneratedImageArtifact:
        return GeneratedImageArtifact(
            entity_key=entity_key,
            candidate_id=candidate_id,
            relative_image_path=self._relative_image_path(candidate_id),
            relative_metadata_path=self._relative_metadata_path(candidate_id),
            image_bytes=image_bytes,
            metadata=metadata,
            model_call=model_call,
        )

    def generate(
        self,
        entity_key: str,
        candidate_id: str,
        positive_prompt: str,
        negative_prompt: str,
    ) -> GeneratedImageArtifact:
        """Generate a PNG artifact or fail the fixed image-generation mainline."""

        try:
            return self._generate(entity_key, candidate_id, positive_prompt, negative_prompt)
        except Exception as exc:
            if self._cuda_oom_recovery is None or not is_cuda_oom(exc) or not self._cuda_oom_recovery():
                raise
        # Retry outside the exception handler, releasing the failed call's tensor frames.
        artifact = self._generate(entity_key, candidate_id, positive_prompt, negative_prompt)
        artifact.metadata["gpu_residency_fallback"] = "cuda_oom_stage_handoff"
        artifact.model_call["gpu_residency_fallback"] = "cuda_oom_stage_handoff"
        return artifact

    def _generate(self, entity_key, candidate_id, positive_prompt, negative_prompt):

        pipeline = self._get_pipeline()
        start_time = time.perf_counter()
        seed = _candidate_seed(self.config.seed, candidate_id)
        kwargs: dict[str, Any] = {
            "prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "width": self.config.width,
            "height": self.config.height,
            "num_inference_steps": self.config.steps,
            "guidance_scale": self.config.guidance_scale,
        }
        _attach_generator(kwargs, self.config, seed)
        try:
            result = pipeline(**kwargs)
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            metadata = self._base_record(
                entity_key=entity_key,
                candidate_id=candidate_id,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                status="generated",
                elapsed_ms=elapsed_ms,
                fallback_used=False,
                seed=seed,
            )
            model_call = dict(metadata)
            return self._artifact(
                entity_key=entity_key,
                candidate_id=candidate_id,
                image_bytes=_png_bytes(result.images[0]),
                metadata=metadata,
                model_call=model_call,
            )
        except Exception as exc:
            raise RuntimeError(
                f"SDXL generation failed for candidate {candidate_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def edit(self, entity_key, candidate_id, positive_prompt, negative_prompt, *,
             original_image_bytes, source_candidate_id, edit_region=None, text_edit_plan=None):
        """Reuse original pixels, optionally copying back only a localized edited region.

        Text is typeset without diffusion. A localized visual edit passes a real
        mask to the inpainting pipeline, reusing the installed four-channel SDXL
        weights. This is not a separately trained inpainting checkpoint.
        """
        from PIL import Image, ImageDraw
        if text_edit_plan is not None:
            from mmkgc.image_text_edit import render_text_edit, validate_text_plan
            plan = validate_text_plan(text_edit_plan)
            if plan["source_candidate_id"] != source_candidate_id:
                raise ValueError("text edit source does not match original pixels")
            start = time.perf_counter()
            image_bytes, audit = render_text_edit(original_image_bytes, plan)
            with Image.open(BytesIO(image_bytes)) as result:
                size = result.size
            metadata = self._base_record(entity_key=entity_key, candidate_id=candidate_id,
                positive_prompt=positive_prompt, negative_prompt=negative_prompt, status="generated",
                elapsed_ms=int((time.perf_counter() - start) * 1000), fallback_used=False,
                seed=_candidate_seed(self.config.seed, candidate_id))
            metadata.update(generator="source-bound-typesetter", model_name="pillow-truetype",
                generation_mode="source_bound_text_panel", steps=0, width=size[0], height=size[1],
                source_candidate_id=source_candidate_id,
                source_image_sha256=hashlib.sha256(original_image_bytes).hexdigest(),
                image_text_edit=plan, text_render_audit=audit, outside_edit_region_preserved=True)
            return self._artifact(entity_key=entity_key, candidate_id=candidate_id, image_bytes=image_bytes,
                                  metadata=metadata, model_call=dict(metadata))
        from mmkgc.image_edit_contract import validate_image_token_budget
        tokenizer_dirs = [str(Path(self.config.model_dir) / name) for name in ("tokenizer", "tokenizer_2")
                          if (Path(self.config.model_dir) / name).is_dir()]
        token_audit = validate_image_token_budget(positive_prompt, tokenizer_dirs)
        if edit_region is not None:
            from mmkgc.ranking.image_expression_review import validate_edit_region
            edit_region = validate_edit_region(edit_region)
        strength = self.config.reflection_strength
        if type(strength) not in {int, float} or not 0 < strength <= 1 or int(strength * self.config.steps) < 1:
            raise ValueError("reflection_strength must yield at least one denoising step")
        with Image.open(BytesIO(original_image_bytes)) as source:
            original = source.convert("RGB")
        if self._edit_pipeline is None:
            pipeline = self._get_pipeline()
            if self._edit_pipeline_factory is not None:
                self._edit_pipeline = self._edit_pipeline_factory(pipeline)
            else:
                from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLInpaintPipeline
                cls = StableDiffusionXLInpaintPipeline if edit_region is not None else StableDiffusionXLImg2ImgPipeline
                self._edit_pipeline = cls.from_pipe(pipeline)
            self._edit_pipeline_localized = edit_region is not None
        elif self._edit_pipeline_localized != (edit_region is not None):
            # A run may contain both localized and full-image visual edits.
            pipeline = self._get_pipeline()
            if self._edit_pipeline_factory is not None:
                self._edit_pipeline = self._edit_pipeline_factory(pipeline)
            else:
                from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLInpaintPipeline
                cls = StableDiffusionXLInpaintPipeline if edit_region is not None else StableDiffusionXLImg2ImgPipeline
                self._edit_pipeline = cls.from_pipe(pipeline)
            self._edit_pipeline_localized = edit_region is not None
        start = time.perf_counter()
        seed = _candidate_seed(self.config.seed, candidate_id)
        kwargs = {"prompt": positive_prompt, "negative_prompt": negative_prompt, "image": original,
                  "strength": strength, "num_inference_steps": self.config.steps,
                  "guidance_scale": self.config.guidance_scale}
        _attach_generator(kwargs, self.config, seed)
        mask = None
        if edit_region is not None:
            width, height = original.size
            import math
            box = (int(edit_region[0] * width), int(edit_region[1] * height),
                   math.ceil(edit_region[2] * width), math.ceil(edit_region[3] * height))
            mask = Image.new("L", original.size)
            ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
            kwargs.update(mask_image=mask, width=original.width, height=original.height)
        result = self._edit_pipeline(**kwargs).images[0].convert("RGB")
        if result.size != original.size:
            result = result.resize(original.size)
        if mask is not None:
            result = Image.composite(result, original, mask)
        metadata = self._base_record(entity_key=entity_key, candidate_id=candidate_id,
            positive_prompt=positive_prompt, negative_prompt=negative_prompt, status="generated",
            elapsed_ms=int((time.perf_counter() - start) * 1000), fallback_used=False, seed=seed)
        metadata.update(generation_mode="masked_inpaint_composite" if edit_region else "img2img",
            source_candidate_id=source_candidate_id, source_image_sha256=hashlib.sha256(original_image_bytes).hexdigest(),
            reflection_strength=strength, edit_region=edit_region, width=result.width, height=result.height,
            outside_edit_region_preserved=edit_region is not None)
        if token_audit:
            metadata["image_prompt_token_validation"] = token_audit
        return self._artifact(entity_key=entity_key, candidate_id=candidate_id, image_bytes=_png_bytes(result),
                              metadata=metadata, model_call=dict(metadata))
