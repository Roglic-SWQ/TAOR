"""Text-job-only context budgeting; original pixels and source IDs are preserved."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import math
import os
from pathlib import Path


class TextContextOverflow(ValueError):
    pass


@lru_cache(maxsize=2)
def _local_tokenizer(model_dir):
    from tokenizers import Tokenizer
    path = Path(model_dir) / "tokenizer.json"
    return Tokenizer.from_file(str(path)) if path.is_file() else None


class TextContextBudget:
    def __init__(self, model_dir=None, *, max_context=None):
        candidates = [Path.cwd() / "Qwen/Qwen2-VL-7B-Instruct",
                      *(parent / "Qwen/Qwen2-VL-7B-Instruct" for parent in Path(__file__).resolve().parents)]
        self.model_dir = Path(model_dir or os.environ.get("QWEN_MODEL_DIR") or
                              next((path for path in candidates if (path / "tokenizer.json").is_file()), candidates[0]))
        self.max_context = int(max_context or os.environ.get("MMKGC_TEXT_MAX_MODEL_LEN")
                               or os.environ.get("QWEN_MAX_MODEL_LEN", "12288"))
        self.min_output, self.repair_reserve, self.safety = 512, 1024, 192
        preprocessor = self.model_dir / "preprocessor_config.json"
        self.vision = json.loads(preprocessor.read_text()) if preprocessor.is_file() else {}

    def estimate(self, prompt, sources):
        tokenizer = _local_tokenizer(str(self.model_dir))
        # The fallback is deliberately conservative and never downloads files.
        text_tokens = len(tokenizer.encode(prompt).ids) if tokenizer else len(prompt.encode("utf-8"))
        image_tokens = 0
        for source in sources:
            if source.modality != "image":
                raise TextContextOverflow("Text image budget does not estimate audio/video; retain the original media path")
            with source.image.open_pil() as image:
                width, height = image.size
            factor = int(self.vision.get("patch_size", 14)) * int(self.vision.get("merge_size", 2))
            minimum = self.vision.get("min_pixels", 3136)
            maximum = self.vision.get("max_pixels", 12845056)
            h, w = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
            if h * w > maximum:
                scale = math.sqrt(height * width / maximum)
                h, w = max(factor, math.floor(height / scale / factor) * factor), max(factor, math.floor(width / scale / factor) * factor)
            elif h * w < minimum:
                scale = math.sqrt(minimum / (height * width))
                h, w = math.ceil(height * scale / factor) * factor, math.ceil(width * scale / factor) * factor
            image_tokens += h * w // factor ** 2 + 8
        return {"text_tokens": text_tokens, "image_tokens": image_tokens,
                "estimated_input_tokens": text_tokens + image_tokens + self.safety,
                "max_context": self.max_context, "tokenizer": "local" if tokenizer else "utf8_byte_upper_bound"}

    def output_limit(self, audit, *, repairing=False):
        available = self.max_context - audit["estimated_input_tokens"]
        reserve = 0 if repairing else self.repair_reserve
        if available < self.min_output + reserve:
            raise TextContextOverflow("Text Stage 1 context budget exceeded: " + json.dumps(audit)
                                      + "; split originals into smaller batches; no source was clipped")
        return max(self.min_output, available - reserve)


def compact_stage1_prompt(prompt):
    """Remove duplicate packaging and bound graph examples, never source observations."""
    marker = "INPUT_JSON:\n"
    if marker not in prompt:
        return prompt
    prefix, raw = prompt.split(marker, 1)
    try:
        payload = json.loads(raw)
    except ValueError:
        return prompt
    task = deepcopy(payload)
    source = task.get("source_input", task)
    if not isinstance(source, dict):
        return prompt
    if source.get("schema") not in {"grounded_triples_v1", "grounded_triples_v2"}:
        return prompt
    # Graph facts remain complete in deterministic inputs. These examples are
    # identity context only; extraction is exclusively from source observations.
    image_extraction = bool(source.get("image_modeling"))
    examples = [] if image_extraction else source.get("fact_candidates", [])[:4]
    refs = {ref for fact in examples for ref in fact.get("evidence_refs", [])}
    source["fact_candidates"] = [{key: fact[key] for key in ("fact_id", "subject", "relation", "object", "direction", "evidence_refs")
                                   if key in fact} for fact in examples]
    kept = [item for item in source.get("evidence_catalog", [])
            if item.get("source") == "existing_modality" or item.get("evidence_id") in refs
            and item.get("source") == "stage0_kg"]
    source["evidence_catalog"] = [{key: item[key] for key in (
        "evidence_id", "source", "modality", "representation", "content", "original_image_ref", "original_media_ref")
        if key in item} for item in kept]
    visible_refs = {item["evidence_id"] for item in source["evidence_catalog"]}
    for fact in source["fact_candidates"]:
        fact["evidence_refs"] = [ref for ref in fact.get("evidence_refs", []) if ref in visible_refs]
    # Each full description already exists in evidence_catalog. Original images
    # are attached with their IDs, so paths and a second copy are unnecessary.
    context = source.get("existing_modalities", {})
    for field in ("image_summaries", "image_summary", "image_paths", "image"):
        context.pop(field, None)
    source.pop("source_inputs", None)
    if image_extraction:
        from mmkgc.text_completion.image_facts import IMAGE_FACT_POLICY
        # Neither graph neighbours nor their descriptions may supply a visual
        # claim. The unmodified catalogue is merged by apply_triple_response.
        source["entity"] = {key: value for key, value in source.get("entity", {}).items()
                            if key in {"entity_key", "label"}}
        source.pop("graph_relation_counts", None)
        source["image_fact_policy"] = IMAGE_FACT_POLICY
        source["extraction_instruction"] = (
            "Extract independently from the attached originals and their fallible descriptions. "
            "No agreement with graph facts is required. Record complementary visible observations "
            "for each image; do not infer film credits or biography from a portrait. Preserve "
            "readable text as attributed text. Scope hair, clothing, pose and background to the "
            "supplied view, not permanent entity attributes. Explain an image with no useful facts "
            "in uncertain_aspects. There is no required number of facts.")
    modeling = source.get("image_modeling", {})
    for entry in modeling.get("images", [modeling] if modeling else []):
        for field in ("description", "original_image", "description_model_call_ref"):
            entry.pop(field, None)
    source["graph_example_policy"] = ("graph hidden from image extraction; complete graph preserved by program"
                                      if image_extraction else
                                      "bounded identity examples; complete graph preserved by program; never re-extract graph facts")
    return prefix + marker + json.dumps(task, ensure_ascii=False)
