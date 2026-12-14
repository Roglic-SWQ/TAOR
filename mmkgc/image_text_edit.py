"""Source-bound text edits and deterministic, auditable raster typography.

The panel is an illustrative annotation, never a restored authentic document.
Recognition and the paired visual review remain separate acceptance checks.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import unicodedata

VERSION = "source_bound_image_text_v1"
OCR_VERSION = "image_text_transcription_v1"
MAX_EDITS = 4


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", str(text)).casefold(), re.UNICODE)


def contains_text(actual, expected):
    """Ignore case, whitespace and typography, but never accept partial words."""
    actual, expected = words(actual), words(expected)
    return bool(expected) and any(actual[i:i + len(expected)] == expected
                                  for i in range(len(actual) - len(expected) + 1))


def exact_text(actual, expected):
    return bool(words(expected)) and words(actual) == words(expected)


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def validate_text_plan(plan):
    from mmkgc.ranking.image_expression_review import validate_edit_region
    fields = {"version", "source_candidate_id", "edits", "annotation_scope"}
    if not isinstance(plan, Mapping) or set(plan) != fields or plan["version"] != VERSION:
        raise ValueError("invalid image text edit plan")
    if not isinstance(plan["source_candidate_id"], str) or not plan["source_candidate_id"].strip():
        raise ValueError("text edit requires source_candidate_id")
    if plan["annotation_scope"] != "source_illustration_only":
        raise ValueError("generated lettering cannot certify identity or historical authenticity")
    edits = plan["edits"]
    if not isinstance(edits, (list, tuple)) or not 1 <= len(edits) <= MAX_EDITS:
        raise ValueError("text edit requires one to four bounded regions")
    result = {**dict(plan), "edits": []}
    required = {"check_id", "fact_id", "expected", "evidence_refs", "source_quote", "text",
                "region", "operation", "confidence", "reason"}
    for edit in edits:
        if not isinstance(edit, Mapping) or set(edit) != required:
            raise ValueError("invalid text edit region fields")
        row = deepcopy(dict(edit))
        for key in ("check_id", "fact_id", "expected", "source_quote", "text", "reason"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError("text edit needs nonempty " + key)
        if len(row["text"]) > 160 or "\n" in row["text"] or not row["text"].isprintable():
            raise ValueError("text edit wording must be a short single line")
        # Text must be in the source, allowing only the grammatical connector BY.
        printed = words(row["text"])
        source = words(row["source_quote"])
        role_credit = (len(printed) > 2 and printed[1] == "by" and printed[0] in source
                       and contains_text(row["source_quote"], " ".join(printed[2:])))
        if not printed or not (contains_text(row["source_quote"], row["text"]) or role_credit):
            raise ValueError("printed wording introduces source-absent text")
        refs = row["evidence_refs"]
        if not isinstance(refs, (list, tuple)) or not refs or any(not isinstance(r, str) or not r for r in refs):
            raise ValueError("text edit requires evidence_refs")
        if len(set(refs)) != len(refs):
            raise ValueError("duplicate text edit sources")
        row["evidence_refs"] = list(refs)
        if (type(row["confidence"]) not in {float, int} or not math.isfinite(row["confidence"])
                or not .8 <= row["confidence"] <= 1):
            raise ValueError("uncertain text edit layout")
        if row["operation"] not in {"add", "replace"}:
            raise ValueError("text edit operation must be add or replace")
        row["region"] = validate_edit_region(row["region"])
        for previous in result["edits"]:
            a, b = previous["region"], row["region"]
            if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
                raise ValueError("text edit regions overlap")
        result["edits"].append(row)
    return result


def pixel_box(region, size):
    width, height = size
    return (int(region[0] * width), int(region[1] * height),
            min(width, math.ceil(region[2] * width)), min(height, math.ceil(region[3] * height)))


def _font_path():
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        if Path(path).is_file():
            return path
    raise RuntimeError("text reflection needs a TrueType font (DejaVu Sans or Liberation Sans)")


def render_text_edit(original_bytes, plan):
    """Cover the approved region with an opaque panel, then typeset exact text.

    A complete panel removes old malformed lettering without estimating glyph
    shapes. Its visual acceptability is decided by the paired judge, not here.
    """
    from PIL import Image, ImageDraw, ImageFont, ImageStat
    plan = validate_text_plan(plan)
    with Image.open(BytesIO(original_bytes)) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    rendered = []
    for edit in plan["edits"]:
        box = pixel_box(edit["region"], image.size)
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        padding = max(3, round(min(width, height) * .12))
        font = None
        for size in range(min(96, height - 2 * padding), 13, -1):
            trial = ImageFont.truetype(_font_path(), size)
            bounds = draw.textbbox((0, 0), edit["text"], font=trial)
            if bounds[2] - bounds[0] <= width - 2 * padding and bounds[3] - bounds[1] <= height - 2 * padding:
                font = trial
                break
        if font is None:
            raise ValueError("text edit region is too small for readable complete wording")
        missing = font.getmask("\uffff")
        missing_signature = (missing.size, bytes(missing))
        for character in edit["text"]:
            glyph = font.getmask(character)
            if not character.isspace() and (glyph.size, bytes(glyph)) == missing_signature:
                raise ValueError("font cannot render a character in the required text")
        # Sample the region boundary to avoid taking old central glyphs as ink.
        border = Image.new("RGB", (max(1, 2 * width + 2 * height), 1))
        samples = ([image.getpixel((x, top)) for x in range(left, right)] +
                   [image.getpixel((x, bottom - 1)) for x in range(left, right)] +
                   [image.getpixel((left, y)) for y in range(top, bottom)] +
                   [image.getpixel((right - 1, y)) for y in range(top, bottom)])
        border.putdata(samples)
        background = tuple(int(v) for v in ImageStat.Stat(border).median)
        luminance = sum(v * w for v, w in zip(background, (.2126, .7152, .0722)))
        foreground = (0, 0, 0) if luminance >= 128 else (255, 255, 255)
        draw.rectangle((left, top, right - 1, bottom - 1), fill=background)
        x = left + (width - (bounds[2] - bounds[0])) / 2 - bounds[0]
        y = top + (height - (bounds[3] - bounds[1])) / 2 - bounds[1]
        draw.text((round(x), round(y)), edit["text"], font=font, fill=foreground)
        rendered.append({"check_id": edit["check_id"], "text": edit["text"], "pixel_box": list(box),
                         "font_size": font.size, "background": list(background),
                         "cleanup_mode": "opaque_annotation_panel"})
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), {"version": VERSION, "plan_sha256": plan_digest(plan),
        "annotation_scope": "source_illustration_only", "rendered_regions": rendered,
        "outside_edit_region_preserved": True}


def text_verification_failure(candidate):
    """A good paired judgment cannot bypass failed or missing text recognition."""
    plan = candidate.get("image_text_edit")
    if not plan:
        return None
    try:
        plan = validate_text_plan(plan)
    except (ValueError, TypeError):
        return "text_edit_plan_invalid"
    audit = candidate.get("image_text_verification") or {}
    if not isinstance(audit, Mapping):
        return "text_verification_unavailable"
    if (audit.get("version") != OCR_VERSION or audit.get("candidate_id") != candidate.get("candidate_id")
            or audit.get("source_candidate_id") != candidate.get("source_candidate_id")
            or plan["source_candidate_id"] != candidate.get("source_candidate_id")
            or audit.get("plan_sha256") != plan_digest(plan)):
        return "text_verification_unavailable"
    checks = audit.get("checks") or []
    if not isinstance(checks, (list, tuple)) or len(checks) != len(plan["edits"]):
        return "text_verification_incomplete"
    for check, edit in zip(checks, plan["edits"]):
        if not isinstance(check, Mapping):
            return "text_verification_incomplete"
        confidence = check.get("confidence")
        if (check.get("check_id") != edit["check_id"] or check.get("expected") != edit["text"]
                or check.get("region") != edit["region"] or type(confidence) not in {int, float}
                or not math.isfinite(confidence) or not .8 <= confidence <= 1
                or not exact_text(check.get("transcription", ""), edit["text"])):
            return "text_wording_not_verified"
    return None if audit.get("status") == "passed" else "text_wording_not_verified"
