"""Text-job image observations keep depicted subjects separate from the target entity."""
from __future__ import annotations

from copy import deepcopy
import json
import re
import unicodedata

from mmkgc.stages.modeling import KnowledgeResponseValidationError

CONTRACT = "text_image_observations_v2"
FIELDS = {"entity_profile", "image_match", "observations", "uncertain_aspects"}
WIRE_FIELDS = FIELDS - {"entity_profile"}


def response_schema():
    def obj(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}
    text = {"type": "string"}
    refs = {"type": "array", "items": text}
    return obj({
        "image_match": obj({"status": {"type": "string", "enum": ["matched", "mismatched", "uncertain"]},
                            "visible_title": text, "reason": text}),
        "observations": {"type": "array", "items": obj({"observed_subject": text, "relation": text,
                                                         "object": text, "evidence_refs": refs})},
        "uncertain_aspects": {"type": "array", "items": obj({"aspect": text, "reason": text})},
    })


def prompt_for_observations(prompt):
    marker = "INPUT_JSON:\n"
    if marker not in prompt:
        return prompt
    _, raw = prompt.split(marker, 1)
    source = json.loads(raw)
    target = source["entity"].get("source_label", source["entity"]["label"])
    originals = [item["evidence_id"] for item in source.get("evidence_catalog", [])
                 if item.get("representation") == "original_image"]
    payload = {key: source[key] for key in ("schema", "target_modality", "evidence_catalog", "image_modeling")
               if key in source}
    payload["target_name"] = target
    payload["image_observation_contract"] = CONTRACT
    payload["response_template"] = {
        "image_match": {"status": "uncertain", "visible_title": "", "reason": ""},
        "observations": [{"observed_subject": "", "relation": "", "object": "", "evidence_refs": originals}],
        "uncertain_aspects": []}
    return (
        "Inspect this original image and fill the JSON response_template with what is actually visible. "
        "Return only the filled template object, never input metadata or a response_template wrapper. "
        "For image_match: matched means readable identifying "
        "text matches the target; mismatched means it identifies a different work; otherwise uncertain. "
        "Copy readable identifying text into visible_title; explain your actual visual basis in reason. "
        "If no identifying text is visible, use uncertain, visible_title empty, and explain that in reason. "
        "Uncertain identity still allows useful neutral observations. For a mismatched work use observations: []. "
        "Each observation describes its own depicted subject, e.g. a person on the left or the poster text. "
        "Keep visible clothing, hair, objects, actions and readable text. A film cannot wear a shirt. "
        "Do not infer names from faces or use E1/E2 as first/second person labels. Do not infer biography, "
        "occupation, nationality or film credits. Readable credits are attributed poster text. "
        "Cite the supporting original image ID in evidence_refs; I/D/S are evidence IDs, never people or objects. "
        "Descriptions are fallible; inspect the attached image to correct them. No outside facts or required "
        "fact count. Empty observations are allowed with a specific reason. Return the three JSON fields only.\n"
        + marker + json.dumps(payload, ensure_ascii=False))


def _title(value):
    value = re.sub(r"\([^)]*\)", "", unicodedata.normalize("NFKC", value)).casefold()
    return " ".join(re.findall(r"\w+", value))


def observation_response(inputs, response, bindings):
    """Validate the model's observation structure, then bind it to source triples for existing stages."""
    if not isinstance(response, dict) or set(response) not in (FIELDS, WIRE_FIELDS):
        raise KnowledgeResponseValidationError([{"code": "invalid_response_fields", "path": "",
            "message": "Return exactly image_match, observations and uncertain_aspects"}])
    value = deepcopy(response)
    errors = []

    def error(code, path, message):
        errors.append({"code": code, "path": path, "message": message})

    target = inputs["entity"]["label"]
    profile = value.get("entity_profile", {"primary_type": "entity", "core_identity": target, "evidence_refs": []})
    if isinstance(profile, dict) and bindings:
        profile = bindings.decode_response({"entity_profile": profile})["entity_profile"]
    if (not isinstance(profile, dict) or set(profile) != {"primary_type", "core_identity", "evidence_refs"}
            or any(not isinstance(profile.get(key), str) or not profile[key].strip()
                   for key in ("primary_type", "core_identity"))):
        error("invalid_profile", "/entity_profile", "Provide the supported type, exact target identity and evidence_refs")
    elif _title(profile["core_identity"]) == _title(target):
        profile["core_identity"] = target
    else:
        error("profile_target_mismatch", "/entity_profile", "Keep the supplied target identity; report another title in image_match")
    match = value["image_match"]
    if (not isinstance(match, dict) or set(match) != {"status", "visible_title", "reason"}
            or not isinstance(match.get("status"), str) or match["status"] not in {"matched", "mismatched", "uncertain"}
            or not isinstance(match.get("visible_title"), str)
            or not isinstance(match.get("reason"), str) or not match["reason"].strip()):
        error("invalid_image_match", "/image_match", "Provide status matched/mismatched/uncertain, literal visible_title and reason")
    elif match["status"] == "matched" and _title(match["visible_title"]) != _title(target):
        error("unproven_image_match", "/image_match", "Matched needs the readable target name/title; otherwise choose uncertain or mismatched")
    elif match["status"] == "matched" and not re.search(
            r"\b(text|title|name|read\w*|print\w*|letter\w*|caption|inscription|word\w*|logo|poster)\b",
            match["reason"], re.IGNORECASE):
        error("unproven_image_match", "/image_match", "Describe actual readable identifying text; a person's appearance is not identity evidence")
    elif match["status"] == "mismatched" and (not match["visible_title"].strip()
                                              or _title(match["visible_title"]) == _title(target)):
        error("unproven_image_mismatch", "/image_match", "Mismatch needs a different readable title/name; otherwise choose uncertain")
    elif match["reason"].strip().casefold() in {"brief visible basis or uncertainty", "brief visible basis", "reason"}:
        error("placeholder_image_reason", "/image_match", "Explain the actual visible evidence; do not copy template instructions")
    observations = value["observations"]
    if not isinstance(observations, list):
        error("invalid_observations", "/observations", "Return an observation list; [] is valid")
        observations = []
    excluded = deepcopy(observations) if isinstance(match, dict) and match.get("status") == "mismatched" else []
    if excluded:
        # Once a different identifying title has been established, none of its
        # rows are positive evidence for this target, regardless of row shape.
        observations = []
    accepted, accepted_indices = [], []
    for index, observation in enumerate(observations):
        path = f"/observations/{index}"
        if (not isinstance(observation, dict)
                or set(observation) != {"observed_subject", "relation", "object", "evidence_refs"}
                or any(not isinstance(observation.get(key), str) or not observation[key].strip()
                       for key in ("observed_subject", "relation", "object"))):
            error("invalid_observation", path, "Provide observed_subject, relation, object and evidence_refs")
            continue
        observation = deepcopy(observation)
        for field in ("observed_subject", "object"):
            word = observation[field]
            short = bindings.normalized(word) if bindings else word
            if bindings and short == "E0":
                observation[field] = bindings.entities[short]
            elif re.fullmatch(r"[EIFDS]\d+", short):
                error("evidence_id_as_entity" if short[:1] in "IFDS" else "unknown_entity_id", path,
                      f"{field}={short} is not a depicted subject/value; use a descriptive phrase or withdraw this observation")
        if bindings:
            observation["evidence_refs"] = bindings._references(observation["evidence_refs"], bindings.evidence)
        rel = re.sub(r"([a-z])([A-Z])", r"\1 \2", observation["relation"]).casefold()
        if (re.search(r"\b(acted ?in|actor in|actress in|has actor|has artist|created|directed|plays ?for|affiliat\w*|"
                      r"occupation|nationality|born|married|starred in)\b", rel.replace("_", " "))
                and not re.search(r"text|credit|caption|inscription|reads", rel)):
            error("unsupported_image_inference", path,
                  "Do not infer identity/biography from a face; describe visible details or attributed readable credit text")
        if observation["observed_subject"] == target and re.search(r"wear|hair|cloth|pose|standing|smil", rel):
            error("unresolved_depicted_subject", path,
                  "Use the actual depicted person as observed_subject; do not assign appearance directly to the target entity")
        accepted.append(observation)
        accepted_indices.append(index)
    if isinstance(match, dict) and match.get("status") != "matched":
        profile = {"primary_type": "entity", "core_identity": target, "evidence_refs": []}
    gaps = value["uncertain_aspects"]
    if isinstance(match, dict) and match.get("status") != "matched" and isinstance(gaps, list) and match.get("reason"):
        gaps.append({"aspect": "image_target_match", "reason": match["reason"]})
    triples = [compiled_triple(target, item) for item in accepted]
    canonical = {"entity_profile": profile, "extracted_triples": triples, "uncertain_aspects": gaps}
    from mmkgc.stages.triples import triple_response_errors
    # Report observation pointers to the model, not internal compilation details.
    for issue in triple_response_errors(inputs, canonical):
        issue = deepcopy(issue)
        pointer = re.match(r"/extracted_triples/(\d+)(.*)", issue["path"])
        if pointer:
            issue["path"] = f"/observations/{accepted_indices[int(pointer[1])]}{pointer[2]}"
        errors.append(issue)
    if errors:
        raise KnowledgeResponseValidationError(errors)
    if match["status"] == "mismatched":
        canonical["extracted_triples"] = []
        accepted = []
    return canonical, {"image_match": deepcopy(match), "observations": accepted,
                       "excluded_observations": excluded}


def compiled_triple(target, observation):
    return {"subject": target, "relation": "image depicts: " + observation["observed_subject"] + " / " + observation["relation"],
            "object": observation["object"], "evidence_refs": deepcopy(observation["evidence_refs"])}


def annotation_for(fact, inputs, audit):
    target = inputs["entity"]["label"]
    matches = []
    for item in audit.get("observations", []):
        compiled = compiled_triple(target, item)
        if all(fact.get(key) == compiled[key] for key in ("subject", "relation", "object")):
            matches.append(item)
    if not matches:
        return None
    return {**deepcopy(matches[0]), "evidence_refs": sorted({ref for item in matches for ref in item["evidence_refs"]})}


def empty_response(inputs, reason):
    return {"entity_profile": {"primary_type": "entity", "core_identity": inputs["entity"]["label"], "evidence_refs": []},
            "extracted_triples": [], "uncertain_aspects": [{"aspect": "image_extraction", "reason": reason}]}


def identity_review_needed(inputs, response):
    """A conflicting title in either perception pass needs a focused reinspection."""
    match = response.get("image_match")
    if isinstance(match, dict) and match.get("status") == "mismatched":
        return True
    target = _title(inputs["entity"]["label"])
    for source in inputs.get("evidence_catalog", []):
        if source.get("modality") != "image" or not isinstance(source.get("content"), str):
            continue
        titles = re.findall(r'\b(?:titled?|film|movie)\s+(?:is\s+|called\s+)?["“]([^"”\n]+)["”]',
                            source["content"], flags=re.IGNORECASE)
        titles += [match[2] for match in re.finditer(
            r'\btitle\b([^\.\n"]{0,70})["“]([^"”\n]+)["”]', source["content"], flags=re.IGNORECASE)
            if not re.search(r'tagline|cast|credit', match[1], flags=re.IGNORECASE)]
        if any(_title(title) and _title(title) != target for title in titles):
            return True
    return False


def foreign_title_hint(inputs):
    """A description's explicit language cue warrants caution, not positive identity proof."""
    for source in inputs.get("evidence_catalog", []):
        text = source.get("content")
        if source.get("modality") != "image" or not isinstance(text, str):
            continue
        if re.search(r"\b(?:title|text|poster)\b[^.\n]{0,100}\bin\s+(?:the\s+)?(?:Italian|French|"
                     r"Spanish|Portuguese|German|Dutch|Malayalam|Hindi|Tamil|Telugu|Arabic|Chinese|"
                     r"Japanese|Korean|Russian|Turkish|Persian|Bengali|Thai|Greek)\b", text, re.IGNORECASE):
            return True
    return False


def recover_observations(inputs, draft, bindings, reason):
    """Retain independently valid observations; never manufacture a visual claim."""
    target = inputs["entity"]["label"]
    conservative = {"entity_profile": {"primary_type": "entity", "core_identity": target, "evidence_refs": []},
                    "image_match": {"status": "uncertain", "visible_title": "", "reason": reason},
                    "observations": [], "uncertain_aspects": []}
    draft = draft if isinstance(draft, dict) else {}
    candidate = {**conservative, "image_match": deepcopy(draft.get("image_match"))}
    try:
        observation_response(inputs, candidate, bindings)
        conservative["image_match"] = candidate["image_match"]
    except KnowledgeResponseValidationError:
        pass
    rejected, kept = [], []
    rows = draft.get("observations", [])
    for index, row in enumerate(rows if isinstance(rows, list) else []):
        try:
            if conservative["image_match"]["status"] == "mismatched":
                raise KnowledgeResponseValidationError([{"code": "image_target_mismatch", "path": "",
                    "message": conservative["image_match"]["reason"]}])
            observation_response(inputs, {**conservative, "observations": [row]}, bindings)
            kept.append(row)
        except KnowledgeResponseValidationError as exc:
            rejected.append({"index": index, "observation": deepcopy(row), "errors": deepcopy(exc.errors)})
    canonical, audit = observation_response(inputs, {**conservative, "observations": kept}, bindings)
    canonical["uncertain_aspects"].append({"aspect": "partial_image_extraction", "reason": reason})
    audit.update(status="partial", excluded_observations=rejected, recovery_reason=reason)
    return canonical, audit
