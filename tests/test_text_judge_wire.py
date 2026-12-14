"""Compact transport must preserve scoring, scope safety and bounded repairs."""
from copy import deepcopy
import json

from jsonschema import Draft202012Validator
import pytest

from mmkgc.observation import validate_verification_targets
from mmkgc.ranking import text_judge_contract, text_judge_wire
from mmkgc.ranking.scorers.gpt4omini_judge import (
    GPT4OMiniJudgeParseError, GPT4OMiniRankingJudge, build_text_judge_prompt, _rubric_response_schema,
)
from test_judge_rubrics import Client
from test_text_judge_scope import assertion, fixture, graph_fact, image_fact


def wire_payload(payload):
    """Encode actual canonical test observations without changing their decisions."""
    quotes, ids = [], {}

    def ref(text):
        text = text.removeprefix("text:").strip()
        if text not in ids:
            ids[text] = "q" + str(len(ids) + 1)
            quotes.append({"id": ids[text], "text": text})
        return ids[text]

    scores = deepcopy(payload["scores"])
    for entry in scores.values():
        entry["evidence"] = [ref(x) for x in entry["evidence"]]
    checks = []
    for entry in payload["observation"]["fact_checks"]:
        item = {k: deepcopy(entry[k]) for k in ("check_id", "status", "assertion", "confidence", "reason")}
        if item["assertion"] is not None:
            item["assertion"]["quote_ref"] = ref(item["assertion"].pop("quote"))
        checks.append(item)
    conflicts = [{"quote_ref": ref(x["claim"]), "context_refs": [e.removeprefix("context:")
        for e in x["evidence"] if e.startswith("context:")], "confidence": x["confidence"], "reason": x["reason"]}
        for x in payload["observation"]["unsupported_claims"]]
    result = {"quotes": quotes, "scores": scores, "fact_checks": checks, "unsupported_claims": conflicts,
        "unverified_additions": [{"quote_ref": ref(x["claim"]), "reason": x["reason"]} for x in payload["unverified_additions"]],
        "repair_suggestions": [{"check_ids": [c["check_id"] for c in payload["observation"]["fact_checks"]],
                                "suggestion": item["suggestion"]} for item in payload["repair_suggestions"]]}
    if "repair_checks" in payload["observation"]:
        result["repair_checks"] = [{k: deepcopy(x[k]) for k in ("issue_id", "status", "confidence", "reason")} |
            {"evidence": [ref(e) for e in x["evidence"]]} for x in payload["observation"]["repair_checks"]]
    return result


def scene():
    text = "Carey Wilson created Empty Hands."
    return fixture(text, observed=assertion(text, "Carey Wilson", "Empty Hands"))


def run(payload, *responses):
    context, candidate, _ = scene()
    client = Client(payload, *responses)
    return GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate), client


def test_compact_protocol_expands_into_existing_scores_and_observations():
    context, candidate, canonical = scene()
    wire = wire_payload(canonical)
    result, client = run(wire)
    Draft202012Validator(client.calls[0][1]).validate(wire)
    assert result.score.normalized_score == 1
    assert result.observation["fact_checks"][0]["assertion"] == canonical["observation"]["fact_checks"][0]["assertion"]
    assert result.score.details["text_judge_wire_version"] == text_judge_wire.WIRE_VERSION
    assert len(wire["quotes"]) == 1


def test_schema_uses_one_shared_shape_and_only_ids_grow_with_fact_count():
    _, candidate, _ = scene()
    targets = candidate["verification_targets"]
    many = [dict(targets[0], check_id="check:" + str(i)) for i in range(25)]
    schema = text_judge_wire.response_schema(many)
    item = schema["properties"]["fact_checks"]["items"]
    assert "anyOf" not in item
    assert len(json.dumps(schema)) - len(json.dumps(text_judge_wire.response_schema(targets))) < 600
    canonical_item = _rubric_response_schema(many, "text")["properties"]["observation"]["properties"]["fact_checks"]["items"]
    assert "anyOf" not in canonical_item and "assertion" in canonical_item["required"]


def test_single_fact_table_preserves_qualifiers_passages_views_and_local_targets():
    fact = image_fact()
    fact.update(qualifiers={"date": "1999-2001", "negated": False},
                evidence=["A complete qualified source passage."], confidence=.6)
    context, candidate, _ = fixture("A person is depicted.", fact=fact)
    original = deepcopy(candidate["verification_targets"])
    request = json.loads(build_text_judge_prompt(context, candidate, use_rubrics=True).split("INPUT_JSON:\n")[1])
    table = request["EVIDENCE_BUNDLE"]["facts"]
    assert len(table) == 1
    assert table["mf:1"]["qualifiers"] == fact["qualifiers"]
    assert table["mf:1"]["evidence"] == fact["evidence"]
    assert table["mf:1"]["observation_scope"] == fact["observation_scope"]
    assert "subject" not in request["CHECK_TARGETS"][0]
    assert validate_verification_targets(text_judge_wire.expand_targets(request)) == original
    assert candidate["verification_targets"] == original


def test_same_fact_multiple_requirements_keep_each_source_boundary():
    _, candidate, _ = scene()
    a = candidate["verification_targets"][0]
    b = dict(a, check_id="check:2", claim="Carey Wilson's creation relation must be stated.", evidence_refs=["kg:2"])
    bundle, checks = text_judge_wire.compact_evidence({"relation_facts": [graph_fact()]}, [a, b])
    expanded = validate_verification_targets(text_judge_wire.expand_targets({"EVIDENCE_BUNDLE": bundle, "CHECK_TARGETS": checks}))
    assert expanded == [a, b]


@pytest.mark.parametrize("mutation", ["duplicate", "omitted", "unknown", "invalid_mode", "scope", "participant", "wrong_image"])
def test_compact_transport_does_not_weaken_existing_semantic_checks(mutation):
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    check = wire["fact_checks"][0]
    if mutation == "duplicate": wire["fact_checks"].append(deepcopy(check))
    elif mutation == "omitted": wire["fact_checks"] = []
    elif mutation == "unknown": check["check_id"] = "other"
    elif mutation == "invalid_mode": check["verification_mode"] = "appearance_only"
    elif mutation == "scope": check["assertion"]["scope"] = "supplied_image"
    elif mutation == "participant": check["assertion"]["object"]["text"] = "not present"
    elif mutation == "wrong_image": check["assertion"]["original_image_refs"] = ["other:image"]
    with pytest.raises(GPT4OMiniJudgeParseError): run(wire, wire, wire)


@pytest.mark.parametrize("quote", ["carey wilson created empty hands.", "Carey   Wilson created Empty Hands."])
def test_unique_format_only_quote_recovery_still_works(quote):
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["quotes"][0]["text"] = quote
    result, client = run(wire)
    assert len(client.calls) == 1
    assert result.observation["fact_checks"][0]["assertion"]["quote"] == "Carey Wilson created Empty Hands."
    assert result.score.details["assertion_quote_normalizations"]


@pytest.mark.parametrize("quote", ["Carey Wilson did not create Empty Hands.", "Carey Wilson, created Empty Hands.", "Carey Wilson created Empty Hands in 1990."])
def test_semantically_changed_or_punctuation_deleted_quotes_are_rejected(quote):
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["quotes"][0]["text"] = quote
    with pytest.raises(GPT4OMiniJudgeParseError): run(wire, wire)


def test_unknown_score_evidence_id_gets_a_small_field_correction_then_full_validation():
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["scores"]["entity_semantics"]["evidence"] = ["q999"]
    patch = {"action": "patch", "evidence_updates": {"entity_semantics": ["q1"]}}
    result, client = run(wire, patch)
    assert len(client.calls) == 2 and "FIELD_CORRECTION" in client.calls[1][0]
    assert set(client.calls[1][1]["properties"]) == {"action", "evidence_updates"}
    assert result.score.normalized_score == 1


def test_bad_semantics_after_field_correction_require_full_reassessment():
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["scores"]["entity_semantics"]["evidence"] = ["q999"]
    wire["fact_checks"][0]["assertion"]["scope_match"] = False
    patch = {"action": "patch", "evidence_updates": {"entity_semantics": ["q1"]}}
    client = Client(wire, patch, wire_payload(canonical))
    context, candidate, _ = scene()
    with pytest.raises(GPT4OMiniJudgeParseError) as exc:
        GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert len(client.calls) == 2
    assert exc.value.details['contract_repair_retries'] == 1
    assert 'supported requires' in exc.value.details['validation_attempts'][-1]['error']


def test_field_correction_cannot_change_a_score_or_semantic_decision():
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["scores"]["entity_semantics"]["evidence"] = ["q999"]
    patch = {"action": "patch", "evidence_updates": {"entity_semantics": ["q1"]}, "scores": {"entity_semantics": 0}}
    context, candidate, _ = scene()
    client = Client(wire, patch, wire_payload(canonical))
    with pytest.raises(GPT4OMiniJudgeParseError):
        GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert len(client.calls) == 2


def test_judge_can_decline_field_correction_and_request_semantic_reassessment():
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["scores"]["entity_semantics"]["evidence"] = ["q999"]
    patch = {"action": "rejudge", "evidence_updates": {"entity_semantics": []}}
    context, candidate, _ = scene()
    client = Client(wire, patch, wire_payload(canonical))
    with pytest.raises(GPT4OMiniJudgeParseError):
        GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert len(client.calls) == 2


def test_prefix_spacing_and_case_are_fixed_locally_without_a_judge_request():
    _, _, canonical = scene()
    for item in canonical["scores"].values():
        item["evidence"] = ["  TEXT : Carey Wilson created Empty Hands."]
    result, client = run(canonical)
    assert len(client.calls) == 1
    assert list(result.score.details["rubric_scores"]["entity_semantics"]["evidence"]) == ["text: Carey Wilson created Empty Hands."]


def test_duplicate_quote_ids_cannot_rebind_existing_evidence():
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["quotes"].append({"id": "q1", "text": "Empty Hands"})
    with pytest.raises(GPT4OMiniJudgeParseError): run(wire, wire)


def test_quoted_image_authorship_remains_missing_work_relation_and_unverified_addition():
    text = "The image is created by Carey Wilson."
    context, candidate, canonical = fixture(text, status="missing", values=(2, None, 1, 4), observed=assertion(
        text, "Carey Wilson", "The image", object_ref="supplied_image", scope="supplied_image", participants=False, scope_match=False))
    canonical["unverified_additions"] = [{"claim": text, "evidence": ["text: " + text], "reason": "No image authorship evidence."}]
    client = Client(wire_payload(canonical))
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert result.observation["fact_checks"][0]["status"] == "missing"
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] is None
    assert result.score.details["unverified_additions"][0]["claim"] == text
    assert result.observation["unsupported_claims"] == []


def test_empty_fact_scope_is_unassessable_without_inventing_a_check():
    context, candidate, canonical = scene()
    candidate["verification_targets"] = []
    canonical["observation"]["fact_checks"] = []
    canonical["scores"]["verified_fact_consistency"]["score"] = None
    wire = wire_payload(canonical)
    client = Client(wire)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert result.observation["fact_checks"] == []
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] is None


def test_missing_fact_uses_model_absence_explanation_without_fabricating_a_quote():
    context, candidate, canonical = scene()
    canonical["observation"]["fact_checks"][0].update(
        status="missing", assertion=None, reason="The text does not state the required authorship relation.")
    canonical["scores"]["verified_fact_consistency"]["score"] = None
    client = Client(wire_payload(canonical))
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    check = result.observation["fact_checks"][0]
    assert check["assertion"] is None
    assert check["observed"] == canonical["observation"]["fact_checks"][0]["reason"]
    assert list(check["evidence"]) == ["text: " + check["reason"]]


def test_image_view_binding_and_uncertain_identity_survive_compact_round_trip():
    text = "In the image, a person wears a blue shirt."
    context, candidate, canonical = fixture(text, fact=image_fact(), observed=assertion(
        text, "a person", "a blue shirt", subject_ref="depicted_subject", object_ref="other",
        scope="supplied_image", refs=["image:1"], relation="wears"))
    client = Client(wire_payload(canonical))
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    check = result.observation["fact_checks"][0]
    assert check["observation_scope"]["target_match"] == "uncertain"
    assert list(check["assertion"]["original_image_refs"]) == ["image:1"]
    assert check["status"] == "supported"


def test_compact_repair_review_preserves_fixed_issue_and_does_not_infer_resolution():
    context, candidate, canonical = scene()
    candidate["repair_targets"] = [{"issue_id": "scope:check:1", "claim": "The image was created by Carey Wilson.",
        "evidence_refs": ["kg:1"]}]
    canonical["observation"]["repair_checks"] = [{"issue_id": "scope:check:1", "status": "resolved",
        "observed": "The relation now belongs to the work.", "evidence": ["text: " + candidate["generated_content"]["value"]],
        "confidence": .95, "reason": "The old image attribution is absent and work authorship is explicit."}]
    client = Client(wire_payload(canonical))
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert result.observation["repair_checks"][0]["issue_id"] == "scope:check:1"
    assert result.observation["repair_checks"][0]["status"] == "resolved"


def test_confirmed_conflict_uses_actual_body_and_source_ids_and_keeps_fact_cap():
    context, candidate, canonical = scene()
    text = candidate["generated_content"]["value"]
    canonical["scores"]["verified_fact_consistency"]["score"] = 2
    canonical["observation"]["unsupported_claims"] = [{"claim": text, "evidence": ["text: " + text, "context:kg:1"],
        "confidence": .95, "reason": "A confirmed additional conflict against the provided source."}]
    client = Client(wire_payload(canonical))
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    assert result.score.normalized_score == .5
    assert result.observation["unsupported_claims"][0]["claim"] == text


def test_graph_fact_with_no_fact_id_round_trips_without_creating_source_identity():
    _, candidate, _ = scene()
    original = deepcopy(candidate["verification_targets"])
    original[0]["fact_id"] = None
    bundle, checks = text_judge_wire.compact_evidence({}, original)
    request = {"EVIDENCE_BUNDLE": bundle, "CHECK_TARGETS": checks}
    assert validate_verification_targets(text_judge_wire.expand_targets(request)) == original


def test_additional_supplied_evidence_remains_available_without_extra_coverage_targets():
    _, candidate, _ = scene()
    extra = dict(graph_fact(), fact_id="rf:extra", relation="releasedIn", object="1924")
    bundle, checks = text_judge_wire.compact_evidence({"relation_facts": [graph_fact(), extra]}, candidate["verification_targets"])
    assert bundle["facts"]["rf:extra"]["object"] == "1924"
    assert bundle["facts"]["rf:extra"]["coverage_requirement"] is False
    assert len(checks) == 1


def test_diagnostic_suggestions_reuse_checks_and_cannot_invent_source_ids():
    _, _, canonical = scene()
    wire = wire_payload(canonical)
    wire["repair_suggestions"] = [{"check_ids": ["check:1"], "suggestion": "Review the relation wording."}]
    result, _ = run(wire)
    suggestion = result.score.details["repair_suggestions"][0]
    assert list(suggestion["evidence_refs"]) == ["kg:1"]
    wire["repair_suggestions"][0]["check_ids"] = ["other:check"]
    with pytest.raises(GPT4OMiniJudgeParseError): run(wire, wire)
