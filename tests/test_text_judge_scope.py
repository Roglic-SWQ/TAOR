"""Works, their supplied images and depicted people must retain distinct referents."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from mmkgc.observation import compile_verification_targets, repair_operations, validate_verification_targets
from mmkgc.ranking import judge_rubrics, text_judge_contract, text_judge_wire
from mmkgc.ranking.context import build_ranking_context
from mmkgc.ranking.scorers.gpt4omini_judge import (
    GPT4OMiniJudgeParseError, GPT4OMiniRankingJudge, build_text_judge_prompt,
)
from test_judge_rubrics import Client


def graph_fact(label="Empty Hands"):
    return {"fact_id": "rf:1", "subject": "Carey Wilson", "relation": "created", "object": label,
            "direction": "in", "evidence_refs": ["kg:1"], "source_modalities": ["graph"]}


def image_fact(label="Empty Hands", match="uncertain", ref="image:1"):
    return {"fact_id": "mf:1", "subject": label, "relation": "image depicts: a person / wearing",
        "object": "a blue shirt", "direction": "out", "evidence_refs": [ref], "source_modalities": ["image"],
        "claim": "In the supplied image, a person is wearing a blue shirt.",
        "observation_scope": {"kind": "supplied_image", "original_image_refs": [ref], "target_match": match},
        "image_observation": {"observed_subject": "a person", "relation": "wearing", "object": "a blue shirt",
                              "evidence_refs": [ref]}}


def assertion(quote, subject, object_, *, subject_ref="other", object_ref="target_entity", scope="entity",
              refs=(), participants=True, scope_match=True, relation="created"):
    return {"quote": quote, "subject": {"text": subject, "referent": subject_ref},
        "relation": relation, "object": {"text": object_, "referent": object_ref},
        "scope": scope, "original_image_refs": list(refs),
        "participants_match": participants, "scope_match": scope_match}


def fixture(text, *, fact=None, label="Empty Hands", status="supported", observed=None, values=(4, 4, 4, 4)):
    fact = fact or graph_fact(label)
    knowledge = {"relation_facts": [fact]}
    constraint = {"constraint_id": "check:1", "constraint": fact.get("claim", str((fact["subject"], fact["relation"], fact["object"]))),
        "source_fact_refs": [fact["fact_id"]], "evidence_refs": fact["evidence_refs"]}
    targets = compile_verification_targets({"must_include": [constraint]}, knowledge, "text")
    candidate = {"candidate_id": "text_001", "verification_targets": targets,
                 "generated_content": {"type": "text", "value": text}}
    context = SimpleNamespace(entity_label=label, entity_key="entity:1",
                              to_prompt_payload=lambda: {"relation_facts": [fact]})
    payload = {
        "scores": {name: {"score": value, "reason": "Based on actual candidate scope.", "evidence": ["text: " + text]}
                   for name, value in zip(judge_rubrics.DIMENSIONS["text"], values)},
        "observation": {"fact_checks": [{"check_id": "check:1", "status": status,
            "verification_mode": "direct", "observed": text, "evidence": ["text: " + text], "confidence": .95,
            "reason": "Compared the actual participants and scope.", "assertion": observed}], "unsupported_claims": []},
        "unverified_additions": [], "repair_suggestions": [],
    }
    return context, candidate, payload


def judge(context, candidate, *payloads):
    client = Client(*payloads)
    result = GPT4OMiniRankingJudge(client, use_rubrics=True).judge_text(context, candidate)
    return result, client


def test_image_scope_subject_source_and_identity_survive_compile_context_and_prompt():
    fact = image_fact()
    context, candidate, payload = fixture("A person wears a blue shirt in a supplied image.", fact=fact)
    before = deepcopy(candidate)
    real = build_ranking_context("entity:1", "Empty Hands", "text", {}, {"relation_facts": [fact]}, {},
        {"relation_alternation_generation": {"text_candidates": [candidate]}}, {})
    prompt = json.loads(build_text_judge_prompt(real, real.text_candidates[0], use_rubrics=True).split("INPUT_JSON:\n")[1])
    target = text_judge_wire.expand_targets(prompt)[0]
    assert target["assertion_scope"] == "supplied_image"
    assert target["image_observation"]["observed_subject"] == "a person"
    assert target["observation_scope"] == fact["observation_scope"]
    assert candidate == before


def test_historical_targets_are_enriched_from_selected_facts_without_inventing_identity():
    fact = image_fact()
    context, candidate, _ = fixture("A person is depicted.", fact=fact)
    for field in ("assertion_scope", "observation_scope", "image_observation"):
        candidate["verification_targets"][0].pop(field)
    request = json.loads(build_text_judge_prompt(context, candidate, use_rubrics=True).split("INPUT_JSON:\n")[1])
    target = text_judge_wire.expand_targets(request)[0]
    assert target["observation_scope"]["target_match"] == "uncertain"
    assert target["image_observation"] == fact["image_observation"]
    assert "image_observation" not in candidate["verification_targets"][0]


def test_created_the_image_does_not_verify_created_the_work_and_is_not_automatically_contradicted():
    text = "The image is created by Carey Wilson."
    observed = assertion(text, "Carey Wilson", "The image", object_ref="supplied_image", scope="supplied_image",
                         participants=False, scope_match=False)
    context, candidate, bad = fixture(text, observed=observed)
    fixed = deepcopy(bad)
    fixed["observation"]["fact_checks"][0]["status"] = "missing"
    fixed["scores"]["entity_semantics"]["score"] = 2
    fixed["scores"]["semantic_coverage"]["score"] = 1
    fixed["scores"]["verified_fact_consistency"]["score"] = None
    fixed["unverified_additions"] = [{"claim": text, "evidence": ["text: " + text],
                                      "reason": "Supplied evidence credits the work, not its image."}]
    result, client = judge(context, candidate, bad, fixed)
    assert len(client.calls) == 2 and "RUBRIC_VALIDATION_ERROR" in client.calls[1][0]
    assert result.observation["fact_checks"][0]["status"] == "missing"
    assert result.observation["violated_facts"] == [] and result.observation["unsupported_claims"] == []
    assert result.score.details["unverified_additions"]
    assert result.score.details["rubric_scores"]["verified_fact_consistency"]["score"] is None
    assert [op["action"] for op in repair_operations(result.observation)] == ["correct_scope"]


def test_scope_mismatch_cannot_be_relabelled_as_a_confirmed_contradiction():
    text = "The image is created by Carey Wilson."
    observed = assertion(text, "Carey Wilson", "The image", object_ref="supplied_image", scope="supplied_image",
                         participants=False, scope_match=False)
    context, candidate, payload = fixture(text, status="contradicted", observed=observed, values=(2, 1, 1, 4))
    with pytest.raises(GPT4OMiniJudgeParseError, match="contract repair failed"):
        judge(context, candidate, payload, payload)


@pytest.mark.parametrize("text,observed", [
    ("Carey Wilson created Empty Hands.", assertion("Carey Wilson created Empty Hands.", "Carey Wilson", "Empty Hands")),
    ("Empty Hands was created by Carey Wilson.", assertion("Empty Hands was created by Carey Wilson.", "Carey Wilson", "Empty Hands")),
    ("Empty Hands was created by Carey Wilson.", assertion("Empty Hands was created by Carey Wilson.", "Empty Hands", "Carey Wilson",
        subject_ref="target_entity", object_ref="other", relation="was created by")),
    ("Carey Wilson made the work Empty Hands.", assertion("Carey Wilson made the work Empty Hands.", "Carey Wilson", "the work Empty Hands", relation="made")),
])
def test_valid_active_passive_and_paraphrased_work_relations_remain_supported(text, observed):
    context, candidate, payload = fixture(text, observed=observed)
    result, client = judge(context, candidate, payload)
    assert len(client.calls) == 1 and result.score.normalized_score == 1
    binding = result.observation["fact_checks"][0]["assertion"]
    assert any(binding[key]["referent"] == "target_entity" for key in ("subject", "object"))


def test_qualified_unknown_person_observation_is_usable_without_identifying_the_person():
    text = "In a supplied image, a person wears a blue shirt."
    observed = assertion(text, "a person", "a blue shirt", subject_ref="depicted_subject", object_ref="other",
                         scope="supplied_image", refs=["image:1"], relation="wears")
    context, candidate, payload = fixture(text, fact=image_fact(), observed=observed)
    result, _ = judge(context, candidate, payload)
    check = result.observation["fact_checks"][0]
    assert check["status"] == "supported" and check["observation_scope"]["target_match"] == "uncertain"


def test_participant_quotation_punctuation_and_case_do_not_reject_a_supported_relation():
    text = 'Carey Wilson created "EMPTY HANDS."'
    observed = assertion(text, "carey wilson", '"EMPTY HANDS"')
    context, candidate, payload = fixture(text, observed=observed)
    result, client = judge(context, candidate, payload)
    assert len(client.calls) == 1 and result.score.normalized_score == 1


def test_target_that_is_itself_an_image_can_legitimately_be_called_the_image():
    text = "The image was created by Carey Wilson."
    observed = assertion(text, "Carey Wilson", "The image")
    context, candidate, payload = fixture(text, observed=observed, label="Blue Photograph")
    context.to_prompt_payload = lambda: {"relation_facts": [graph_fact("Blue Photograph")],
                                        "entity_profile": {"entity_type": "photograph", "type_evidence": "supplied source identifies a photograph"}}
    result, _ = judge(context, candidate, payload)
    assert result.score.normalized_score == 1


def test_supplied_collage_layout_cannot_become_the_target_works_type():
    fact = image_fact(label="Passion Despair")
    fact.update(relation="image depicts: supplied image / layout", object="a collage")
    fact["image_observation"].update(observed_subject="supplied image", relation="layout", object="a collage")
    text = "Passion Despair is a collage."
    observed = assertion(text, "Passion Despair", "a collage", subject_ref="target_entity", object_ref="other",
                         relation="is", participants=False, scope_match=False)
    context, candidate, bad = fixture(text, fact=fact, label="Passion Despair", observed=observed)
    fixed = deepcopy(bad)
    fixed["observation"]["fact_checks"][0]["status"] = "missing"
    fixed["scores"]["verified_fact_consistency"]["score"] = None
    fixed["scores"]["entity_semantics"]["score"] = 1
    fixed["scores"]["semantic_coverage"]["score"] = 0
    fixed["unverified_additions"] = [{"claim": text, "evidence": ["text: " + text],
        "reason": "The supplied collage is a representation, not an evidenced type of the target work."}]
    result, client = judge(context, candidate, bad, fixed)
    assert len(client.calls) == 2 and result.score.normalized_score == .25
    assert result.observation["violated_facts"] == []
    assert result.score.details["unverified_additions"]


@pytest.mark.parametrize("problem", ["invented_quote", "participant_outside_quote", "unknown_view", "wrong_view",
                                       "unknown_person_named_as_target", "unqualified_biography", "match_false", "missing_binding"])
def test_invalid_or_inconsistent_assertion_bindings_need_a_bounded_judge_correction(problem):
    text = "In the image, a person wears a blue shirt. Empty Hands is the work title."
    observed = assertion("In the image, a person wears a blue shirt.", "a person", "a blue shirt",
        subject_ref="depicted_subject", object_ref="other", scope="supplied_image", refs=["image:1"], relation="wears")
    context, candidate, payload = fixture(text, fact=image_fact(), observed=observed)
    if problem == "invented_quote": observed["quote"] = "A person wears an invented outfit."
    elif problem == "participant_outside_quote": observed["subject"]["text"] = "Empty Hands"
    elif problem == "unknown_view": observed["original_image_refs"] = ["invented:image"]
    elif problem == "wrong_view":
        context.to_prompt_payload = lambda: {"relation_facts": [image_fact()]}
        observed["original_image_refs"] = []
    elif problem == "unknown_person_named_as_target": observed["subject"]["referent"] = "target_entity"
    elif problem == "unqualified_biography": observed["scope"] = "entity"
    elif problem == "match_false": observed["participants_match"] = False
    else: payload["observation"]["fact_checks"][0].pop("assertion")
    with pytest.raises(GPT4OMiniJudgeParseError):
        judge(context, candidate, payload, payload)


def test_confirmed_same_scope_negation_still_lowers_fact_consistency():
    text = "Carey Wilson did not create Empty Hands."
    observed = assertion(text, "Carey Wilson", "Empty Hands", relation="did not create")
    context, candidate, payload = fixture(text, status="contradicted", observed=observed, values=(3, 1, 1, 4))
    result, _ = judge(context, candidate, payload)
    assert result.observation["violated_facts"] and result.score.normalized_score == .25


def test_explicitly_reversed_authorship_can_still_be_a_confirmed_contradiction():
    text = "Empty Hands created Carey Wilson."
    observed = assertion(text, "Empty Hands", "Carey Wilson", subject_ref="target_entity", object_ref="other",
                         participants=False)
    context, candidate, payload = fixture(text, status="contradicted", observed=observed, values=(1, 1, 1, 4))
    result, _ = judge(context, candidate, payload)
    assert result.observation["violated_facts"] and result.score.normalized_score == .25


def test_public_target_validation_preserves_scope_instead_of_silently_dropping_it():
    _, candidate, _ = fixture("A person wears blue.", fact=image_fact())
    assert validate_verification_targets(candidate["verification_targets"]) == candidate["verification_targets"]


@pytest.mark.parametrize("text,quote", [
    ("Credits: the image is created by Carey Wilson.", "The image is created by Carey Wilson."),
    ("Carey  Wilson\ncreated\tEmpty Hands.", "Carey Wilson created Empty Hands."),
    ('Carey Wilson created “Empty Hands”.', 'Carey Wilson created "Empty Hands".'),
    ("Ｃａｒｅｙ Ｗｉｌｓｏｎ created Empty Hands.", "Carey Wilson created Empty Hands."),
])
def test_format_only_quotes_recover_the_original_span_without_another_judge_call(text, quote):
    image_scope = "the image" in text
    observed = assertion(quote, "Carey Wilson", "The image" if image_scope else "Empty Hands",
        object_ref="supplied_image" if image_scope else "target_entity",
        scope="supplied_image" if image_scope else "entity", scope_match=not image_scope,
        participants=not image_scope)
    context, candidate, payload = fixture(text, observed=observed,
        status="missing" if image_scope else "supported", values=(2, None, 1, 4) if image_scope else (4, 4, 4, 4))
    before = deepcopy(payload)
    result, client = judge(context, candidate, payload)
    assert len(client.calls) == 1 and payload == before
    bound = result.observation["fact_checks"][0]["assertion"]["quote"]
    audit = result.score.details["assertion_quote_normalizations"]
    assert len(audit) == 1 and audit[0]["original_quote"] == quote
    assert audit[0]["canonical_quote"] == bound == text[audit[0]["start"]:audit[0]["end"]]
    assert result.score.details["assertion_bindings"][0]["assertion"]["quote"] == bound
    assert result.observation["fact_checks"][0]["status"] == ("missing" if image_scope else "supported")
    assert result.score.normalized_score == (.5 if image_scope else 1)


@pytest.mark.parametrize("body,quote", [
    ("Carey Wilson did not create Empty Hands.", "Carey Wilson created Empty Hands."),
    ("Carey Wilson created Empty Hands in 1924.", "Carey Wilson created Empty Hands in 1925."),
    ("Carey Wilson created Empty Hands.", "Charles Wilson created Empty Hands."),
    ("Empty Hands created Carey Wilson.", "Carey Wilson created Empty Hands."),
    ("Carey Wilson created Empty Hands.", "Carey Wilson made Empty Hands."),
    ("Carey Wilson created Empty Hands. The work is a film.", "Carey Wilson created Empty Hands and the work is a film."),
    ("Carey Wilson created Empty Hands, a film.", "Carey Wilson created Empty Hands a film."),
    ("Carey Wilson created 2 works.", "Carey Wilson created ² works."),
    ("Carey Wilson created 10 works.", "Carey Wilson created 1 works."),
])
def test_quote_format_recovery_never_substitutes_semantically_changed_text(body, quote):
    payload = {"observation": {"fact_checks": [{"check_id": "check:1", "assertion": {"quote": quote}}]}}
    with pytest.raises(text_judge_contract.TextJudgmentValidationError, match="literal contiguous span"):
        text_judge_contract.normalize_assertion_quotes(payload, body)


def test_ambiguous_normalized_quotes_require_a_bounded_correction():
    text = "CAREY WILSON created Empty Hands. carey wilson created empty hands."
    quote = "Carey Wilson created Empty Hands."
    context, candidate, payload = fixture(text, observed=assertion(quote, "Carey Wilson", "Empty Hands"))
    with pytest.raises(GPT4OMiniJudgeParseError) as error:
        judge(context, candidate, payload, payload)
    attempts = error.value.details["validation_attempts"]
    assert len(attempts) == 2 and "ambiguous" in attempts[0]["error"]


def test_exact_original_quote_keeps_existing_behavior_even_when_repeated():
    text = "Carey Wilson created Empty Hands. Carey Wilson created Empty Hands."
    context, candidate, payload = fixture(text, observed=assertion("Carey Wilson created Empty Hands.", "Carey Wilson", "Empty Hands"))
    result, client = judge(context, candidate, payload)
    assert len(client.calls) == 1 and not result.score.details["assertion_quote_normalizations"]
