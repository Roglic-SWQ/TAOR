"""Copy rejection, fact-anchor weighting and audited pairwise review."""
from copy import deepcopy
import json

import pytest

from mmkgc.adapters.qwen import QwenConfig, QwenLocalTextGenerator
from mmkgc.stages.generation import relation_alternation_generation
from mmkgc.stages.text_duplicates import analyze_text_duplicates, apply_duplicate_review
from test_shared_fact_selection import selected, target
from test_text_plan_reuse import install, opening_plan, normalized

FACTS = [{"fact_id": "f1", "subject": "Film X", "relation": "directed by", "object": "Director Y"},
         {"fact_id": "f2", "subject": "Film X", "relation": "stars", "object": "Actor Z"}]
FIRST = "Film X was directed by Director Y and stars Actor Z."


def check(text, previous=None, facts=FACTS):
    return analyze_text_duplicates(text, previous or [FIRST], source_facts=facts, entity_label="Film X")


@pytest.mark.parametrize("text,reason", [
    ("Text 2: FILM X was directed by Director Y, and stars Actor Z!", "same_words"),
    (FIRST + " It is a film.", "expanded_or_shortened_copy"),
])
def test_exact_copies_and_generic_padding_are_hard_rejected(text, reason):
    result = check(text)
    assert result["status"] == "duplicate" and result["reason"] == reason
    assert result["comparisons"][0]["reused_spans"]


def test_cast_order_changes_and_cast_subjects_are_allowed():
    actors = ["Borys Baranets", "Volodymyr Mazyar", "Roman Stepanov", "Viktor Brovchenko"]
    facts = [{"subject": "FC Skala Stryi", "relation": "affiliated player", "object": name} for name in actors]
    old = "FC Skala Stryi is a football club. " + ", ".join(actors) + " are affiliated with the club."
    reordered = "FC Skala Stryi is a football club. " + ", ".join(reversed(actors)) + " are affiliated with the club."
    changed = ", ".join(actors) + " are affiliated with FC Skala Stryi, a football club."
    assert check(reordered, [old], facts)["status"] == "distinct"
    assert check(changed, [old], facts)["status"] == "distinct"


def test_names_and_dates_are_downweighted_without_removing_fact_data():
    facts = FACTS + [{"subject": "Film X", "relation": "release year", "object": "2013"}]
    before = deepcopy(facts)
    text = "Director Y directed Film X, whose cast includes Actor Z."
    assert check(text, facts=facts)["status"] == "distinct"
    result = check(FIRST, facts=facts)
    assert result["status"] == "duplicate"
    assert "director y" in result["protected_name_phrases"]
    assert facts == before


OLD = "Director Y directed Film X and Actor Z starred in it."
NEW = "Actor Z starred in Film X and Director Y directed it."


def distinct(index=0):
    return {"previous_index": index, "decision": "distinct", "reason": "The actor is the opening subject.",
            "reused_spans": [], "structural_differences": [{"aspect": "subject",
                "current": "Actor Z starred", "previous": "Director Y directed"}]}


def test_same_word_multiset_is_reviewed_and_concrete_body_restructuring_can_pass():
    result = check(NEW, [OLD])
    assert result["status"] == "distinct"
    assert result["comparisons"][0]["similarity_advisory"]
    assert result["comparisons"][0]["metrics"]["same_word_multiset"]
    result = apply_duplicate_review(result, {"comparisons": [distinct()]}, NEW, [OLD])
    assert result["status"] == "distinct"
    assert result["comparisons"][0]["model_review"]["structural_differences"]


def test_sentence_reordering_is_allowed_for_factual_scoring():
    old = "Director Y directed Film X. Actor Z starred in it."
    new = "Actor Z starred in it. Director Y directed Film X."
    assert check(new, [old])["status"] == "distinct"


@pytest.mark.parametrize("problem", ["missing_pair", "unknown_pair", "repeated_pair", "no_evidence",
                                     "invented_quote", "same_quote", "unknown_aspect", "duplicate_no_span"])
def test_review_requires_complete_verdicts_and_real_body_excerpts(problem):
    result = check(NEW, [OLD])
    before = deepcopy(result)
    verdict = distinct()
    response = {"comparisons": [verdict]}
    if problem == "missing_pair": response["comparisons"] = []
    if problem == "unknown_pair": verdict["previous_index"] = 4
    if problem == "repeated_pair": response["comparisons"].append(deepcopy(verdict))
    if problem == "no_evidence": verdict["structural_differences"] = []
    if problem == "invented_quote": verdict["structural_differences"][0]["current"] = "invented subject phrase"
    if problem == "same_quote": verdict["structural_differences"][0].update(current="Director Y directed", previous="Director Y directed")
    if problem == "unknown_aspect": verdict["structural_differences"][0]["aspect"] = "plan_claim"
    if problem == "duplicate_no_span": verdict.update(decision="duplicate", structural_differences=[])
    with pytest.raises(ValueError): apply_duplicate_review(result, response, NEW, [OLD])
    assert result == before


def test_reviewed_duplicate_records_specific_reused_fragments():
    result = check(NEW, [OLD])
    verdict = {"previous_index": 0, "decision": "duplicate", "reason": "Only the clauses were swapped.",
               "structural_differences": [], "reused_spans": [{"current": "Actor Z starred", "previous": "Actor Z starred"}]}
    result = apply_duplicate_review(result, {"comparisons": [verdict]}, NEW, [OLD])
    assert result["status"] == "distinct"
    assert result["comparisons"][0]["model_review"]["decision"] == "duplicate"
    assert result["comparisons"][0]["review_disposition"] == "advisory"


def test_every_accepted_body_is_compared_and_an_exact_copy_overrides_an_ambiguous_pair():
    result = check(NEW, [OLD, NEW])
    assert len(result["comparisons"]) == 2
    assert result["status"] == "duplicate" and result["duplicate_index"] == 1


def test_one_review_must_cover_all_ambiguous_pairs_atomically():
    result = check(NEW, [OLD, OLD])
    assert len([item for item in result["comparisons"] if item["similarity_advisory"]]) == 2
    with pytest.raises(ValueError):
        apply_duplicate_review(result, {"comparisons": [distinct()]}, NEW, [OLD, OLD])
    assert all(item["decision"] == "distinct" for item in result["comparisons"])
    apply_duplicate_review(result, {"comparisons": [distinct(), distinct(1)]}, NEW, [OLD, OLD])
    assert result["status"] == "distinct"


def test_real_adapter_reviews_bodies_without_enabling_json_constraint(monkeypatch):
    captured = install(monkeypatch, [{"comparisons": [distinct()]}])
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    review = generator.review_text_duplicates(NEW, [OLD], analysis=check(NEW, [OLD]),
        source_facts=FACTS, entity_label="Film X", remaining_request_budget=1, sampling_seed=42)
    assert apply_duplicate_review(check(NEW, [OLD]), review, NEW, [OLD])["status"] == "distinct"
    assert len(captured) == 1 and captured[0]["seed"] == 42
    assert captured[0]["temperature"] == 0
    assert "response_format" not in captured[0]
    payload = json.loads(captured[0]["messages"][-1]["content"].split("INPUT_JSON:\n")[1])
    assert payload["current_text"] == NEW and payload["pairs"][0]["previous_text"] == OLD
    assert "text_plan" not in payload
    call = generator.consume_last_call("Q1", "text_002")
    assert call["generation_steps"] == ["text_duplicate_review"]
    assert generator.consume_last_call("Q1", "text_002") is None


def test_duplicate_review_transport_failure_and_truncation_are_audited(monkeypatch):
    install(monkeypatch, [("{}", "length")])
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    with pytest.raises(ValueError, match="truncated"):
        generator.review_text_duplicates(NEW, [OLD], analysis=check(NEW, [OLD]),
            source_facts=FACTS, entity_label="Film X", remaining_request_budget=1, sampling_seed=42)
    assert generator.consume_last_call("Q1", "text_002")["status"] == "failed"


MUSEUM_OLD = "Museum has a red brick facade and an arched entrance."
MUSEUM_NEW = "Museum has a red brick facade. It has an arched entrance."
MUSEUM_THIRD = "Red brick defines Museum's facade; visitors enter through an arch."


class ReviewedTexts:
    uses_structured_prompts = True
    def __init__(self, *, fail=False):
        self.replies = iter([MUSEUM_OLD, MUSEUM_NEW, MUSEUM_THIRD, MUSEUM_THIRD])
        self.fail, self.reviews = fail, []
    def generate_with_context(self, *args, context):
        return next(self.replies)
    def review_text_duplicates(self, text, previous, **kwargs):
        self.reviews.append(deepcopy(kwargs))
        if self.fail:
            return {"comparisons": []}
        return {"comparisons": [{"previous_index": 0, "decision": "distinct", "reason": "Two complete clauses group the facts separately.",
            "reused_spans": [{"current": "Museum has a red brick facade", "previous": "Museum has a red brick facade"}],
            "structural_differences": [{"aspect": "fact_grouping", "current": "It has an arched entrance",
                                        "previous": "and an arched entrance"}]}]}


def run(generator, budget=2):
    knowledge, selection, reasoning = selected("text")
    return relation_alternation_generation(target(), "text", knowledge, reasoning, selection,
                                           generator, None, candidate_budget=budget)


@pytest.mark.parametrize("fail", [False, True])
def test_shared_clauses_pass_without_requiring_model_review(fail):
    generator = ReviewedTexts(fail=fail)
    result = run(generator)
    payload = result["relation_alternation_generation"]
    assert [item["generated_content"]["value"] for item in payload["text_candidates"]] == [MUSEUM_OLD, MUSEUM_NEW]
    assert generator.reviews == []
    assert payload["text_presentation_search"]["requests"] == 2
    assert payload["text_presentation_search"]["duplicate_review_requests"] == 0
    assert payload["text_candidates"][1]["metadata"]["text_duplicate_check"]["comparisons"][0]["similarity_advisory"]


def test_real_generation_accepts_shared_clauses_and_preserves_fact_targets(monkeypatch):
    captured = install(monkeypatch, [MUSEUM_OLD, MUSEUM_NEW])
    generator = QwenLocalTextGenerator(QwenConfig("Qwen/test", "http://localhost/v1", "EMPTY"))
    result = run(generator)
    payload = result["relation_alternation_generation"]
    candidates = payload["text_candidates"]
    assert len(candidates) == 2 and candidates[1]["generated_content"]["value"] == MUSEUM_NEW
    assert candidates[0]["source_fact_refs"] == candidates[1]["source_fact_refs"]
    assert candidates[0]["verification_targets"] == candidates[1]["verification_targets"]
    assert payload["text_presentation_search"]["requests"] == len(captured) == 2
    from mmkgc.io.writer import _stage_artifact
    saved = _stage_artifact("relation_alternation_generation", payload)
    assert saved["data"]["text_candidates"][1]["presentation"]["text_duplicate_check"]["status"] == "distinct"


@pytest.mark.parametrize("new", [
    "Film X was helmed by Director Y and features Actor Z.",
    FIRST + " It was released in 2013.",
    "Film X was directed by Director Y. Actor Z stars in it."])
def test_paraphrases_and_added_facts_are_left_to_factual_scoring(new):
    assert check(new)["status"] == "distinct"


def test_missing_plays_for_is_not_rejected_for_reusing_an_affiliation_clause():
    old = "Carlos is affiliated with C.D. Vista Hermosa."
    new = old + " He plays for the El Salvador national football team."
    assert check(new, [old])["status"] == "distinct"


def test_repeated_names_alone_are_not_valid_model_copy_evidence():
    verdict = {"previous_index": 0, "decision": "duplicate", "reason": "Actor name matches.",
               "structural_differences": [], "reused_spans": [{"current": "Actor Z", "previous": "Actor Z"}]}
    with pytest.raises(ValueError, match="name or date"):
        apply_duplicate_review(check(NEW, [OLD]), {"comparisons": [verdict]}, NEW, [OLD])


def test_many_boundary_reviews_stay_within_entity_request_budget():
    class PersistentReviewFailure(ReviewedTexts):
        def generate_with_context(self, *args, context):
            if not context["presentation_context"]["previous_candidates"]:
                return MUSEUM_OLD
            return MUSEUM_NEW
    result = run(PersistentReviewFailure(fail=True), budget=3)
    payload = result["relation_alternation_generation"]
    assert len(payload["text_candidates"]) == 1
    assert payload["text_presentation_search"]["shortfall"] == 2
    assert payload["text_presentation_search"]["requests"] <= payload["text_presentation_search"]["request_budget"] == 9
