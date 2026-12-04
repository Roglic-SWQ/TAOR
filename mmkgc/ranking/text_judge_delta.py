"""Reuse judgments only after a model checks their context in the complete new body."""
from __future__ import annotations

from copy import deepcopy
from difflib import SequenceMatcher
import re

from mmkgc.observation import REPAIR_CONFIDENCE, validate_verification_targets
from mmkgc.ranking import text_judge_wire
from mmkgc.ranking.text_repair_review import SOURCE_KEYS


DELTA_VERSION = "context_checked_text_delta_v1"


def prepare(request, base):
    """Select possible reuse, never infer semantic equivalence from retained words."""
    from mmkgc.ranking import text_judge_wire
    if not isinstance(base, dict) or base.get("hard_gate", {}).get("decision") != "pass":
        return None
    old = base.get("generated_content", {}).get("value", "")
    new = request["CANDIDATE_TEXT"]
    if not old or old == new or not base.get("observation") or not base.get("judge_rubrics"):
        return None
    expected = text_judge_wire.provenance({**request, "CANDIDATE_TEXT": old})
    if base["judge_rubrics"].get("text_judge_provenance") != expected:
        return None
    targets = validate_verification_targets(text_judge_wire.expand_targets(request))
    old_checks = {c["check_id"]: c for c in base["observation"].get("fact_checks", [])}
    # All source and requirement boundaries must still be identical.
    if set(old_checks) != {t["check_id"] for t in targets}:
        return None
    if any(any(old_checks[t["check_id"]].get(k) != (t.get("claim") if k == "expected" else t.get(k))
               for k in SOURCE_KEYS) for t in targets):
        return None
    reusable = []
    for target in targets:
        check = old_checks[target["check_id"]]
        assertion = check.get("assertion") or {}
        quote = assertion.get("quote", "")
        if (check["status"] == "supported" and check["verification_mode"] == "direct"
                and check.get("confidence", 0) >= REPAIR_CONFIDENCE and quote and quote in old and quote in new
                and assertion.get("participants_match") is True and assertion.get("scope_match") is True):
            end = old.find(quote) + len(quote)
            # Earlier edits can change pronoun antecedents and image referents;
            # a retained clause can acquire a new negation/qualifier later in
            # its sentence. These checks must be freshly judged.
            boundaries = [m.end() for m in re.finditer(r'''[.!?]["']?(?=\s|$)''', old) if m.end() >= end]
            if old.count(quote) != 1 or not boundaries or not new.startswith(old[:boundaries[0]]):
                continue
            # De-duplicate only the stored quote text, not semantic decisions.
            reusable.append({"check_id": check["check_id"], "quote": quote,
                "check": text_judge_wire.compact_check(check, "reuse:" + str(len(reusable) + 1))})
    if not reusable:
        return None
    reusable_ids = {item["check_id"] for item in reusable}
    changes = [{"before": old[a:b], "after": new[c:d]} for op, a, b, c, d in
               SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if op != "equal"]
    return {"version": DELTA_VERSION, "source_candidate_id": base["candidate_id"],
        "previous_text": old, "changes": changes, "reusable_checks": reusable,
        "recheck_ids": [t["check_id"] for t in targets if t["check_id"] not in reusable_ids]}


def merge(payload, delta):
    """Judge must explicitly confirm each reuse after reading all changed context."""
    from mmkgc.ranking.text_judge_wire import _error
    result = deepcopy(payload)
    confirmed = result.pop("reuse_confirmed")
    available = {r["check_id"]: r for r in delta["reusable_checks"]}
    fresh = [r["check_id"] for r in result["fact_checks"]]
    if (len(set(confirmed)) != len(confirmed) or not set(confirmed) <= set(available)
            or set(confirmed) & set(fresh) or len(set(fresh)) != len(fresh)
            or set(confirmed) | set(fresh) != set(available) | set(delta["recheck_ids"])):
        _error(["/reuse_confirmed: explicitly confirm reuse or return a new check, exactly once for every check_id"])
    existing = {q["id"] for q in result["quotes"]}
    reused = []
    for cid in confirmed:
        row = available[cid]
        ref = row["check"]["assertion"]["quote_ref"]
        if ref in existing:
            _error(["/quotes: reuse: IDs are reserved for locally retained literal quotes"])
        result["quotes"].append({"id": ref, "text": row["quote"]})
        existing.add(ref)
        result["fact_checks"].append(deepcopy(row["check"]))
        reused.append(cid)
    return result, {"text_delta_review": {"version": DELTA_VERSION,
        "source_candidate_id": delta["source_candidate_id"], "reused_check_ids": reused,
        "rechecked_check_ids": fresh}}
