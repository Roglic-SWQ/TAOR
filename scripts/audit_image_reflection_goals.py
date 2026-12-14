#!/usr/bin/env python3
"""Audit saved reflection goals without generating images or calling any model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmkgc.image_edit_contract import validate_expression_prompt


def audit(job):
    rows = []
    for entity in sorted((job / "entities").iterdir()):
        ranking = entity / "4_kg_aware_candidate_consistency_ranking.json"
        if not ranking.exists():
            continue
        section = json.loads(ranking.read_text(encoding="utf-8"))["data"]["image_ranking"]
        for candidate in section.get("ranked_candidates", []):
            if not candidate.get("source_candidate_id"):
                continue
            generated = entity / "generated_images" / (candidate["candidate_id"] + ".json")
            metadata = json.loads(generated.read_text(encoding="utf-8"))
            row = {"entity": entity.name, "candidate_id": candidate["candidate_id"],
                   "reflection_kind": candidate.get("reflection_kind", "fact_repair"),
                   "positive_prompt": metadata["positive_prompt"],
                   "prior_outcomes": candidate.get("expression_outcomes") or candidate.get("repair_outcomes"),
                   "paired_review_saved": bool(candidate.get("image_reflection_review"))}
            if candidate.get("reflection_kind") == "expression":
                try:
                    row["prompt_contract"] = validate_expression_prompt(metadata["positive_prompt"], candidate)
                except ValueError as exc:
                    row["prompt_contract"] = {"status": "failed", "reason": str(exc)}
            else:
                row["prompt_contract"] = {"status": "not_applicable", "reason": "strict visible-error repair"}
            rows.append(row)
    return {"source_job": str(job.resolve()), "audit_mode": "saved_outputs_only_no_model_calls",
            "reflection_candidates": len(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.job_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = {}
    for row in result["rows"]:
        status = row["prompt_contract"]["status"]
        counts[status] = counts.get(status, 0) + 1
    print(json.dumps({"candidates": len(result["rows"]), "prompt_contract_counts": counts,
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
