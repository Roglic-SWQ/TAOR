"""The completed-image audit must stay blind and report technical failures honestly."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/rescore_completed_mkgy_images.py"
spec = importlib.util.spec_from_file_location("completed_rescore", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_failures_are_excluded_from_paired_score_denominator(tmp_path):
    old = [{"entity_id": i, "entity_key": f"entity_{i}", "candidate_id": "image_001",
            "old_scores": {d: 2 for d in audit.DIMENSIONS}} for i in range(3)]
    new = {0: {"entity_id": 0, "status": "completed", "scores": {d: 3 for d in audit.DIMENSIONS},
               "score_delta": {d: 1 for d in audit.DIMENSIONS}},
           1: {"entity_id": 1, "entity_key": "entity_1", "status": "failed", "error_type": "TimeoutError"}}
    summary = audit.summarize(tmp_path, old, new, "partial", audit.now())
    assert (summary["completed"], summary["failed"], summary["pending"]) == (1, 1, 1)
    assert summary["statistics_denominator"] == 1
    for stats in summary["dimensions"].values():
        assert stats["old_mean_paired"] == 2
        assert stats["new_mean"] == 3
        assert stats["new_distribution"] == {3: 1}


@pytest.mark.parametrize("invalid", [None, True, 1.5, 5, -1])
def test_invalid_or_unavailable_scores_cannot_be_reported_as_success(invalid):
    with pytest.raises(ValueError):
        audit.dimensions({d: {"score": invalid} for d in audit.DIMENSIONS})


def test_image_change_after_preparation_rejected_before_model_call(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"original")
    request = {"candidate": {"candidate_id": "image_001"}, "image_path": str(image),
               "image_sha256": audit.sha(image)}
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Image changed"):
        audit.context_from_request(request)
