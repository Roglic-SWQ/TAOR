"""Export a stopped image job's pending entities into two portable partitions."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_pending(source_job, destination, first_size=3000, expected_pending=5553):
    source_job, destination = Path(source_job).resolve(), Path(destination).resolve()
    # Hold the same lock used by the worker while reading its checkpoints.
    with (source_job / "worker.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Source worker is running; stop it before exporting pending entities") from None
        progress = load(source_job / "progress.json")
        if progress.get("status") not in {"interrupted", "failed", "prepared", "completed_with_failures",
                                          "generated_with_failures", "generated_with_partials"}:
            raise ValueError("Source job must be stopped before splitting")
        manifest = load(source_job / "entity_manifest.json")
        if not isinstance(manifest, list) or not manifest:
            raise ValueError("Source manifest must be a nonempty list")
        keys = [row["entity_key"] for row in manifest]
        if len(keys) != len(set(keys)):
            raise ValueError("Source manifest contains duplicate entities")
        counts, pending, excluded = Counter(), [], []
        for row in manifest:
            checkpoint = source_job / "checkpoints" / (row.get("checkpoint_key", row["entity_key"]) + ".json")
            state = load(checkpoint) if checkpoint.exists() else {**row, "status": "pending"}
            if state.get("entity_key") != row["entity_key"] or state.get("entity_id") != row["entity_id"]:
                raise ValueError("Checkpoint identity differs from the source manifest")
            status = state["status"]
            counts[status] += 1
            if status == "pending":
                pending.append(row)
            else:
                excluded.append({"entity_key": row["entity_key"], "entity_id": row["entity_id"],
                                 "label": row.get("label", ""), "status": status})
        recorded = {key: value for key, value in progress.get("counts", {}).items() if value}
        if dict(counts) != recorded:
            raise ValueError("Progress counts and checkpoints disagree; do not export a stale split")
        if expected_pending is not None and len(pending) != expected_pending:
            raise ValueError(f"Expected {expected_pending} pending entities, found {len(pending)}")
        if type(first_size) is not int or not 0 < first_size < len(pending):
            raise ValueError("Both partitions must contain at least one entity")
        parts = (pending[:first_size], pending[first_size:])
        destination.mkdir(parents=True, exist_ok=False)
        def save(name, value):
            path = destination / name
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return path
        part_reports = []
        for index, rows in enumerate(parts, 1):
            path = save(f"part{index}-{len(rows)}.json", rows)
            part_reports.append({"part": index, "manifest": path.name, "count": len(rows),
                                 "sha256": digest(path), "first_entity": rows[0]["entity_key"],
                                 "last_entity": rows[-1]["entity_key"]})
        excluded_path = save("excluded-entities.json", excluded)
        summary = {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "source_job": source_job.name, "source_updated_at": progress.get("updated_at"),
            "source_entity_count": len(manifest), "source_counts": dict(counts),
            "source_manifest_sha256": digest(source_job / "entity_manifest.json"),
            "source_progress_sha256": digest(source_job / "progress.json"),
            "pending_count": len(pending), "selection": "checkpoint_status_exactly_pending",
            "order": "source_manifest_order", "overlap_count": 0,
            "parts": part_reports, "excluded_count": len(excluded),
            "excluded_manifest": excluded_path.name, "excluded_sha256": digest(excluded_path),
        }
        save("split-summary.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-size", type=int, default=3000)
    parser.add_argument("--expected-pending", type=int, default=5553)
    args = parser.parse_args()
    summary = split_pending(args.source_job, args.output_dir, args.first_size, args.expected_pending)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
