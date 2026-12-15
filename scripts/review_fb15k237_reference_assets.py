#!/usr/bin/env python3
"""Review collected reference assets with an existing Qwen-VL service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing reference collection directory")
    parser.add_argument("--qwen-endpoint", default="http://127.0.0.1:12345/v1")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--entity-key", action="append", help="Review a subset of the saved entity scope")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--offline", action="store_true", help="Replay only matching validated review caches")
    parser.add_argument("--force", action="store_true", help="Repeat reviews and model calls; archive previous judgments")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(PROJECT))
    from mmkgc.reference_assets.review import QwenReferenceReviewer, run_reviews

    try:
        reviewer = QwenReferenceReviewer(args.output_dir / "review_cache", endpoint=args.qwen_endpoint,
            model=args.qwen_model, timeout=args.timeout, offline=args.offline, force=args.force)
        summary = run_reviews(args.output_dir, reviewer, entity_keys=args.entity_key, force=args.force)
        print(json.dumps({**summary, "report": str((args.output_dir / "review.html").resolve())}, ensure_ascii=False, indent=2))
        return 1 if summary["review_error_entities"] else 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Reference review failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
