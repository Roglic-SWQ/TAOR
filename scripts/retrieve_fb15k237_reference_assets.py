#!/usr/bin/env python3
"""Collect directly linked Wikimedia reference assets without running generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--entity-key", action="append", help="Repeat to select originally missing Freebase MIDs")
    parser.add_argument("--limit", type=int, help="Process the first N selected entities")
    parser.add_argument("--max-assets", type=int, help="Maximum directly associated files per entity (default: 3)")
    parser.add_argument("--thumbnail-width", type=int, help="Commons preview width (default: 1024)")
    parser.add_argument("--metadata-only", action="store_true", default=None, help="Save file metadata without downloading images")
    parser.add_argument("--cache-dir", type=Path, help="Default: <output-dir>/http_cache")
    parser.add_argument("--offline", action="store_true", help="Use existing verified cache entries only")
    parser.add_argument("--resume", action="store_true", help="Reuse scope and configuration from output-dir")
    parser.add_argument("--retry-failed", action="store_true", help="Retry error/partial entities on resume")
    parser.add_argument("--refresh", action="store_true", help="On resume, refetch all selected entities and cached responses")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--request-interval", type=float, default=0.5)
    parser.add_argument("--maxlag", type=int, default=5, help="Wikimedia replication lag threshold in seconds (default: 5)")
    parser.add_argument("--review", action="store_true", help="Run source, blind-visual and usage review after collection")
    parser.add_argument("--qwen-endpoint", default="http://127.0.0.1:12345/v1")
    parser.add_argument("--review-timeout", type=float, default=90)
    args = parser.parse_args(argv)
    if (args.retry_failed or args.refresh) and not args.resume:
        parser.error("--retry-failed and --refresh require --resume")
    if args.offline and args.refresh:
        parser.error("--offline and --refresh cannot be combined")
    sys.path.insert(0, str(PROJECT))
    from mmkgc.reference_assets.client import WikimediaClient
    from mmkgc.reference_assets.service import run_collection

    try:
        saved = json.loads((args.output_dir / "run_config.json").read_text()) if args.resume else {}
        dataset = args.dataset_dir or Path(saved.get("dataset_dir", PROJECT / "datasets/FB15k-237"))
        keys = args.entity_key if args.entity_key is not None else saved.get("entity_keys")
        download = not args.metadata_only if args.metadata_only is not None else saved.get("download", True)
        max_assets = args.max_assets if args.max_assets is not None else saved.get("max_assets", 3)
        width = args.thumbnail_width if args.thumbnail_width is not None else saved.get("thumbnail_width", 1024)
        cache = args.cache_dir or args.output_dir / "http_cache"
        client = WikimediaClient(cache, offline=args.offline, refresh=args.refresh, timeout=args.timeout,
                                  retries=args.retries, interval=args.request_interval, maxlag=args.maxlag)
        summary = run_collection(dataset, args.output_dir, client, entity_keys=keys, limit=args.limit,
            download=download, max_assets=max_assets, thumbnail_width=width, resume=args.resume,
            retry_failed=args.retry_failed, refresh=args.refresh)
        if args.review:
            from mmkgc.reference_assets.review import QwenReferenceReviewer, run_reviews
            reviewer = QwenReferenceReviewer(args.output_dir / "review_cache", endpoint=args.qwen_endpoint,
                timeout=args.review_timeout, offline=args.offline)
            summary = run_reviews(args.output_dir, reviewer)
        print(json.dumps({**summary, "report": str((args.output_dir / "review.html").resolve())},
                         ensure_ascii=False, indent=2))
        return 1 if summary["review_error_entities"] or any(
            summary["status_counts"].get(status, 0) for status in ("error", "download_failed", "partial")) else 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Reference collection failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
