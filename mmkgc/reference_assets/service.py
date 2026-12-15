"""Exact Freebase alignment and directly associated Commons assets only."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import quote

from .client import WikimediaUnavailable, digest, now, save_json


SCHEMA_VERSION = "fb15k237_reference_assets_v1"
IMAGE_PROPERTIES = {"P18": "image", "P154": "logo", "P3383": "poster"}
ATTRIBUTE_PROPERTIES = ("P31", "P17", "P131", "P569", "P571", "P577", "P361")
RETRY_STATUSES = {"error", "download_failed", "partial"}


def active_claims(item, property_id):
    return [claim for claim in item.get("claims", {}).get(property_id, [])
            if claim.get("rank") != "deprecated"
            and claim.get("mainsnak", {}).get("snaktype") == "value"]


def claim_value(claim):
    return claim["mainsnak"].get("datavalue", {}).get("value")


def normalized_name(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def entity_filename(key):
    if not re.fullmatch(r"/m/[A-Za-z0-9_]+", key):
        raise ValueError("Invalid Freebase MID: " + key)
    return key.lstrip("/").replace("/", "_") + ".json"


def load_targets(dataset_dir):
    """Validate the complete original missing scope without reading held-out triples."""
    dataset = Path(dataset_dir).resolve()
    filenames = ("entities.txt", "entity2text.txt", "entity2textlong.txt",
                 "image_alignment/entity2images.json", "image_alignment/missing_images.tsv")
    hashes = {name: digest((dataset / name).read_bytes()) for name in filenames}
    keys = [line.strip() for line in (dataset / "entities.txt").read_text().splitlines() if line.strip()]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate dataset entity IDs")
    for key in keys:
        entity_filename(key)

    def text_mapping(filename):
        values = {}
        for line in (dataset / filename).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            key, separator, value = line.partition("\t")
            if key in values:
                raise ValueError("Duplicate text key: " + key)
            values[key] = value.strip() if separator else ""
        return values

    names, descriptions = text_mapping("entity2text.txt"), text_mapping("entity2textlong.txt")
    index = json.loads((dataset / "image_alignment/entity2images.json").read_text())
    if not isinstance(index, dict):
        raise ValueError("Image index must be an object")
    for key in keys:
        images = index.get(key, [])
        if not isinstance(images, list) or any(not isinstance(image, str) or not image.strip() for image in images):
            raise ValueError("Invalid image index for " + key)
    missing = {key for key in keys if not index.get(key)}
    with (dataset / "image_alignment/missing_images.tsv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    listed = [row["entity_id"] for row in rows]
    if len(listed) != len(set(listed)) or set(listed) != missing:
        raise ValueError("Original missing-image list disagrees with current image coverage")
    targets = [{"entity_id": number, "entity_key": key, "label": names.get(key) or key,
                "description": descriptions.get(key, "")}
               for number, key in enumerate(keys) if key in missing]
    return targets, hashes


def identity_record(target, item, requested_ids, proof):
    labels = {language: row["value"] for language, row in item.get("labels", {}).items()}
    aliases = {language: [row["value"] for row in rows] for language, rows in item.get("aliases", {}).items()}
    matches = []
    for kind, values in (("label", {language: [value] for language, value in labels.items()}), ("alias", aliases)):
        for language, names in values.items():
            for name in names:
                if normalized_name(name) == normalized_name(target["label"]):
                    matches.append({"kind": kind, "language": language, "value": name})
    return {"status": "exact_p646", "qid": item["id"], "requested_qids": requested_ids,
            "source_url": "https://www.wikidata.org/wiki/" + item["id"],
            "revision_id": item.get("lastrevid"), "modified": item.get("modified"),
            "p646_statements": proof, "labels": labels, "aliases": aliases,
            "descriptions": {language: row["value"] for language, row in item.get("descriptions", {}).items()},
            "sitelinks": item.get("sitelinks", {}), "local_label_matches": matches,
            "key_attributes": {prop: active_claims(item, prop) for prop in ATTRIBUTE_PROPERTIES},
            "commons_categories": [claim_value(row) for row in active_claims(item, "P373")],
            "semantic_identity_review": "pending", "type_review": "pending"}


def direct_files(item):
    files = {}
    for prop, kind in IMAGE_PROPERTIES.items():
        claims = sorted(active_claims(item, prop), key=lambda row: row.get("rank") != "preferred")
        for claim in claims:
            filename = claim_value(claim)
            if not isinstance(filename, str) or not filename.strip():
                continue
            title = "File:" + filename.replace("_", " ").strip()
            record = files.setdefault(title, {"requested_title": title, "source_claims": [], "kinds": []})
            record["source_claims"].append({"property": prop, "statement": claim})
            if kind not in record["kinds"]:
                record["kinds"].append(kind)
    return list(files.values())


def retrieve_entity(target, client, output_dir, *, download=True, max_assets=3, thumbnail_width=1024):
    started, call_start = time.monotonic(), len(client.calls)
    row = {"schema_version": SCHEMA_VERSION, **target, "retrieved_at": now(), "status": "error",
           "alignment": {"status": "not_checked"}, "assets": [], "warnings": [], "timings": {},
           "auto_use_allowed": False, "accepted_reference_count": 0}
    try:
        search_started = time.monotonic()
        identifiers = client.search_mid(target["entity_key"])
        if any(not re.fullmatch(r"Q[1-9][0-9]*", identifier) for identifier in identifiers):
            raise ValueError("P646 search returned a non-item identifier")
        row["search_qids"] = identifiers
        if not identifiers:
            row["timings"]["alignment_seconds"] = round(time.monotonic() - search_started, 4)
            row.update(status="not_found", alignment={"status": "not_found"})
            return row
        items = client.entities(identifiers)
        matches = {}
        for requested_id, item in items.items():
            if "missing" in item:
                continue
            proof = [claim for claim in active_claims(item, "P646") if claim_value(claim) == target["entity_key"]]
            if proof:
                match = matches.setdefault(item["id"], {"item": item, "requested_ids": [], "proof": proof})
                match["requested_ids"].append(requested_id)
        row["timings"]["alignment_seconds"] = round(time.monotonic() - search_started, 4)
        if len(matches) != 1:
            status = "ambiguous" if matches else "id_conflict"
            row.update(status=status, alignment={"status": status, "matching_qids": list(matches)})
            return row
        match = next(iter(matches.values()))
        item = match["item"]
        row["alignment"] = identity_record(target, item, match["requested_ids"], match["proof"])
        types = [claim_value(claim).get("id") for claim in active_claims(item, "P31")
                 if isinstance(claim_value(claim), dict) and claim_value(claim).get("id")]
        if "Q4167410" in types:
            row["status"] = "disambiguation_item"
            row["warnings"].append("Wikidata item is a disambiguation page; no assets collected")
            return row
        row["alignment"]["types"] = {qid: {} for qid in types}
        try:
            row["alignment"]["types"] = {qid: value.get("labels", {}) for qid, value in
                client.entities(types, props="labels|descriptions").items()}
        except Exception as exc:
            if isinstance(exc, WikimediaUnavailable):
                raise
            row["warnings"].append(f"Type labels unavailable: {type(exc).__name__}: {exc}")
        if not row["alignment"]["local_label_matches"]:
            row["warnings"].append("Local label did not exactly match Wikidata labels/aliases; review the identity")
        if not types:
            row["warnings"].append("No non-deprecated P31 type; manual type review required")
        inventory = direct_files(item)
        row["direct_file_count"] = len(inventory)
        row["direct_file_inventory"] = inventory
        if not inventory:
            row["status"] = "no_direct_image"
            return row
        known_hashes = {}
        for number, source in enumerate(inventory[:max_assets], 1):
            asset = {**source, "asset_id": f"asset_{number:03d}", "status": "error",
                     "review_status": "pending", "auto_use_allowed": False,
                     "appearance_reference_approved": False,
                     "usage": "identity_material_pending_review", "timings": {}}
            row["assets"].append(asset)
            phase, before = "metadata_seconds", time.monotonic()
            try:
                info = client.commons_file(source["requested_title"], thumbnail_width)
                asset["timings"]["metadata_seconds"] = round(time.monotonic() - before, 4)
                if info is None:
                    asset["status"] = "commons_file_missing"
                    continue
                asset["commons"] = info
                asset["source_url"] = "https://commons.wikimedia.org/wiki/" + quote(info["title"].replace(" ", "_"))
                asset["metadata"] = info.get("extmetadata", {})
                if "logo" in source["kinds"] or "poster" in source["kinds"]:
                    asset["usage"] = "identity_material_only_pending_review"
                if not download:
                    asset["status"] = "metadata_only"
                    continue
                url = info.get("thumburl") or info.get("url")
                if not url:
                    raise ValueError("Commons did not provide a download URL")
                phase, before = "download_seconds", time.monotonic()
                downloaded = client.download(url, Path(output_dir) / "assets", source_sha1=info.get("sha1", ""))
                asset["timings"]["download_seconds"] = round(time.monotonic() - before, 4)
                asset.update(status="downloaded", download=downloaded,
                             local_path="assets/" + downloaded["filename"])
                checksum = downloaded["sha256"]
                if checksum in known_hashes:
                    asset["duplicate_of"] = known_hashes[checksum]
                else:
                    known_hashes[checksum] = asset["asset_id"]
            except Exception as exc:
                asset["timings"][phase] = round(time.monotonic() - before, 4)
                asset.update(status="error", error_type=type(exc).__name__, error_message=str(exc))
                if isinstance(exc, WikimediaUnavailable):
                    break
        available = sum(asset["status"] in {"downloaded", "metadata_only"} for asset in row["assets"])
        row["status"] = ("assets_available" if available == len(row["assets"]) else
                         "partial" if available else "download_failed")
    except Exception as exc:
        if "alignment_seconds" not in row["timings"]:
            row["timings"]["alignment_seconds"] = round(time.monotonic() - started, 4)
        row.update(status="error", error_type=type(exc).__name__, error_message=str(exc))
    finally:
        row["requests"] = client.calls[call_start:]
        row["timings"]["total_seconds"] = round(time.monotonic() - started, 4)
    return row


def verify_assets(row, output_dir, *, require_download):
    root = Path(output_dir).resolve()
    for asset in row.get("assets", []):
        if asset.get("status") != "downloaded":
            if require_download and asset.get("status") == "metadata_only":
                return False
            continue
        path = (root / asset["local_path"]).resolve()
        if not path.is_relative_to(root / "assets") or not path.is_file():
            return False
        if digest(path.read_bytes()) != asset["download"]["sha256"]:
            return False
    return True


def summarize(rows, total):
    hashes = {asset["download"]["sha256"] for row in rows for asset in row["assets"]
              if asset["status"] == "downloaded"}
    assets = [asset for row in rows for asset in row["assets"]]
    return {"schema_version": SCHEMA_VERSION, "updated_at": now(), "target_entities": total,
            "processed_entities": len(rows), "collection_complete": len(rows) == total,
            "status_counts": dict(Counter(row["status"] for row in rows)),
            "aligned_entities": sum(row["alignment"]["status"] == "exact_p646" for row in rows),
            "entities_with_direct_images": sum(row.get("direct_file_count", 0) > 0 for row in rows),
            "entities_with_downloads": sum(any(asset["status"] == "downloaded" for asset in row["assets"]) for row in rows),
            "unique_downloaded_images": len(hashes), "accepted_reference_count": 0,
            "reviewed_entities": sum(row.get("reference_review", {}).get("status") == "reviewed" for row in rows),
            "review_error_entities": sum(row.get("reference_review", {}).get("status") in {"error", "partial"} for row in rows),
            "review_decision_counts": dict(Counter(asset["review"]["decision"] for asset in assets if asset.get("review"))),
            "appearance_eligible_count": sum(asset.get("appearance_reference_approved", False) for asset in assets),
            "review_seconds": round(sum(row.get("reference_review", {}).get("seconds", 0) for row in rows), 4),
            "scoring_status": "not_evaluated", "generation_connected": False,
            "total_entity_seconds": round(sum(row["timings"]["total_seconds"] for row in rows), 4)}


def run_collection(dataset_dir, output_dir, client, *, entity_keys=None, limit=None,
                   download=True, max_assets=3, thumbnail_width=1024, resume=False,
                   retry_failed=False, refresh=False):
    import fcntl
    from .report import write_reports

    if max_assets <= 0 or thumbnail_width < 64 or (limit is not None and limit <= 0):
        raise ValueError("Invalid collection limits")
    dataset, root = Path(dataset_dir).resolve(), Path(output_dir).resolve()
    if root.is_relative_to(dataset) or Path(client.cache_dir).resolve().is_relative_to(dataset):
        raise ValueError("Outputs and cache must stay outside the source dataset")
    targets, input_hashes = load_targets(dataset)
    if entity_keys is not None:
        if len(entity_keys) != len(set(entity_keys)) or not set(entity_keys) <= {row["entity_key"] for row in targets}:
            raise ValueError("Requested entities must be a unique subset of the original missing scope")
        targets = [row for row in targets if row["entity_key"] in set(entity_keys)]
    if limit is not None:
        targets = targets[:limit]
    if not targets:
        raise ValueError("No missing-image entities selected")
    config = {"schema_version": SCHEMA_VERSION, "dataset_dir": str(dataset),
              "input_sha256": input_hashes, "entity_keys": [row["entity_key"] for row in targets],
              "download": download, "max_assets": max_assets, "thumbnail_width": thumbnail_width}
    config_path = root / "run_config.json"
    if resume:
        saved = json.loads(config_path.read_text())
        if saved != config:
            raise ValueError("Resume configuration or source dataset changed; use a new output directory")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError("Output directory is not empty; use --resume")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another collector owns this output directory") from None
        if not resume:
            save_json(config_path, config)
        rows = {}
        for target in targets:
            path = root / "entities" / entity_filename(target["entity_key"])
            if resume and path.exists():
                previous = json.loads(path.read_text())
                if previous["entity_key"] != target["entity_key"] or previous.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError("Entity checkpoint does not match its target")
                rows[target["entity_key"]] = previous
        ordered = lambda: [rows[target["entity_key"]] for target in targets if target["entity_key"] in rows]
        write_reports(root, ordered(), summarize(ordered(), len(targets)))
        try:
            for number, target in enumerate(targets, 1):
                previous = rows.get(target["entity_key"])
                if (previous and not refresh and not (retry_failed and previous["status"] in RETRY_STATUSES)
                        and verify_assets(previous, root, require_download=download)):
                    print(f"[{number}/{len(targets)}] {target['entity_key']} cached {previous['status']}", flush=True)
                    continue
                row = retrieve_entity(target, client, root, download=download,
                                      max_assets=max_assets, thumbnail_width=thumbnail_width)
                save_json(root / "entities" / entity_filename(target["entity_key"]), row)
                rows[target["entity_key"]] = row
                write_reports(root, ordered(), summarize(ordered(), len(targets)))
                print(f"[{number}/{len(targets)}] {target['label']} ({target['entity_key']}): {row['status']}", flush=True)
                if (row.get("error_type") == "WikimediaUnavailable" or any(
                        asset.get("error_type") == "WikimediaUnavailable" for asset in row["assets"])):
                    print("Wikimedia service unavailable after retries; progress saved. Resume later with --retry-failed.", flush=True)
                    break
        finally:
            write_reports(root, ordered(), summarize(ordered(), len(targets)))
        return summarize(ordered(), len(targets))
