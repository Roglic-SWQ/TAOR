"""Package existing, judged MKG-Y text/image completions without running models.

Source files are read only. Original IDs and graph splits are preserved exactly;
only accepted selected modalities fill previously missing/placeholder modalities.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
CORE = ("entity2id.txt", "relation2id.txt", "relation_info.json", "train.txt", "valid.txt", "test.txt", "ent_links.tsv")
IMAGE_COMPONENTS = ("gpt4omini_judge", "clip", "blip_itm")
VIEWS = ("original", "text_only", "image_only", "both", "both_no_annotations")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def tsv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def safe_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Path must remain inside dataset: " + str(relative))
    result = root / relative
    result.resolve().relative_to(root.resolve())
    return result


def mapping(path):
    result, used = {}, set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, raw_id = line.rsplit(None, 1)
        value = int(raw_id)
        if key in result or value in used:
            raise ValueError("Duplicate mapping: " + str(path))
        result[key] = value
        used.add(value)
    if used != set(range(len(result))):
        raise ValueError("Entity/relation IDs must already be zero-based and contiguous")
    return dict(sorted(result.items(), key=lambda pair: pair[1]))


def usable_text(text):
    return isinstance(text, str) and bool(text.strip()) and "disambiguation" not in text.casefold()


def ranking_rows(data, modality):
    section = data.get(f"{modality}_ranking", {})
    rows = {r["candidate_id"]: r for r in section.get("ranked_candidates", [])}
    for row in section.get("rejected_candidates", []):
        rows.setdefault(row["candidate_id"], row)
    return section.get("best_candidate_id"), rows


def selected_is_valid(row, components):
    values = row.get("scores", {}).get("components", {})
    return (row.get("gate", {}).get("decision") == "pass"
            and all(type(values.get(key)) in {int, float} and math.isfinite(values[key]) for key in components)
            and type(row.get("final_score")) in {int, float} and math.isfinite(row["final_score"])
            and row.get("repair_eligible") is not False and row.get("expression_eligible") is not False)


class Audit:
    def __init__(self, source):
        self.source = source.resolve()
        self.inputs = {}

    def read(self, path):
        path = Path(path).resolve()
        self.inputs[str(path)] = sha(path)
        return load(path)

    def job(self, root):
        root = Path(root).resolve()
        config = self.read(root / "job_config.json")
        if Path(config["dataset_dir"]).resolve() != self.source or config.get("graph_split") != "train":
            raise ValueError("Completion jobs must use this source dataset and graph_split=train: " + str(root))
        bound = set()
        for raw_path, expected in config.get("input_sha256", {}).items():
            path = Path(raw_path)
            path = path if path.is_absolute() else self.source / path
            if path.is_relative_to(self.source):
                if not path.is_file() or sha(path) != expected:
                    raise ValueError("Completion source fingerprint mismatch: " + str(path))
                bound.add(path.relative_to(self.source).as_posix())
        if not {"entity2id.txt", "relation2id.txt", "train.txt", "entity_info.json"} <= bound:
            raise ValueError("Completion job does not bind required source files: " + str(root))
        return config


def collect_texts(audit, root, entities, missing):
    selected, last_states, jobs, seen = {}, {}, [], set()
    while root is not None:
        root = Path(root).resolve()
        if root in seen:
            raise ValueError("Cycle in text-job ancestry")
        seen.add(root)
        config = audit.job(root)
        states = audit.read(root / "entity_status.json")
        jobs.append(str(root))
        for key, state in states.items():
            if key not in missing:
                continue
            last_states.setdefault(key, {"status": state.get("status"), "source_job": str(root)})
            if key in selected or state.get("status") not in {"completed", "diversity_shortfall"}:
                continue
            if state.get("scoring_status") not in {"completed", "partial"}:
                continue
            if state.get("ranking_status") not in {"completed", "degraded"}:
                continue
            directory = Path(state["entity_dir"]).resolve()
            directory.relative_to(root)
            rank_path = directory / "4_kg_aware_candidate_consistency_ranking.json"
            ranking = audit.read(rank_path)["data"]
            best, rows = ranking_rows(ranking, "text")
            if best != state.get("best_text_candidate_id") or best is None:
                raise ValueError("Text winner differs between state and ranking: " + key)
            row = rows[best]
            if not selected_is_valid(row, ("gpt4omini_judge",)):
                raise ValueError("Selected text has no valid judgment: " + key)
            candidates = audit.read(directory / "text_candidates.json")
            candidate = next(c for c in candidates if c["candidate_id"] == best)
            text = candidate.get("generated_content", {}).get("value", "")
            if not usable_text(text):
                raise ValueError("Selected text is empty or a disambiguation placeholder: " + key)
            if candidate.get("source_candidate_id") and row.get("repair_eligible") is not True:
                raise ValueError("Unaccepted text repair cannot be exported: " + key)
            selected[key] = {"entity_key": key, "entity_id": entities[key], "candidate_id": best,
                "source_job": str(root), "source_ranking_file": str(rank_path), "text": text,
                "text_sha256": text_sha(text), "final_score": row["final_score"],
                "entity_status": state["status"], "scoring_status": state["scoring_status"],
                "candidate_budget_shortfall": state["status"] == "diversity_shortfall",
                "is_repair": bool(candidate.get("source_candidate_id")),
                "evidence": {"selected_judgment": row, "selected_generation": candidate}}
        parent = config.get("skip_completed_from")
        root = Path(parent) if parent else None
    return selected, last_states, jobs


def collect_images(audit, roots, entities, missing):
    selected, states = {}, {}
    for root in roots:
        root = Path(root).resolve()
        audit.job(root)
        manifest = audit.read(root / "entity_manifest.json")
        for item in manifest:
            key = item["entity_key"]
            if key not in missing or item["entity_id"] != entities[key]:
                raise ValueError("Image completion does not target an originally missing entity: " + key)
            checkpoint = audit.read(root / "checkpoints" / (key + ".json"))
            states[key] = {"status": checkpoint.get("status"), "source_job": str(root)}
            if checkpoint.get("status") != "completed":
                continue
            directory = Path(checkpoint["artifact_dir"]).resolve()
            directory.relative_to(root)
            rank_path = directory / "4_kg_aware_candidate_consistency_ranking.json"
            ranking = audit.read(rank_path)["data"]
            best, rows = ranking_rows(ranking, "image")
            if not best:
                continue
            row = rows[best]
            if not selected_is_valid(row, IMAGE_COMPONENTS):
                raise ValueError("Selected image has invalid scoring: " + key)
            if key in selected:
                raise ValueError("Full image scoring jobs overlap: " + key)
            record = image_record(audit, key, entities[key], root, directory, rank_path, row)
            if record["has_program_added_text"]:
                source_id = row.get("source_candidate_id")
                previous = rows.get(source_id)
                if previous is None or not selected_is_valid(previous, IMAGE_COMPONENTS):
                    raise ValueError("Annotated winner lacks a valid unannotated source candidate: " + key)
                alternative = image_record(audit, key, entities[key], root, directory, rank_path, previous)
                if alternative["has_program_added_text"]:
                    raise ValueError("Annotation alternative must not contain program-added text: " + key)
                record["without_annotation"] = alternative
            selected[key] = record
    return selected, states


def image_record(audit, key, entity_id, root, directory, rank_path, row):
    cid = row["candidate_id"]
    if Path(cid).name != cid:
        raise ValueError("Invalid candidate ID")
    path = directory / "generated_images" / f"{cid}.png"
    metadata = audit.read(path.with_suffix(".json"))
    if metadata.get("candidate_id") != cid or metadata.get("entity_key") != key:
        raise ValueError("Image metadata has the wrong identity: " + key)
    digest = sha(path)
    if row.get("source_candidate_id") and not (row.get("expression_eligible") is True or row.get("repair_eligible") is True):
        raise ValueError("Unaccepted reflection image cannot be exported: " + key)
    annotation = bool(metadata.get("image_text_edit"))
    if annotation:
        check = metadata.get("image_text_verification") or {}
        if check.get("status") != "passed" or check.get("image_sha256") != digest:
            raise ValueError("Annotated image does not match its successful text recognition: " + key)
    return {"entity_key": key, "entity_id": entity_id, "candidate_id": cid,
        "source_job": str(root), "source_ranking_file": str(rank_path), "source_image": str(path),
        "image_sha256": digest, "final_score": row["final_score"], "is_reflection": bool(row.get("source_candidate_id")),
        "has_program_added_text": annotation, "prompt": metadata["positive_prompt"],
        "evidence": {"selected_judgment": row, "image_metadata": metadata}}


def apply_reflections(audit, job, recovery, selected):
    if job is None:
        return
    job, recovery = Path(job).resolve(), Path(recovery).resolve()
    audit.job(job)
    summary = audit.read(recovery / "summary.json")
    if summary.get("status") != "completed":
        raise ValueError("Reflection scoring recovery has not finished")
    for result in summary["entities"]:
        if result.get("accepted") is not True:
            continue
        key = result["entity_key"]
        if key not in selected:
            raise ValueError("Reflection has no previously scored source image")
        rank_path = recovery / key / "ranking.json"
        ranking = audit.read(rank_path)["data"]
        best, rows = ranking_rows(ranking, "image")
        if best != result.get("best_candidate_id"):
            raise ValueError("Reflection summary and recovered ranking disagree")
        row = rows[best]
        if not selected_is_valid(row, IMAGE_COMPONENTS) or not row.get("source_candidate_id"):
            raise ValueError("Reflection winner did not pass scoring")
        if not (row.get("image_reflection_review") or {}).get("comparison"):
            raise ValueError("Reflection winner lacks a paired visual review")
        new = image_record(audit, key, selected[key]["entity_id"], job, job / "entities" / key, rank_path, row)
        if new["image_sha256"] != result.get("new_image_sha256"):
            raise ValueError("Reflection summary and selected image fingerprint disagree")
        new["without_annotation"] = selected[key]
        selected[key] = new


def triples(source, entities, relations):
    data = {}
    for split in ("train", "valid", "test"):
        rows = []
        for number, line in enumerate((source / f"{split}.txt").read_text().splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) == 4 and parts[-1] == ".":
                parts.pop()
            if len(parts) != 3:
                raise ValueError(f"Malformed triple: {split}:{number}")
            head, relation, tail = parts
            rows.append((entities[head], relations[relation], entities[tail]))
        data[split] = np.asarray(rows, dtype=np.int64).reshape((-1, 3))
    return data


def plan(args):
    source = args.source_dataset.resolve()
    audit = Audit(source)
    entities, relations = mapping(source / "entity2id.txt"), mapping(source / "relation2id.txt")
    info = audit.read(source / "entity_info.json")
    original_images = audit.read(source / "image_alignment/entity2images.json")
    original_id_images = audit.read(source / "image_alignment/entity_id2images.json")
    if set(info) != set(entities) or set(original_images) != set(entities):
        raise ValueError("Source modalities must cover exactly the entity mapping")
    for key, entity_id in entities.items():
        if original_images[key] != original_id_images[str(entity_id)]:
            raise ValueError("Source image indexes disagree: " + key)
    text_missing = {k for k in entities if not usable_text(info[k].get("description", ""))}
    image_missing = {k for k in entities if not original_images[k]}
    selected_texts, text_states, text_jobs = collect_texts(audit, args.text_job, entities, text_missing)
    selected_images, image_states = collect_images(audit, args.image_job, entities, image_missing)
    apply_reflections(audit, args.reflection_job, args.reflection_results, selected_images)
    generation = args.image_generation_job.resolve()
    audit.job(generation)
    for key in image_missing - set(selected_images):
        path = generation / "checkpoints" / (key + ".json")
        if path.is_file():
            row = audit.read(path)
            image_states.setdefault(key, {"status": row["status"], "source_job": str(generation),
                                         "reason": row.get("error_message") or row.get("error_type")})
    graph = triples(source, entities, relations)
    summary = {"dataset_name": args.output_dataset.name, "created_at": now(), "entities": len(entities),
        "relations": len(relations), "triples": {split: len(rows) for split, rows in graph.items()},
        "original_text_entities": len(entities) - len(text_missing), "original_image_entities": len(entities) - len(image_missing),
        "original_missing_text_entities": len(text_missing), "original_missing_image_entities": len(image_missing),
        "added_text_entities": len(selected_texts), "added_image_entities": len(selected_images),
        "remaining_missing_text_entities": len(text_missing - set(selected_texts)),
        "remaining_missing_image_entities": len(image_missing - set(selected_images)),
        "text_entities_with_candidate_budget_shortfall": sum(r["candidate_budget_shortfall"] for r in selected_texts.values()),
        "text_entities_with_partial_scoring": sum(r["scoring_status"] == "partial" for r in selected_texts.values()),
        "annotated_reflection_images": sum(r["has_program_added_text"] for r in selected_images.values()),
        "text_source_jobs": text_jobs, "image_source_jobs": [str(p.resolve()) for p in args.image_job],
        "reflection_results": str(args.reflection_results.resolve()) if args.reflection_results else None}
    return locals()


def copy_verified(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    # Ordinary copies detach this dataset from mutable original/output folders.
    shutil.copy2(source, target)
    if sha(target) != expected:
        raise ValueError("Copied image fingerprint mismatch: " + str(source))
    if source.stat().st_dev == target.stat().st_dev and source.stat().st_ino == target.stat().st_ino:
        raise ValueError("Source and exported image must not share an inode")
    return target.stat().st_size


def build(args):
    p = plan(args)
    summary = p["summary"]
    if args.plan_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary
    output = args.output_dataset.resolve()
    source = p["source"]
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing dataset: " + str(output))
    if source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("Output and original dataset must be separate directories")
    staging = output.with_name("." + output.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    save(staging / "BUILDING.json", {"started_at": now(), "target": str(output)})
    entities, info = p["entities"], p["info"]
    texts, images = p["selected_texts"], p["selected_images"]
    original_images = p["original_images"]
    core_hashes = {}
    for name in CORE:
        shutil.copy2(source / name, staging / name)
        core_hashes[name] = sha(source / name)
        p["audit"].inputs[str(source / name)] = core_hashes[name]
    save(staging / "completion_metadata/original_entity_info.json", info)
    save(staging / "completion_metadata/original_entity2images.json", original_images)
    save(staging / "completion_metadata/export_config.json", {
        key: [str(p) for p in value] if isinstance(value, list) else str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()})
    p["audit"].inputs[str(source / "image_alignment/images_manifest.tsv")] = sha(source / "image_alignment/images_manifest.tsv")
    with (source / "image_alignment/images_manifest.tsv").open(encoding="utf-8-sig", newline="") as stream:
        originals = list(csv.DictReader(stream, delimiter="\t"))
    expected_paths = {path for paths in original_images.values() for path in paths}
    if {r["image_path"] for r in originals} != expected_paths or len(originals) != len(expected_paths):
        raise ValueError("Source image manifest and image indexes disagree")
    operations, manifest, image_bytes = [], [], 0
    for row in originals:
        key = row["entity_name"]
        if entities.get(key) != int(row["entity_id"]) or row["image_path"] not in original_images[key]:
            raise ValueError("Original image manifest has mismatched entity IDs")
        rel = row["image_path"]
        operations.append((safe_path(source, rel), safe_path(staging, rel), row["sha256"]))
        manifest.append({"entity_id": entities[key], "entity_key": key, "image_path": rel,
                         "sha256": row["sha256"], "source": "original", "candidate_id": "",
                         "width": row["width"], "height": row["height"], "format": row["format"]})
    from PIL import Image
    completed_images = deepcopy(original_images)
    for key, row in images.items():
        rel = f"images_by_id/{entities[key]}/generated.png"
        operations.append((Path(row["source_image"]), staging / rel, row["image_sha256"]))
        completed_images[key] = [rel]
        with Image.open(row["source_image"]) as image:
            width, height, fmt = image.width, image.height, image.format
            image.verify()
        manifest.append({"entity_id": entities[key], "entity_key": key, "image_path": rel,
            "sha256": row["image_sha256"], "source": "generated_annotation" if row["has_program_added_text"] else "generated",
            "candidate_id": row["candidate_id"], "width": width, "height": height, "format": fmt})
        row["exported_image"] = rel
        if row.get("without_annotation"):
            previous = row["without_annotation"]
            rel = f"ablation_assets/images_by_id/{entities[key]}/without_annotation.png"
            operations.append((Path(previous["source_image"]), staging / rel, previous["image_sha256"]))
            previous["exported_image"] = rel
    print(json.dumps({"event": "COPY_START", "files": len(operations), "workers": args.workers}), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, size in enumerate(executor.map(lambda op: copy_verified(*op), operations), 1):
            image_bytes += size
            if index % 5000 == 0 or index == len(operations):
                print(json.dumps({"event": "COPIED_AND_HASH_VERIFIED", "files": index, "bytes": image_bytes}), flush=True)
    finalized_info = deepcopy(info)
    provenance, text_rows = [], []
    masks = {name: np.zeros(len(entities), dtype=np.bool_) for name in
             ("original_text", "original_image", "completed_text", "completed_image", "generated_text", "generated_image", "image_annotation")}
    by_id_text, by_id_image = {}, {}
    for key, eid in entities.items():
        original_text = info[key].get("description", "") if usable_text(info[key].get("description", "")) else ""
        current_text = texts[key]["text"] if key in texts else original_text
        paths = completed_images[key]
        finalized_info[key]["description"] = current_text
        by_id_text[str(eid)] = current_text
        by_id_image[str(eid)] = paths[0] if paths else None
        text_source = "generated" if key in texts else "original" if original_text else "missing"
        text_rows.append({"entity_id": eid, "entity_key": key, "label": info[key].get("label", key),
            "text": current_text, "source": text_source, "status": "available" if current_text else "missing",
            "text_sha256": text_sha(current_text)})
        for name, value in (("original_text", bool(original_text)), ("original_image", bool(original_images[key])),
            ("completed_text", bool(current_text)), ("completed_image", bool(paths)),
            ("generated_text", key in texts), ("generated_image", key in images),
            ("image_annotation", key in images and images[key]["has_program_added_text"])):
            masks[name][eid] = value
        provenance.append({"entity_id": eid, "entity_key": key, "label": info[key].get("label", key),
            "original_text_available": bool(original_text), "original_images": original_images[key],
            "text_source": text_source, "text_sha256": text_sha(current_text), "image_paths": paths,
            "primary_image": paths[0] if paths else None,
            "text_completion": {k:v for k,v in texts[key].items() if k not in ("text", "evidence")} if key in texts else None,
            "image_completion": {k:v for k,v in images[key].items() if k not in ("evidence", "without_annotation")} if key in images else None})
    save(staging / "entity_info.json", finalized_info)
    save(staging / "text_by_id.json", by_id_text)
    save(staging / "primary_image_by_id.json", by_id_image)
    tsv(staging / "entity_texts.tsv", text_rows, ("entity_id", "entity_key", "label", "text", "source", "status", "text_sha256"))
    for filename, rows in (("entity2text.txt", ((eid, " ".join(by_id_text[str(eid)].split())) for eid in entities.values())),
                           ("entity2image.txt", ((eid, by_id_image[str(eid)] or "") for eid in entities.values()))):
        with (staging / filename).open("w", encoding="utf-8") as stream:
            for eid, value in rows:
                stream.write(f"{eid}\t{value}\n")
    save(staging / "image_alignment/entity2images.json", completed_images)
    save(staging / "image_alignment/entity_id2images.json", {str(eid): completed_images[key] for key,eid in entities.items()})
    tsv(staging / "image_alignment/images_manifest.tsv", sorted(manifest, key=lambda r: (r["entity_id"], r["image_path"])),
        ("entity_id", "entity_key", "image_path", "sha256", "source", "candidate_id", "width", "height", "format"))
    jsonl(staging / "completion_metadata/entity_provenance.jsonl", provenance)
    for modality, selected in (("text", texts), ("image", images)):
        records = []
        for key in sorted(selected, key=entities.get):
            row = selected[key]
            evidence_file = f"completion_metadata/selected_evidence/{modality}/{entities[key]}.json"
            save(staging / evidence_file, row["evidence"])
            records.append({**{k:v for k,v in row.items() if k not in ("evidence", "without_annotation")}, "evidence_file": evidence_file})
        jsonl(staging / f"completion_metadata/generated_{modality}_manifest.jsonl", records)
    alternatives = []
    for key, row in images.items():
        if row.get("without_annotation"):
            previous = row["without_annotation"]
            evidence_file = f"completion_metadata/selected_evidence/image_before_annotation/{entities[key]}.json"
            save(staging / evidence_file, previous["evidence"])
            alternatives.append({**{k:v for k,v in previous.items() if k != "evidence"}, "evidence_file": evidence_file})
    jsonl(staging / "completion_metadata/annotation_alternatives.jsonl", alternatives)
    missing_texts = [{"entity_id": entities[k], "entity_key": k, **p["text_states"].get(k, {"status": "no_valid_selected_text"})}
                     for k in sorted(p["text_missing"] - set(texts), key=entities.get)]
    missing_images = [{"entity_id": entities[k], "entity_key": k, **p["image_states"].get(k, {"status": "no_valid_selected_image"})}
                      for k in sorted(p["image_missing"] - set(images), key=entities.get)]
    tsv(staging / "completion_metadata/missing_texts.tsv", missing_texts, ("entity_id", "entity_key", "status", "source_job"))
    tsv(staging / "image_alignment/missing_images.tsv", missing_images, ("entity_id", "entity_key", "status", "source_job", "reason"))
    masks_dir = staging / "masks"; masks_dir.mkdir()
    for name, array in masks.items():
        np.save(masks_dir / f"{name}.npy", array, allow_pickle=False)
    np.save(staging / "entity_ids.npy", np.asarray(list(entities.values()), dtype=np.int64), allow_pickle=False)
    triple_dir = staging / "triples_id"; triple_dir.mkdir()
    for split, array in p["graph"].items():
        np.save(triple_dir / f"{split}.npy", array, allow_pickle=False)
        tsv(triple_dir / f"{split}.tsv", ({"head_id":h,"relation_id":r,"tail_id":t} for h,r,t in array.tolist()),
            ("head_id", "relation_id", "tail_id"))
        with (triple_dir / f"{split}.htr.txt").open("w") as stream:
            stream.write(str(len(array)) + "\n")
            for h,r,t in array: stream.write(f"{h}\t{t}\t{r}\n")
    views = staging / "experiment_inputs"; views.mkdir()
    for view in VIEWS:
        rows = []
        for key,eid in entities.items():
            text_generated = view in {"text_only", "both", "both_no_annotations"} and key in texts
            image_generated = view in {"image_only", "both", "both_no_annotations"} and key in images
            text = texts[key]["text"] if text_generated else (info[key].get("description", "") if masks["original_text"][eid] else "")
            paths = completed_images[key] if image_generated else original_images[key]
            if view == "both_no_annotations" and image_generated and images[key].get("without_annotation"):
                paths = [images[key]["without_annotation"]["exported_image"]]
            rows.append({"entity_id": eid, "entity_key": key, "label": info[key].get("label", key),
                "text": text, "image_paths": paths, "primary_image": paths[0] if paths else None,
                "has_text": bool(text), "has_image": bool(paths), "text_is_generated": text_generated,
                "image_is_generated": image_generated,
                "image_has_program_added_text": image_generated and images[key]["has_program_added_text"] and view != "both_no_annotations"})
        jsonl(views / f"{view}.jsonl", rows)
    # Legacy KGC readers expect images/<entity_key>/*.jpg|png. Relative aliases
    # point INSIDE this export; image indexes remain the canonical all-image view.
    alias_conversions = 0
    for key,eid in entities.items():
        if by_id_image[str(eid)] is None: continue
        original = staging / by_id_image[str(eid)]
        directory = safe_path(staging, "images/" + key); directory.mkdir(parents=True, exist_ok=True)
        if original.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            alias = directory / ("image" + original.suffix.lower())
            alias.symlink_to(os.path.relpath(original, directory))
        else:
            with Image.open(original) as image:
                image.convert("RGB").save(directory / "image.png")
            alias_conversions += 1
    affected = {k for k in texts} | set(images)
    split_coverage = {}
    for split,array in p["graph"].items():
        active = set(array[:,0].tolist()) | set(array[:,2].tolist())
        selected_ids = {entities[k] for k in affected}
        targeted = np.asarray([h in selected_ids or t in selected_ids for h,r,t in array], dtype=np.bool_)
        np.save(triple_dir / f"{split}.touches_completed_entities.npy", targeted, allow_pickle=False)
        split_coverage[split] = {"unique_entities": len(active), "triples_touching_completed_entities": int(targeted.sum()),
            **{name + "_entities": sum(bool(mask[eid]) for eid in active) for name,mask in masks.items()}}
    summary.update(total_main_images=len(manifest), original_images=len(originals), image_copy_bytes=image_bytes,
        independent_copied_image_files=len(operations), legacy_image_format_conversions=alias_conversions,
        completed_text_entities=int(masks["completed_text"].sum()), completed_image_entities=int(masks["completed_image"].sum()),
        completed_both_modalities_entities=int((masks["completed_text"] & masks["completed_image"]).sum()),
        split_coverage=split_coverage, packaging_finished_at=now(),
        selection_policy="one_valid_final_text_and_image_per_missing_entity; originals preserved; accepted annotated reflections included")
    save(staging / "completion_metadata/source_inputs_sha256.json", p["audit"].inputs)
    save(staging / "dataset_summary.json", summary)
    write_readme(staging, summary)
    shutil.copy2(__file__, staging / "completion_metadata/export_script.py")
    validation = validate_export(staging, source, core_hashes, summary)
    save(staging / "validation_report.json", validation)
    (staging / "BUILDING.json").unlink()
    staging.rename(output)
    print(json.dumps({"event": "DATASET_READY", "path": str(output), **summary}, ensure_ascii=False, indent=2), flush=True)
    return summary


def validate_export(root, source, core_hashes, summary):
    entities = mapping(root / "entity2id.txt")
    indexes = load(root / "image_alignment/entity2images.json")
    id_index = load(root / "image_alignment/entity_id2images.json")
    info, primary = load(root / "entity_info.json"), load(root / "primary_image_by_id.json")
    for name, expected in core_hashes.items():
        if sha(root / name) != expected or sha(source / name) != expected:
            raise ValueError("Graph/mapping changed during export: " + name)
    for key,eid in entities.items():
        if indexes[key] != id_index[str(eid)] or primary[str(eid)] != (indexes[key][0] if indexes[key] else None):
            raise ValueError("Exported image indexes disagree")
        for path in indexes[key]:
            if not safe_path(root, path).is_file(): raise ValueError("Missing exported image: " + path)
        if primary[str(eid)]:
            folder = safe_path(root, "images/" + key)
            if not any(f.is_file() for f in folder.iterdir()): raise ValueError("Broken legacy image view")
    for view in VIEWS:
        rows = [json.loads(line) for line in (root / f"experiment_inputs/{view}.jsonl").read_text().splitlines()]
        if [r["entity_id"] for r in rows] != list(range(len(entities))): raise ValueError("Experiment view ID order changed")
        for row in rows:
            if entities[row["entity_key"]] != row["entity_id"]: raise ValueError("View key/ID mismatch")
            for path in row["image_paths"]:
                if not safe_path(root,path).is_file(): raise ValueError("Missing experiment asset")
    generated_images = map(json.loads, (root / "completion_metadata/generated_image_manifest.jsonl").read_text().splitlines())
    annotations = [row for row in generated_images if row.get("has_program_added_text")]
    alternatives = {row["entity_key"]: row for row in map(json.loads,
                    (root / "completion_metadata/annotation_alternatives.jsonl").read_text().splitlines())}
    if {row["entity_key"] for row in annotations} != set(alternatives):
        raise ValueError("Every annotated image needs an unannotated comparison asset")
    plain = {row["entity_key"]: row for row in map(json.loads,
             (root / "experiment_inputs/both_no_annotations.jsonl").read_text().splitlines())}
    for row in annotations:
        alternative = alternatives[row["entity_key"]]
        path = safe_path(root, alternative["exported_image"])
        if (alternative.get("has_program_added_text") or sha(path) != alternative["image_sha256"]
                or plain[row["entity_key"]]["image_paths"] != [alternative["exported_image"]]
                or plain[row["entity_key"]]["image_has_program_added_text"]):
            raise ValueError("Unannotated experiment view does not match its comparison asset")
    for name in ("original_text", "original_image", "completed_text", "completed_image", "generated_text", "generated_image", "image_annotation"):
        mask = np.load(root / f"masks/{name}.npy", allow_pickle=False)
        if mask.shape != (len(entities),) or mask.dtype != np.bool_: raise ValueError("Incorrect mask shape")
    text_mask = np.load(root / "masks/completed_text.npy", allow_pickle=False)
    image_mask = np.load(root / "masks/completed_image.npy", allow_pickle=False)
    if int(text_mask.sum()) != summary["completed_text_entities"] or int(image_mask.sum()) != summary["completed_image_entities"]:
        raise ValueError("Coverage does not match masks")
    for key,eid in entities.items():
        if bool(info[key]["description"]) != bool(text_mask[eid]) or bool(indexes[key]) != bool(image_mask[eid]):
            raise ValueError("Modality content and masks disagree")
    external = []
    for path in (root / "images").rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root.resolve()): external.append(str(path))
    if external: raise ValueError("Export contains external symbolic links")
    return {"status": "passed", "validated_at": now(), "entity_count": len(entities), "core_files_sha256": core_hashes,
        "entity_and_relation_ids_unchanged": True, "graph_splits_byte_identical": True,
        "all_copied_images_sha256_verified": summary["independent_copied_image_files"],
        "all_primary_paths_exist": True, "all_five_experiment_views_verified": True,
        "masks_match_exported_modalities": True, "external_symlinks": 0,
        "source_dataset_modified": False, "models_run_during_export": False}


def write_readme(root, s):
    text = f'''# {s["dataset_name"]}

原 MKG-Y 的实体、关系、训练/验证/测试划分保持不变，仅补入已有流程选出的模态。
这是一份独立数据副本。images/ 中的相对链接仅指向本数据集内部；移动整个目录仍可用。

| 项目 | 数量 |
|---|---:|
| 实体 / 关系 | {s["entities"]} / {s["relations"]} |
| train / valid / test 三元组 | {s["triples"]["train"]} / {s["triples"]["valid"]} / {s["triples"]["test"]} |
| 新增有效文本 | {s["added_text_entities"]} |
| 新增已选图片 | {s["added_image_entities"]} |
| 当前有可用文本 / 有图片实体 | {s["completed_text_entities"]} / {s["completed_image_entities"]} |
| 仍缺文本 / 图片 | {s["remaining_missing_text_entities"]} / {s["remaining_missing_image_entities"]} |
| 含程序文字标注的验收通过图 | {s["annotated_reflection_images"]} |

## 主数据格式

- entity2id.txt、relation2id.txt、train.txt、valid.txt、test.txt：原文件逐字节保留，编号从 0 开始。
- entity_info.json：原有有效描述保持原样，仅替换空描述和消歧义占位描述。没有合格文本的实体保持空串。
- entity_texts.tsv：全部实体的有效文本与 original/generated/missing 来源；生成内容不冒充百科摘要。
- text_by_id.json：整数 ID 字符串 → 文本；primary_image_by_id.json：整数 ID 字符串 → 首选图或 null。
- entity2text.txt、entity2image.txt：无表头，整数 ID + TAB + 单行文本/相对图片路径；缺失内容为空。
- images_by_id/<实体ID>/：原图全部保留；原缺图实体仅加入最终选出的 generated.png。
- image_alignment/entity2images.json、entity_id2images.json：完整图片列表，相对于数据集根目录。
- images/<原始实体键>/image.jpg|png：单张首选图的兼容入口；少量非 JPEG/PNG 原图在这里转为 RGB PNG，原字节仍在 images_by_id 中。
- entity_ids.npy：按行排列的实体整数编号。masks/*.npy 是 shape=(实体数,) 的 bool 数组，行号就是原实体 ID。
- triples_id/*.npy、*.tsv：三列顺序 **head_id, relation_id, tail_id (HRT)**，保留原三元组顺序。
- triples_id/*.htr.txt：首行为数量，其后是 **head_id, tail_id, relation_id (HTR)**。两种列顺序不可混用。

## 对照实验

experiment_inputs/ 下每份 JSONL 都覆盖全部实体且按整数 ID 升序排列：

| 文件 | 文本 | 图片 |
|---|---|---|
| original.jsonl | 原有有效文本 | 原图 |
| text_only.jsonl | 加入补全文本 | 原图 |
| image_only.jsonl | 原有有效文本 | 加入补全图 |
| both.jsonl | 加入补全文本 | 加入补全图（主版本） |
| both_no_annotations.jsonl | 加入补全文本 | 将 {s["annotated_reflection_images"]} 张标注图替换为对应的无标注候选 |

每行有 entity_id、entity_key、label、text、image_paths、primary_image、has_text、has_image 和生成来源标志。
baseline 的缺失模态显式为空，不自动回退到主版本。{s["annotated_reflection_images"]} 个无标注对照资产已独立保存于 ablation_assets/。
应在各版本下重新提取模态特征，保持相同模型、种子、超参数和图谱划分；不要重用原数据的旧特征缓存。
缺失项由掩码表示，不把实体名称或零向量冒充实际补全；具体缺失特征策略在各方法中保持一致。
triples_id/*.touches_completed_entities.npy 标记至少一端使用了新增模态的三元组，可用于报告受影响子集指标。

## 来源与筛选

completion_metadata/entity_provenance.jsonl 逐实体记录来源、候选 ID、分数、哈希及外部原始任务路径。
generated_text_manifest.jsonl、generated_image_manifest.jsonl 给出导入的精确内容、提示、来源与内部证据文件。
selected_evidence/ 保存选中候选的原始事实观察与评分；原始描述及图片索引另存 original_* 文件。
source_inputs_sha256.json 记录输入文件指纹；validation_report.json 记录本次完整性检查。
export_config.json 与 export_script.py 保存本次导出参数和脚本。原任务目录只用于来源追溯，使用本数据不依赖它们。

文本中有 {s["text_entities_with_candidate_budget_shortfall"]} 个实体原任务不足三条候选，但最终选中的正文通过了 Judge 和筛选，
本数据集每实体只需一篇有效文本，因此予以收录，并标注 candidate_budget_shortfall。
有 {s["text_entities_with_partial_scoring"]} 个文本实体的其他候选部分评分失败，选中的正文自身具有有效评分。
图片只使用有完整 CLIP、BLIP、Judge 评分且筛选通过的最终候选；未通过 Reflection 的新图不进入主版本。
最近验收通过的说明性文字标注已纳入主版本并标记 has_program_added_text；这不构成真实身份或历史关系的独立证据。

原生成任务 graph_split=train；本导出不调用生成或评分模型，不新增/删除图谱三元组。
原图、原始有效描述、实体编号与图谱划分均保持不变。此版本尚非所有实体模态齐全；
未完成列表见 completion_metadata/missing_texts.tsv 和 image_alignment/missing_images.tsv。
数据打包时间：{s["packaging_finished_at"]}（北京时间）。

## 三元组读取注意

读取原始三元组时只去掉末尾独立的 `.` 标记，不应使用 `rstrip(" .")`，否则会截断 F.C. 等实体名并漏读三元组。
本项目 KGC/data/dataset.py 的这一问题已修复；原数据与补全数据的对照实验应使用同一个修复后的读取器。
也可直接读取 triples_id/*.npy，避免字符串解析差异。
'''
    (root / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, default=PROJECT / "datasets/MKG-Y")
    parser.add_argument("--text-job", type=Path, default=PROJECT / "outputs/mkgy_missing_text_3text_20261118_2301_skip164")
    parser.add_argument("--image-job", type=Path, action="append")
    parser.add_argument("--image-generation-job", type=Path, default=PROJECT / "outputs/mkgy_image_stage03_519_3img_20261121_prepared")
    parser.add_argument("--reflection-job", type=Path, default=PROJECT / "outputs/mkgy_reflection_text_retest5_20261123")
    parser.add_argument("--reflection-results", type=Path, default=PROJECT / "outputs/mkgy_reflection_text_retest5_20261123/scoring_recovery_v2")
    parser.add_argument("--output-dataset", type=Path, default=PROJECT / "datasets/MKG-Y-completed-20261123")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.image_job = args.image_job or [PROJECT / "outputs/mkgy_stage4_random50_reflection_20261121",
                                      PROJECT / "outputs/mkgy_stage4_remaining443_reflection_20261122"]
    if not 1 <= args.workers <= 32: parser.error("--workers must be 1..32")
    build(args)


if __name__ == "__main__":
    main()
