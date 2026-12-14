"""Add judged images to an existing completed dataset, retaining a metadata backup."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

_spec = importlib.util.spec_from_file_location("mkgy_image_update_exporter", Path(__file__).with_name("build_completed_mkgy_dataset.py"))
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def update(dataset, jobs, backup):
    dataset, backup = Path(dataset).resolve(), Path(backup).resolve()
    config = export.load(dataset / "completion_metadata/export_config.json")
    source = Path(config["source_dataset"]).resolve()
    entities = export.mapping(dataset / "entity2id.txt")
    if entities != export.mapping(source / "entity2id.txt"):
        raise ValueError("Completed dataset changed source entity IDs")
    core_hashes = {name: export.sha(source / name) for name in export.CORE}
    if any(export.sha(dataset / name) != digest for name, digest in core_hashes.items()):
        raise ValueError("Completed dataset graph/mapping differs from the original")
    if export.load(dataset / "validation_report.json")["status"] != "passed":
        raise ValueError("Existing dataset has not passed validation")
    audit = export.Audit(source)
    original_images = export.load(source / "image_alignment/entity2images.json")
    missing = {key for key, paths in original_images.items() if not paths}
    selected, _ = export.collect_images(audit, jobs, entities, missing)
    image_index = export.load(dataset / "image_alignment/entity2images.json")
    id_index = export.load(dataset / "image_alignment/entity_id2images.json")
    primary = export.load(dataset / "primary_image_by_id.json")
    generated = records(dataset / "completion_metadata/generated_image_manifest.jsonl")
    previous = {row["entity_key"]: row for row in generated}
    pending = {}
    for key, row in selected.items():
        if key in previous:
            old = previous[key]
            if (old["image_sha256"] != row["image_sha256"] or not image_index[key]
                    or export.sha(dataset / old["exported_image"]) != row["image_sha256"]):
                raise ValueError("Refusing to replace a previously selected image: " + key)
            continue
        if image_index[key] or id_index[str(entities[key])] or primary[str(entities[key])]:
            raise ValueError("New image must fill an empty modality: " + key)
        pending[key] = row
    if not pending:
        return {"status": "unchanged", "added_images": 0, "dataset": str(dataset)}
    if backup.is_relative_to(dataset):
        raise ValueError("Backup must be outside the dataset")
    backup.mkdir(parents=True, exist_ok=False)
    stage, originals = backup / "staged", backup / "before"
    stage.mkdir(); originals.mkdir()
    manifest = table(dataset / "image_alignment/images_manifest.tsv")
    alternatives = records(dataset / "completion_metadata/annotation_alternatives.jsonl")
    provenance = records(dataset / "completion_metadata/entity_provenance.jsonl")
    provenance_by_key = {row["entity_key"]: row for row in provenance}
    masks = {p.stem: np.load(p, allow_pickle=False) for p in (dataset / "masks").glob("*.npy")}
    copied_bytes, new_assets, replacements = 0, [], []

    def relative_record(row, relative, evidence):
        return {**{k: v for k, v in row.items() if k not in {"evidence", "without_annotation"}},
                "exported_image": relative, "evidence_file": evidence}

    def add_asset(row, relative):
        nonlocal copied_bytes
        if os.path.lexists(export.safe_path(dataset, relative)):
            raise FileExistsError(dataset / relative)
        copied_bytes += export.copy_verified(Path(row["source_image"]), stage / relative, row["image_sha256"])
        new_assets.append(relative)

    for key, row in sorted(pending.items(), key=lambda item: entities[item[0]]):
        eid = entities[key]
        relative = f"images_by_id/{eid}/generated.png"
        evidence = f"completion_metadata/selected_evidence/image/{eid}.json"
        add_asset(row, relative)
        export.save(stage / evidence, row["evidence"])
        if (dataset / evidence).exists():
            raise FileExistsError(dataset / evidence)
        new_assets.append(evidence)
        current = relative_record(row, relative, evidence)
        generated.append(current)
        image_index[key] = id_index[str(eid)] = [relative]
        primary[str(eid)] = relative
        with Image.open(stage / relative) as image:
            image.load()
            manifest.append({"entity_id": eid, "entity_key": key, "image_path": relative,
                "sha256": row["image_sha256"], "source": "generated_annotation" if row["has_program_added_text"] else "generated",
                "candidate_id": row["candidate_id"], "width": image.width, "height": image.height, "format": image.format})
        alias = "images/" + key + "/image.png"
        if os.path.lexists(export.safe_path(dataset, alias)):
            raise FileExistsError(dataset / alias)
        link = export.safe_path(stage, alias)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(stage / relative, link.parent))
        new_assets.append(alias)
        provenance_by_key[key].update(image_paths=[relative], primary_image=relative,
            image_completion={k: v for k, v in current.items() if k != "evidence_file"})
        for mask in ("generated_image", "completed_image"):
            masks[mask][eid] = True
        masks["image_annotation"][eid] = row["has_program_added_text"]
        if row.get("without_annotation"):
            previous_row = row["without_annotation"]
            alt = f"ablation_assets/images_by_id/{eid}/without_annotation.png"
            evidence = f"completion_metadata/selected_evidence/image_before_annotation/{eid}.json"
            add_asset(previous_row, alt)
            export.save(stage / evidence, previous_row["evidence"])
            if (dataset / evidence).exists():
                raise FileExistsError(dataset / evidence)
            new_assets.append(evidence)
            alternatives.append(relative_record(previous_row, alt, evidence))

    summary = export.load(dataset / "dataset_summary.json")
    before_summary = deepcopy(summary)
    for key, value in (("added_image_entities", int(masks["generated_image"].sum())),
                       ("completed_image_entities", int(masks["completed_image"].sum())),
                       ("completed_both_modalities_entities", int((masks["completed_text"] & masks["completed_image"]).sum())),
                       ("remaining_missing_image_entities", len(entities) - int(masks["completed_image"].sum())),
                       ("annotated_reflection_images", int(masks["image_annotation"].sum())),
                       ("total_main_images", len(manifest))):
        summary[key] = value
    summary["image_copy_bytes"] += copied_bytes
    summary["independent_copied_image_files"] += len(pending) + sum(bool(row.get("without_annotation")) for row in pending.values())
    summary.update(last_updated_at=export.now(), packaging_finished_at=export.now())
    for job in jobs:
        name = str(Path(job).resolve())
        if name not in summary["image_source_jobs"]:
            summary["image_source_jobs"].append(name)
        if name not in config["image_job"]:
            config["image_job"].append(name)
    generated_ids = {entities[key] for key in pending}
    affected = set(np.flatnonzero(masks["generated_text"] | masks["generated_image"]).tolist())
    for split in ("train", "valid", "test"):
        graph = np.load(dataset / f"triples_id/{split}.npy", allow_pickle=False)
        active = set(graph[:, 0].tolist()) | set(graph[:, 2].tolist())
        targeted = np.asarray([int(h) in affected or int(t) in affected for h, r, t in graph], dtype=np.bool_)
        path = stage / f"triples_id/{split}.touches_completed_entities.npy"
        path.parent.mkdir(exist_ok=True)
        np.save(path, targeted, allow_pickle=False)
        summary["split_coverage"][split] = {"unique_entities": len(active), "triples_touching_completed_entities": int(targeted.sum()),
            **{name + "_entities": sum(bool(mask[eid]) for eid in active) for name, mask in masks.items()}}
    for name in ("generated_image", "completed_image", "image_annotation"):
        (stage / "masks").mkdir(exist_ok=True)
        np.save(stage / f"masks/{name}.npy", masks[name], allow_pickle=False)
    alt_by_key = {row["entity_key"]: row for row in alternatives}
    for view in ("image_only", "both", "both_no_annotations"):
        rows = records(dataset / f"experiment_inputs/{view}.jsonl")
        for row in rows:
            key = row["entity_key"]
            if key not in pending:
                continue
            paths = ([alt_by_key[key]["exported_image"]] if view == "both_no_annotations" and key in alt_by_key else image_index[key])
            row.update(image_paths=paths, primary_image=paths[0], has_image=True, image_is_generated=True,
                       image_has_program_added_text=pending[key]["has_program_added_text"] and view != "both_no_annotations")
        export.jsonl(stage / f"experiment_inputs/{view}.jsonl", rows)
    export.save(stage / "image_alignment/entity2images.json", image_index)
    export.save(stage / "image_alignment/entity_id2images.json", id_index)
    export.save(stage / "primary_image_by_id.json", primary)
    (stage / "entity2image.txt").write_text("".join(f"{eid}\t{primary[str(eid)] or ''}\n" for eid in entities.values()))
    export.tsv(stage / "image_alignment/images_manifest.tsv", sorted(manifest, key=lambda row: (int(row["entity_id"]), row["image_path"])),
               ("entity_id", "entity_key", "image_path", "sha256", "source", "candidate_id", "width", "height", "format"))
    export.jsonl(stage / "completion_metadata/generated_image_manifest.jsonl", sorted(generated, key=lambda row: row["entity_id"]))
    export.jsonl(stage / "completion_metadata/annotation_alternatives.jsonl", sorted(alternatives, key=lambda row: row["entity_id"]))
    export.jsonl(stage / "completion_metadata/entity_provenance.jsonl", provenance)
    remaining = {row["entity_key"]: row for row in table(dataset / "image_alignment/missing_images.tsv")}
    for job in jobs:
        for item in export.load(Path(job) / "entity_manifest.json"):
            key = item["entity_key"]
            if image_index[key]:
                remaining.pop(key, None)
                continue
            state = audit.read(Path(job) / "checkpoints" / (key + ".json"))
            remaining[key] = {"entity_id": entities[key], "entity_key": key, "status": state["status"],
                              "source_job": str(Path(job).resolve()), "reason": state.get("error_message", "")}
    export.tsv(stage / "image_alignment/missing_images.tsv", sorted(remaining.values(), key=lambda row: int(row["entity_id"])),
               ("entity_id", "entity_key", "status", "source_job", "reason"))
    inputs = export.load(dataset / "completion_metadata/source_inputs_sha256.json")
    inputs.update(audit.inputs)
    export.save(stage / "completion_metadata/source_inputs_sha256.json", inputs)
    receipt = {"status": "prepared", "started_at": export.now(), "dataset": str(dataset), "backup": str(backup),
               "added_images": len(pending), "entity_ids": sorted(generated_ids),
               "entity_keys": sorted(pending, key=entities.get), "source_jobs": [str(Path(job).resolve()) for job in jobs],
               "previous_image_entities": before_summary["completed_image_entities"],
               "completed_image_entities": summary["completed_image_entities"],
               "remaining_missing_image_entities": summary["remaining_missing_image_entities"]}
    config.setdefault("incremental_image_updates", []).append({k: v for k, v in receipt.items() if k != "status"})
    export.save(stage / "completion_metadata/export_config.json", config)
    export.save(stage / "dataset_summary.json", summary)
    export.write_readme(stage, summary)
    shutil.copy2(__file__, stage / "completion_metadata/image_update_script.py")
    receipt_path = dataset / "completion_metadata/image_update_20261124.json"
    marker = dataset / "completion_metadata/UPDATE_IN_PROGRESS.json"
    if marker.exists() or receipt_path.exists():
        raise FileExistsError("Dataset already has an update receipt or an unfinished update")
    staged_files = [path for path in stage.rglob("*") if path.is_symlink() or path.is_file()]
    new_set = set(new_assets)
    for path in staged_files:
        relative = path.relative_to(stage)
        destination = dataset / relative
        if destination.exists() or destination.is_symlink():
            if relative.as_posix() in new_set:
                raise FileExistsError(destination)
            target = originals / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination, target)
        replacements.append(relative)
    for name in ("validation_report.json", "completion_metadata/integration_check.json"):
        if (dataset / name).exists():
            target = originals / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dataset / name, target)
    export.save(backup / "plan.json", {**receipt, "files": [str(path) for path in replacements]})
    export.save(marker, receipt)
    committed = []
    try:
        for relative in replacements:
            destination = dataset / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / relative, destination)
            committed.append(relative)
        validation = export.validate_export(dataset, source, core_hashes, summary)
        validation["incremental_update"] = {"added_image_entities": len(pending), "backup": str(backup)}
        export.save(dataset / "validation_report.json", validation)
        if (dataset / "completion_metadata/integration_check.json").exists():
            export.save(dataset / "completion_metadata/integration_check.json", {
                "status": "pending_incremental_revalidation", "updated_at": export.now(),
                "previous_report": str(originals / "completion_metadata/integration_check.json")})
        receipt.update(status="completed", finished_at=export.now())
        export.save(receipt_path, receipt)
        marker.unlink()
    except BaseException:
        for relative in reversed(committed):
            old = originals / relative
            destination = dataset / relative
            if old.exists():
                shutil.copy2(old, destination)
            else:
                destination.unlink(missing_ok=True)
        shutil.copy2(originals / "validation_report.json", dataset / "validation_report.json")
        if (originals / "completion_metadata/integration_check.json").exists():
            shutil.copy2(originals / "completion_metadata/integration_check.json", dataset / "completion_metadata/integration_check.json")
        receipt_path.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        raise
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--image-job", type=Path, action="append", required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(update(args.dataset, args.image_job, args.backup_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
