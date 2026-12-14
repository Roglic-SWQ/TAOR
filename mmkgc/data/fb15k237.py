"""FB15k-237 adapter preserving Freebase IDs, relation paths, and graph splits."""

from __future__ import annotations

import json
from pathlib import Path

from mmkgc.data.mkgw import MKGWDataStore


def read_text_mapping(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        key, separator, value = line.partition("\t")
        if key in values:
            raise ValueError(f"Duplicate key {key!r} in {path}")
        values[key] = value.strip() if separator else ""
    return values


class FB15k237DataStore(MKGWDataStore):
    """Reuse graph traversal and modality contracts without converting source files."""

    def __init__(self, dataset_dir: str | Path, graph_split: str = "train"):
        splits = {"train": ("train.tsv",), "train-valid": ("train.tsv", "dev.tsv"),
                  "all": ("train.tsv", "dev.tsv", "test.tsv")}
        if graph_split not in splits:
            raise ValueError(f"Unknown graph split: {graph_split}")
        self.dataset_dir = Path(dataset_dir)
        self.graph_split = graph_split
        self.graph_filenames = splits[graph_split]
        self.entity_id_to_uri, self.entity_uri_to_id = self._mapping("entities.txt")
        self.relation_id_to_uri, self.relation_uri_to_id = self._mapping("relations.txt")
        names = read_text_mapping(self.dataset_dir / "entity2text.txt")
        self.entity_texts = read_text_mapping(self.dataset_dir / "entity2textlong.txt")
        self.entity_info = {key: {"label": names.get(key) or key,
                                  "description": self.entity_texts.get(key, "")}
                            for key in self.entity_uri_to_id}
        self.relation_info = read_text_mapping(self.dataset_dir / "relation2text.txt")
        self._image_indexes = [json.loads(
            (self.dataset_dir / "image_alignment/entity2images.json").read_text(encoding="utf-8"))]
        self.triples = [triple for filename in self.graph_filenames for triple in self._load_triples(filename)]
        self._adjacency = self._build_directed_adjacency()

    def _mapping(self, filename):
        keys = [line.strip() for line in (self.dataset_dir / filename).read_text().splitlines() if line.strip()]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate IDs in {filename}")
        return dict(enumerate(keys)), {key: index for index, key in enumerate(keys)}

    def entity_key(self, entity_id: int) -> str:
        return self.entity_id_to_uri[entity_id]

    def relation_label(self, relation_id: int) -> str:
        # Keep the full predicate, including compound Freebase relation paths.
        return self.relation_id_to_uri[relation_id]

    def image_paths(self, entity_id: int) -> list[str]:
        root = self.dataset_dir.resolve()
        values = self._image_indexes[0].get(self.entity_key(entity_id), [])
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("Image index values must be lists of nonempty paths")
        paths = []
        for value in values:
            path = (root / value).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Image path must stay within dataset directory")
            if str(path) not in paths:
                paths.append(str(path))
        return paths

    def missing_text_manifest(self):
        return [{"entity_id": entity_id, "entity_key": key,
                 "label": self.entity_metadata(entity_id)["label"],
                 "short_description": "", "reason": "missing_long_description"}
                for entity_id, key in self.entity_id_to_uri.items()
                if not self.entity_texts.get(key, "").strip()]
