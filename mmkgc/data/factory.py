"""Factory helpers for dataset-specific stores."""

from __future__ import annotations

from pathlib import Path

from mmkgc.data.contracts import DatasetStore
from mmkgc.data.mkgw import MKGWDataStore
from mmkgc.data.fb15k237 import FB15k237DataStore


DATASET_STORE_TYPES = ("mkgw", "fb15k237")


def build_dataset_store(
    dataset_type: str,
    dataset_dir: str | Path,
    *,
    graph_split: str = "train",
) -> DatasetStore:
    """Build a dataset store for the requested dataset format."""
    if dataset_type == "mkgw":
        return MKGWDataStore(dataset_dir, graph_split=graph_split)
    if dataset_type == "fb15k237":
        return FB15k237DataStore(dataset_dir, graph_split=graph_split)

    choices = ", ".join(DATASET_STORE_TYPES)
    raise ValueError(f"dataset_type must be one of: {choices}")
