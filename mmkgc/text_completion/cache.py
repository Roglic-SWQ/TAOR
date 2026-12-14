"""Validated cache entries, content keyed and atomically saved by the caller."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading


def content_key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()


class ValidatedTextCache:
    def __init__(self, root):
        self.root = Path(root)
        self.pending = {}
        self.lock = threading.Lock()
        self.hits = {}

    def get(self, namespace, source):
        source = json.loads(json.dumps(source, ensure_ascii=False))
        key = content_key(source)
        with self.lock:
            entry = self.pending.get((namespace, key))
        path = self.root / namespace / (key + ".json")
        if entry is None and path.is_file():
            try:
                entry = json.loads(path.read_text())
            except (ValueError, OSError):
                return None
        if not isinstance(entry, dict) or entry.get("source") != source:
            return None
        if entry.get("value_sha256") != content_key(entry.get("value")):
            return None
        with self.lock:
            self.hits[namespace] = self.hits.get(namespace, 0) + 1
        return deepcopy(entry["value"])

    def put(self, namespace, source, value):
        # Remote Judge workers only stage detached values in memory. The main
        # thread performs all disk writes through flush(). Failed calls never enter.
        source, value = json.loads(json.dumps(source, ensure_ascii=False)), json.loads(json.dumps(value, ensure_ascii=False))
        entry = {"source": source, "value": value, "value_sha256": content_key(value)}
        with self.lock:
            self.pending[(namespace, content_key(source))] = entry

    def flush(self):
        with self.lock:
            entries = self.pending
            self.pending = {}
        for (namespace, key), entry in entries.items():
            path = self.root / namespace / (key + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(entry, ensure_ascii=False, indent=2))
            temporary.replace(path)
