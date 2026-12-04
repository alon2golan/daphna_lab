"""Overlap guard between a supervised fine-tuning source and AL target datasets.

Two layers, so that metadata alone is never trusted:

1. **Namespaced source-recording IDs** from the registry (``freesound:<id>``,
   ``youtube:<id>``, ``speechcommands:<file>``, ``tut2016:<recording>``).
   ESC-50, UrbanSound8K and FSD50K share the ``freesound:`` namespace.
2. **SHA-256 of each audio file**, which catches byte-identical files even when
   the metadata is wrong. Hashes are cached per manifest in
   ``<manifest>.audio_sha256.json`` (keyed by the manifest digest). Rows whose
   audio is not on disk (for example packed into archives) are counted as
   unchecked rather than silently passing.

``finetune-source`` writes the used IDs and hashes to ``finetune_ids.json``; the
provenance JSON stores their digests, so the guard can re-check any target later
without the source data.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .manifest import manifest_digest, read_manifest
from .registry import DatasetSpec, get_spec

FINETUNE_IDS_FILE = "finetune_ids.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def values_digest(values) -> str:
    """Order-independent digest of a set of strings."""
    return hashlib.sha256(json.dumps(sorted(set(values))).encode("utf-8")).hexdigest()


def record_spec(record: dict, declared: DatasetSpec | None = None) -> DatasetSpec | None:
    """The record's registry spec: the declared one, else from its ``dataset`` field."""
    if declared is not None:
        return declared
    return get_spec(str(record.get("dataset", "")))


def source_keys(records: list[dict], spec: DatasetSpec | None = None) -> dict[str, str]:
    """sample_id -> namespaced source-recording ID (rows without one are left out)."""
    keys = {}
    for record in records:
        record_rules = record_spec(record, spec)
        key = record_rules.source_key(record) if record_rules is not None else None
        if key:
            keys[str(record["sample_id"])] = key
    return keys


def audio_hashes(manifest: Path, records: list[dict] | None = None, *, cache: bool = True) -> dict[str, str]:
    """sample_id -> SHA-256 of the audio file, for rows whose audio exists on disk.

    Rows cut from a longer file (DCASE segments) share their file's hash.
    """
    manifest = Path(manifest).expanduser().resolve()
    records = records if records is not None else read_manifest(manifest)
    digest = manifest_digest(manifest)
    cache_path = manifest.with_name(manifest.name + ".audio_sha256.json")
    cached: dict[str, str] = {}
    if cache and cache_path.is_file():
        try:
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            if value.get("manifest_sha256") == digest:
                cached = dict(value.get("hashes", {}))
        except (json.JSONDecodeError, OSError):
            cached = {}
    by_path: dict[str, str] = {}
    result: dict[str, str] = {}
    changed = False
    for record in records:
        sample_id = str(record["sample_id"])
        if sample_id in cached:
            result[sample_id] = cached[sample_id]
            continue
        audio = record.get("audio_path")
        if not audio or not Path(audio).is_file():
            continue
        if audio not in by_path:
            by_path[audio] = _sha256_file(Path(audio))
        result[sample_id] = by_path[audio]
        changed = True
    if cache and changed:
        try:
            fd, temporary = tempfile.mkstemp(prefix=f".{cache_path.name}.", dir=cache_path.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"manifest_sha256": digest, "hashes": result}, stream)
            os.replace(temporary, cache_path)
        except OSError:
            pass  # read-only dataset directory: hashes are recomputed next time
    return result


def target_fingerprint(manifest: Path, spec: DatasetSpec | None = None) -> dict[str, Any]:
    """IDs and hashes of a target manifest, for ``exclude_targets``."""
    records = read_manifest(Path(manifest))
    return {"records": len(records), "source_ids": set(source_keys(records, spec).values()),
            "audio_hashes": set(audio_hashes(Path(manifest), records).values())}


def load_finetune_ids(provenance: dict, metadata_path: Path) -> dict[str, set[str]]:
    """Read ``finetune_ids.json`` next to the provenance JSON and verify its digests."""
    name = provenance.get("finetune_ids_file", FINETUNE_IDS_FILE)
    path = Path(name) if Path(name).is_absolute() else Path(metadata_path).expanduser().resolve().parent / name
    if not path.is_file():
        raise ValueError(f"supervised fine-tuned checkpoint needs {path} (written by finetune-source)")
    value = json.loads(path.read_text(encoding="utf-8"))
    source_ids, hashes = set(value.get("source_ids", [])), set(value.get("audio_sha256", []))
    if values_digest(source_ids) != provenance.get("source_id_sha256") or \
            values_digest(hashes) != provenance.get("audio_hash_sha256"):
        raise ValueError(f"{path} does not match the digests in the checkpoint provenance; refusing to trust it")
    return {"source_ids": source_ids, "audio_sha256": hashes}


def validate_finetune_provenance(provenance: dict) -> list[dict]:
    """``finetune_datasets`` of a supervised checkpoint (empty for self-supervised ones)."""
    if provenance.get("supervised_finetuning") is False:
        return []
    if provenance.get("supervised_finetuning") is not True:
        raise ValueError("checkpoint provenance supervised_finetuning must be true or false")
    datasets = provenance.get("finetune_datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("a supervised fine-tuned checkpoint must list finetune_datasets in its provenance "
                         "(create it with finetune-source)")
    for key in ("source_id_sha256", "audio_hash_sha256"):
        if not provenance.get(key):
            raise ValueError(f"supervised fine-tuned checkpoint provenance is missing {key}")
    return datasets


def check_target(provenance: dict, metadata_path: Path, manifest: Path, records: list[dict],
                 spec: DatasetSpec | None) -> dict[str, Any] | None:
    """Refuse a target whose audio was in the checkpoint's fine-tuning data.

    Returns a report for ``run.json`` (``None`` for self-supervised checkpoints).
    """
    datasets = validate_finetune_provenance(provenance)
    if not datasets:
        return None
    if spec is not None:
        names = {str(item.get("dataset")) for item in datasets}
        if spec.key in names:
            raise ValueError(f"checkpoint was fine-tuned on {spec.key}; it cannot be evaluated on the same dataset")
    used = load_finetune_ids(provenance, metadata_path)
    keys = source_keys(records, spec)
    hashes = audio_hashes(manifest, records)
    id_overlap = sorted(sample_id for sample_id, key in keys.items() if key in used["source_ids"])
    hash_overlap = sorted(sample_id for sample_id, value in hashes.items() if value in used["audio_sha256"])
    if id_overlap or hash_overlap:
        raise ValueError(
            f"target manifest overlaps the checkpoint's fine-tuning data: {len(id_overlap)} source-ID and "
            f"{len(hash_overlap)} audio-hash matches (e.g. {(id_overlap + hash_overlap)[:5]}); refusing to run")
    return {"finetune_datasets": datasets, "target_rows": len(records),
            "source_ids_checked": len(keys), "audio_hashes_checked": len(hashes),
            "rows_without_source_id": len(records) - len(keys),
            "rows_without_audio_hash": len(records) - len(hashes), "overlap": 0}
