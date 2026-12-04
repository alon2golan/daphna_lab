"""Supervised fine-tuning of an SSAST/BEATs encoder on labeled *source* datasets.

``python -m audio_embeddings finetune-source --config source.yaml`` trains the
encoder with a task head on the source rows that survive the overlap guard
(``data/overlap.py``), then saves the encoder in its adapter's checkpoint format
with a provenance JSON (``supervised_finetuning: true``, ``finetune_datasets``,
digests of ``finetune_ids.json``). ``run-al`` accepts such a checkpoint only for
targets that share no source-recording ID or audio hash with it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..data.compact_utils import cleanup_expanded_batch, extract_audio_batch
from ..data.device import resolve_device
from ..data.manifest import manifest_digest, read_manifest
from ..data.overlap import (FINETUNE_IDS_FILE, audio_hashes, record_spec, source_keys, target_fingerprint,
                            validate_finetune_provenance, values_digest)
from ..data.registry import DatasetSpec, class_vocabulary, resolve_dataset
from ..models.adapters import create_model, ssast_frontend
from ..paths import ensure_outside_repo
from ..task import Task
from .objectives import encode_targets, resolve_objective

OVERLAP_POLICIES = ("exclude", "fail")
PROVENANCE_REQUIRED = ("source", "pretraining_data", "license", "evaluation_audio_excluded", "supervised_finetuning")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def _base_provenance(model_cfg: dict) -> dict:
    path = model_cfg.get("checkpoint_metadata")
    if not path:
        raise ValueError("finetune-source requires model.checkpoint_metadata for the base checkpoint")
    value = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    missing = [key for key in PROVENANCE_REQUIRED if key not in value]
    if missing:
        raise ValueError(f"base checkpoint metadata missing fields: {missing}")
    if value["evaluation_audio_excluded"] is not True:
        raise ValueError("base checkpoint must exclude evaluation audio")
    if validate_finetune_provenance(value):
        raise ValueError("base checkpoint is already supervised fine-tuned; start from a self-supervised checkpoint")
    return value


def _sources(config: dict) -> list[dict]:
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must list at least one {dataset, manifest, splits}")
    resolved = []
    for item in sources:
        spec = resolve_dataset(str(item.get("dataset", "")))
        splits = [str(value).lower() for value in item.get("splits") or []]
        if not splits:
            raise ValueError(f"source {spec.key}: list the training splits explicitly (splits: [...])")
        forbidden = sorted(set(splits) & {value.lower() for value in spec.evaluation_splits})
        if forbidden:
            raise ValueError(f"source {spec.key}: evaluation split(s) {forbidden} must never be used for fine-tuning")
        manifest = Path(item["manifest"]).expanduser().resolve()
        resolved.append({"spec": spec, "manifest": manifest, "splits": splits, "config": item,
                         "audio_index": Path(item["audio_index"]).expanduser().resolve() if item.get("audio_index") else None})
    keys = [source["spec"].key for source in resolved]
    if len(keys) != len(set(keys)):
        raise ValueError("each source dataset may be listed once")
    return resolved


def _targets(config: dict) -> list[tuple[str, Path, DatasetSpec | None]]:
    targets = []
    for item in config.get("exclude_targets") or []:
        if isinstance(item, dict):
            manifest = Path(item["manifest"]).expanduser().resolve()
            spec = resolve_dataset(str(item["dataset"])) if item.get("dataset") else None
        else:
            manifest, spec = Path(item).expanduser().resolve(), None
        if not manifest.is_file():
            raise FileNotFoundError(f"exclude_targets manifest does not exist: {manifest}")
        if spec is None:
            records = read_manifest(manifest)
            specs = {getattr(record_spec(record), "key", None) for record in records[:50]}
            if None in specs:
                raise ValueError(f"cannot tell the dataset of {manifest}; write it as {{dataset: ..., manifest: ...}}")
        targets.append((manifest.name, manifest, spec))
    return targets


def _expand_audio(records: list[dict], manifest: Path, audio_index: Path, root: Path) -> list[tuple[Path, list[str]]]:
    index_value = json.loads(audio_index.read_text(encoding="utf-8"))
    if index_value.get("manifest_sha256") != manifest_digest(manifest):
        raise ValueError(f"audio index {audio_index} was created for a different manifest")
    wanted = {str(record["sample_id"]) for record in records}
    batches, by_id = [], {}
    for archive in index_value.get("archives", []):
        if not wanted & {str(member["sample_id"]) for member in archive.get("members", [])}:
            continue
        batch_root = root / archive["archive_id"]
        items = extract_audio_batch(audio_index, archive["archive_id"], batch_root)
        batches.append((batch_root, [item["audio_path"] for item in items]))
        by_id.update({str(item["sample_id"]): item["audio_path"] for item in items})
    missing = sorted(wanted - set(by_id))
    if missing:
        raise ValueError(f"audio index {audio_index} lacks {len(missing)} source rows, e.g. {missing[:5]}")
    for record in records:
        record["audio_path"] = by_id[str(record["sample_id"])]
    return batches


def _save_checkpoint(adapter, model_name: str, base_checkpoint: Path, path: Path) -> None:
    import torch
    if model_name == "beats":
        torch.save({"cfg": adapter.checkpoint_config,
                    "model": {key: value.detach().cpu() for key, value in adapter.model.state_dict().items()}}, path)
        return
    # SSAST: the base checkpoint's DataParallel pretraining layout with the encoder (module.v.*)
    # replaced, so ASTModel(load_pretrained_mdl_path=...) and the adapter load it unchanged.
    state = torch.load(str(base_checkpoint), map_location="cpu", weights_only=False)
    for key, value in adapter.model.v.state_dict().items():
        name = f"module.v.{key}"
        if name not in state or tuple(state[name].shape) != tuple(value.shape):
            raise ValueError(f"cannot save SSAST weights in the pretraining layout: {name} "
                             f"{tuple(state.get(name, value).shape)} vs {tuple(value.shape)}")
        state[name] = value.detach().cpu()
    torch.save(state, path)


def finetune_source(config: dict[str, Any]) -> Path:
    """Fine-tune on the configured sources; return the output directory."""
    started = time.perf_counter()
    model_cfg = config.get("model") or {}
    model_name = str(model_cfg.get("name", "")).lower()
    if model_name not in {"ssast", "beats"}:
        raise ValueError("model.name must be ssast or beats")
    checkpoint = Path(model_cfg["checkpoint"]).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    base_provenance = _base_provenance(model_cfg)
    policy = str(config.get("overlap_policy", "exclude")).lower()
    if policy not in OVERLAP_POLICIES:
        raise ValueError(f"overlap_policy must be one of {', '.join(OVERLAP_POLICIES)}")
    preprocessing = dict(config.get("preprocessing") or {})
    if model_name == "ssast":
        frontend = ssast_frontend(preprocessing)
        if (frontend["input_frames"], frontend["patch_tstride"]) != (1024, 2):
            raise ValueError("finetune-source saves SSAST in its pretraining layout; use the default frontend "
                             "(window_seconds 10.24, input_frames 1024, patch_tstride 2)")
    sources = _sources(config)
    targets = _targets(config)
    source_names = {source["spec"].key for source in sources}
    for name, _, spec in targets:
        if spec is not None and spec.key in source_names:
            raise ValueError(f"target {name} is the source dataset {spec.key}")
    training = dict(config.get("training") or {})
    seed = int(config.get("seed", 42))
    device = str(resolve_device(str(config.get("device", "cpu"))))

    target_ids: dict[str, dict] = {name: target_fingerprint(manifest, spec) for name, manifest, spec in targets}
    all_records: list[dict] = []
    labels: list[Any] = []
    used_ids: set[str] = set()
    used_hashes: set[str] = set()
    excluded = {name: {"source_ids": 0, "audio_hashes": 0} for name in target_ids}
    datasets_report = []
    per_source_classes: list[tuple[DatasetSpec, list[str]]] = []
    for source in sources:
        spec, manifest = source["spec"], source["manifest"]
        records = [row for row in read_manifest(manifest) if str(row["split"]).lower() in source["splits"]]
        if not records:
            raise ValueError(f"source {spec.key}: no rows in splits {source['splits']}")
        keys = source_keys(records, spec)
        hashes = audio_hashes(manifest, records)
        kept = []
        for record in records:
            sample_id = str(record["sample_id"])
            hit = False
            for name, target in target_ids.items():
                if keys.get(sample_id) in target["source_ids"]:
                    excluded[name]["source_ids"] += 1
                    hit = True
                elif hashes.get(sample_id) in target["audio_hashes"]:
                    excluded[name]["audio_hashes"] += 1
                    hit = True
            if not hit:
                kept.append(record)
        if policy == "fail" and len(kept) != len(records):
            raise ValueError(f"source {spec.key} overlaps exclude_targets: {excluded}; overlap_policy is fail")
        if not kept:
            raise ValueError(f"source {spec.key}: every row overlaps a target")
        source_labels = [spec.labels(record) for record in kept]
        classes = class_vocabulary(spec, source["config"], spec.task, source_labels, kept)
        per_source_classes.append((spec, classes))
        for record, label in zip(kept, source_labels):
            sample_id = str(record["sample_id"])
            if keys.get(sample_id):
                used_ids.add(keys[sample_id])
            if hashes.get(sample_id):
                used_hashes.add(hashes[sample_id])
            all_records.append(dict(record, _source_dataset=spec.key))
            labels.append((spec, label))
        datasets_report.append({"dataset": spec.key, "version": str(kept[0].get("dataset_version", "")),
                                "manifest": str(manifest), "manifest_sha256": manifest_digest(manifest),
                                "splits": source["splits"], "samples_available": len(records),
                                "samples_used": len(kept),
                                "samples_without_source_id": sum(1 for r in kept if not keys.get(str(r["sample_id"]))),
                                "samples_without_audio_hash": sum(1 for r in kept if not hashes.get(str(r["sample_id"])))})

    # One head for all sources: multilabel when any source is (single-label rows become one positive).
    multilabel = any(spec.task == Task.multilabel for spec, _ in per_source_classes)
    prefix = len(sources) > 1  # namespace classes when several sources share one head
    class_names = [f"{spec.key}:{name}" if prefix else name for spec, classes in per_source_classes for name in classes]
    if multilabel:
        objective = resolve_objective({"name": "bce_with_logits", "task": "multilabel", "output": "sigmoid",
                                       "target": "multi_hot", "threshold": 0.5}, sources[0]["spec"].key)
        names = [[f"{spec.key}:{value}" if prefix else value for value in (label if isinstance(label, list) else [label])]
                 for spec, label in labels]
    else:
        objective = resolve_objective({"name": "cross_entropy", "task": "multiclass", "output": "softmax",
                                       "target": "class_index"}, sources[0]["spec"].key)
        names = [f"{spec.key}:{label}" if prefix else label for spec, label in labels]
    targets_array = encode_targets(names, class_names, objective)
    objective_dict = asdict(objective)

    identity = {"model": model_name, "checkpoint_sha256": _sha256(checkpoint), "preprocessing": preprocessing,
                "sources": [{k: v for k, v in item.items() if k not in {"manifest"}} for item in datasets_report],
                "excluded_targets": sorted(target_ids), "overlap_policy": policy, "training": training,
                "seed": seed, "classes": class_names}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:12]
    output = ensure_outside_repo(Path(config["output"])) / f"{model_name}-ft-{'+'.join(sorted(source_names))}-{run_id}"
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=output / "finetune.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    logging.info("finetune-source %s: %d rows, %d classes, excluded %s", run_id, len(all_records), len(class_names), excluded)

    expanded: list[tuple[Path, list[str]]] = []
    temp_root = None
    try:
        if any(source["audio_index"] for source in sources):
            parent = Path(config.get("temporary_audio_root", tempfile.gettempdir())).expanduser().resolve()
            parent.mkdir(parents=True, exist_ok=True)
            temp_root = Path(tempfile.mkdtemp(prefix="finetune-source-", dir=parent))
            for source in sources:
                if source["audio_index"]:
                    rows = [r for r in all_records if r["_source_dataset"] == source["spec"].key]
                    expanded += _expand_audio(rows, source["manifest"], source["audio_index"], temp_root)
        adapter = create_model(model_name, checkpoint, device,
                               Path(model_cfg["source"]).expanduser() if model_cfg.get("source") else None,
                               preprocessing=preprocessing)
        for parameter in adapter.model.parameters():
            parameter.requires_grad_(True)
        from ..fine_tune import encode_records, fit_finetune
        training.setdefault("learning_rate", 1e-5)
        training["embedding_dim"] = int(encode_records(adapter, all_records, np.asarray([0]), preprocessing).shape[1])
        fit_finetune(adapter, all_records, list(range(len(all_records))), targets_array, len(class_names),
                     objective_dict, training, preprocessing, seed)
    finally:
        for batch_root, paths in expanded:
            cleanup_expanded_batch(batch_root, paths)
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)

    checkpoint_path = output / ("ssast_finetuned.pth" if model_name == "ssast" else "beats_finetuned.pt")
    _save_checkpoint(adapter, model_name, checkpoint, checkpoint_path)
    ids_value = {"source_ids": sorted(used_ids), "audio_sha256": sorted(used_hashes)}
    _atomic_json(output / FINETUNE_IDS_FILE, ids_value)
    provenance = {
        "source": f"{base_provenance['source']} + supervised fine-tuning ({', '.join(sorted(source_names))})",
        "pretraining_data": base_provenance["pretraining_data"],
        "license": base_provenance["license"],
        "evaluation_audio_excluded": True,
        "supervised_finetuning": True,
        "finetune_datasets": datasets_report,
        "excluded_overlap": excluded,
        "overlap_policy": policy,
        "finetune_ids_file": FINETUNE_IDS_FILE,
        "source_id_sha256": values_digest(used_ids),
        "audio_hash_sha256": values_digest(used_hashes),
        "base_checkpoint": str(checkpoint),
        "base_checkpoint_sha256": identity["checkpoint_sha256"],
        "base_provenance": base_provenance,
        "finetuned_checkpoint_sha256": _sha256(checkpoint_path),
        "finetune_objective": objective_dict["name"],
        "finetune_classes": len(class_names),
        "finetune_training": {k: v for k, v in training.items() if k != "embedding_dim"},
        "preprocessing": preprocessing,
        "seed": seed,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.perf_counter() - started,
    }
    _atomic_json(output / "provenance.json", provenance)
    _atomic_json(output / "finetune_config.json", config)
    logging.info("saved %s", checkpoint_path)
    return output
