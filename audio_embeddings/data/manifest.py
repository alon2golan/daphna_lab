"""Manifest schema and dataset-specific manifest builders."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable
from .dcase import dcase_task_number
from ..task import Task


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _record(sample_id: str, audio: str | None, dataset: str, version: str,
            labels: Any, split: str, **extra: Any) -> dict[str, Any]:
    if not split:
        raise ValueError(f"Missing explicit split for sample {sample_id}")
    return {"sample_id": str(sample_id), "audio_path": audio, "dataset": dataset,
            "dataset_version": version, "labels": labels, "split": split, **extra}


def _write(records: Iterable[dict[str, Any]], output: Path) -> int:
    records = list(records)
    ids = [row["sample_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate sample_id values")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def write_manifest(records: Iterable[dict[str, Any]], output: Path) -> int:
    """Validate unique sample IDs and write JSONL records to ``output``."""
    return _write(records, Path(output))


def _path(root: Path, candidate: str | Path) -> str:
    candidate = Path(candidate)
    return str(candidate if candidate.is_absolute() else root / candidate)


def _dcase_task(name: str) -> int:
    task = dcase_task_number(name)
    if task is not None:
        return task
    raise ValueError(f"unsupported DCASE dataset alias: {name}")


def build_manifest(dataset: str, root: Path, output: Path, *, version: str | None = None,
                   metadata: Path | None = None, corpus: str | None = None,
                   seed: int = 42, folds: int = 5) -> int:
    """Build JSONL manifests without downloading or moving source data."""
    name = dataset.lower()
    root, metadata = root.resolve(), metadata.resolve() if metadata else None
    records: list[dict[str, Any]] = []

    if name == "fsd50k":
        ground_truth = metadata or next((p for p in (root / "ground_truth", root / "FSD50K.ground_truth") if p.is_dir()), root / "ground_truth")
        metadata_root = next((p for p in (root / "metadata", root / "FSD50K.metadata") if p.is_dir()), None)
        for filename, default_split, audio_folder, alternate in (("dev.csv", "train", "dev_audio", "FSD50K.dev_audio"),
                                                                 ("eval.csv", "evaluation", "eval_audio", "FSD50K.eval_audio")):
            audio_root = next((p for p in (root / audio_folder, root / alternate) if p.is_dir()), root / audio_folder)
            clips_info_path = (metadata_root / ("dev_clips_info_FSD50K.json" if filename == "dev.csv" else "eval_clips_info_FSD50K.json")) if metadata_root else None
            clips_info = json.loads(clips_info_path.read_text(encoding="utf-8")) if clips_info_path and clips_info_path.exists() else {}
            for row in _rows(ground_truth / filename):
                clip = row["fname"]
                clip_info = clips_info.get(clip, clips_info.get(str(clip), {}))
                split = row.get("split") or default_split
                records.append(_record(clip, _path(root, audio_root / f"{clip}.wav"), "FSD50K", version or "1.0",
                    row.get("labels", "").split(","), split, clip_id=clip,
                    mids=row.get("mids", "").split(",") if row.get("mids") else [],
                    license=clip_info.get("license") if isinstance(clip_info, dict) else None))

    elif name == "urbansound8k":
        for row in _rows(metadata or root / "metadata" / "UrbanSound8K.csv"):
            rel = Path("audio") / f"fold{row['fold']}" / row["slice_file_name"]
            records.append(_record(row["slice_file_name"], _path(root, rel), "UrbanSound8K", version or "1.0",
                {"class_id": int(row["classID"]), "class_name": row["class"]}, f"fold{int(row['fold'])}",
                fold=int(row["fold"]), source_id=row.get("fsID")))

    elif name == "esc50":
        for row in _rows(metadata or root / "meta" / "esc50.csv"):
            records.append(_record(row["filename"], _path(root, Path("audio") / row["filename"]), "ESC-50",
                version or "1.0", {"target": int(row["target"]), "category": row["category"]},
                f"fold{int(row['fold'])}", fold=int(row["fold"]), source_id=row.get("src_file"), take=row.get("take")))

    elif name in {"as20k", "audioset"}:
        meta_root = metadata or root
        labels = {r["mid"]: r["display_name"] for r in _rows(meta_root / "class_labels_indices.csv")}
        for filename, split, folder in (("balanced_train_segments.csv", "train", "balanced_train_segments"),
                                         ("eval_segments.csv", "evaluation", "eval_segments")):
            path = meta_root / filename
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.startswith("#") or not line.strip():
                        continue
                    parts = [cell.strip() for cell in next(csv.reader([line]))]
                    video, start, end, *mids = parts
                    sample_id = f"{video}_{start}_{end}"
                    audio = _path(root, Path(folder) / f"{sample_id}.wav")
                    records.append(_record(sample_id, audio, "AS-20K", version or "balanced+eval",
                        [{"mid": mid, "name": labels.get(mid, mid)} for mid in mids], split,
                        source_video_id=video, start_seconds=float(start), end_seconds=float(end),
                        missing_audio=not Path(audio).is_file()))

    elif dcase_task_number(name) is not None:
        task_number = _dcase_task(name)
        if task_number == 1:
            if metadata is None:
                raise ValueError("DCASE 2016 Task 1 requires --metadata CSV with recording_id,audio_path,scene,fold columns")
            required = {"recording_id", "audio_path", "scene", "fold"}
            source = _rows(metadata)
            if source and not required.issubset(source[0]):
                raise ValueError(f"DCASE Task 1 metadata must contain columns: {', '.join(sorted(required))}")
            grouped = {}
            for row in source:
                recording = row["recording_id"]
                value = (row["audio_path"], row["scene"], row["fold"], row.get("official_split") or row.get("split") or "")
                if recording in grouped and grouped[recording] != value:
                    raise ValueError(f"Inconsistent DCASE Task 1 metadata for recording {recording}")
                grouped[recording] = value
            for recording, (audio, scene, fold, official_split) in grouped.items():
                audio_path = _path(root, audio)
                split = official_split.lower() if official_split else f"fold{fold}"
                records.append(_record(recording, audio_path, "DCASE2016_Task1", version or "2016",
                    scene, split, recording_id=recording, scene=scene, fold=str(fold),
                    official_split=official_split or None, task=Task.multiclass.value,
                    missing_audio=not Path(audio_path).is_file()))
            return _write(records, output)
        # Normalized annotation CSV: recording_id, audio_path, scene, fold,
        # event_class, onset, offset. Repeated rows describe events per file.
        # Audio paths may be absolute or relative to root.
        if metadata is None:
            raise ValueError("DCASE2016 requires --metadata CSV with recording_id,audio_path,scene,fold,event_class,onset,offset")
        grouped: dict[str, dict[str, Any]] = {}
        required = {"recording_id", "audio_path", "scene", "fold", "event_class", "onset", "offset"}
        for row in _rows(metadata):
            missing = required - row.keys()
            if missing:
                raise ValueError(f"DCASE metadata missing columns: {', '.join(sorted(missing))}")
            recording = row["recording_id"]
            declared_duration = float(row["duration_seconds"]) if row.get("duration_seconds") else None
            official_split = row.get("official_split") or row.get("split") or ""
            item = grouped.setdefault(recording, {"audio_path": row["audio_path"], "scene": row["scene"],
                "fold": row["fold"], "official_split": official_split,
                "duration_seconds": declared_duration, "events": []})
            if (item["audio_path"], item["scene"], item["fold"], item["official_split"], item["duration_seconds"]) != (
                    row["audio_path"], row["scene"], row["fold"], official_split, declared_duration):
                raise ValueError(f"Inconsistent DCASE metadata for recording {recording}")
            if row["event_class"]:
                onset, offset = float(row["onset"]), float(row["offset"])
                if onset < 0 or offset <= onset:
                    raise ValueError(f"Invalid event boundaries for recording {recording}")
                item["events"].append({"event_class": row["event_class"], "onset": onset, "offset": offset})
        for recording, item in grouped.items():
            audio_path = _path(root, item["audio_path"])
            # Derive fixed, non-overlapping windows from the recording duration
            # when available. Missing audio remains represented as one window
            # per event horizon only when duration metadata is supplied.
            duration = item["duration_seconds"]
            if duration is None and Path(audio_path).is_file():
                try:
                    import torchaudio
                    info = torchaudio.info(audio_path)
                    duration = info.num_frames / info.sample_rate
                except Exception:
                    duration = None
            if duration is None:
                raise ValueError(f"DCASE recording {recording} is unavailable and has no duration_seconds metadata")
            if duration <= 0:
                raise ValueError(f"Invalid DCASE recording duration for {recording}: {duration}")
            if any(event["offset"] > duration for event in item["events"]):
                raise ValueError(f"DCASE event extends beyond recording duration: {recording}")
            count = max(1, int((duration + 9.999999) // 10))
            fold = str(item["fold"])
            split = item["official_split"].lower() if item["official_split"] else (
                fold.lower() if fold.lower() in {"train", "development", "evaluation", "test"} else f"fold{fold}")
            for index in range(count):
                start, end = index * 10.0, min((index + 1) * 10.0, duration)
                events = [event for event in item["events"] if event["onset"] < end and event["offset"] > start]
                classes = sorted({event["event_class"] for event in events})
                sample_id = f"{recording}_{index:04d}"
                records.append(_record(sample_id, audio_path, "DCASE2016_Task4", version or "2016",
                    classes, split, recording_id=recording, source_recording_id=recording,
                        scene=item["scene"], fold=fold, official_split=item["official_split"] or None,
                        start_seconds=start, end_seconds=end,
                    task=Task.multilabel.value,
                    events=[{**event, "window_onset": max(0.0, event["onset"] - start),
                             "window_offset": min(end, event["offset"]) - start} for event in events],
                    missing_audio=not Path(audio_path).is_file()))
        dcase_classes = sorted({label for record in records if record["dataset"] == "DCASE2016_Task4"
                                for label in record["labels"]})
        for record in records:
            if record["dataset"] == "DCASE2016_Task4":
                record["target_classes"] = dcase_classes
                record["multi_hot"] = [int(label in record["labels"]) for label in dcase_classes]

    elif name in {"ks1", "ks2", "speech_commands_v1", "speech_commands_v2"}:
        is_v2 = name in {"ks2", "speech_commands_v2"}
        version = version or ("v2" if is_v2 else "v1")
        validation = set((root / "validation_list.txt").read_text(encoding="utf-8").splitlines())
        testing = set((root / "testing_list.txt").read_text(encoding="utf-8").splitlines())
        ignored = {"README.md", "LICENSE", "validation_list.txt", "testing_list.txt"}
        for wav in sorted(root.glob("*/*.wav")):
            rel = wav.relative_to(root).as_posix()
            if rel in ignored:
                continue
            if wav.parent.name.startswith("_"):
                continue
            speaker = re.match(r"(.+)_nohash_\d+\.wav$", wav.name)
            label = wav.parent.name
            split = "validation" if rel in validation else "test" if rel in testing else "train"
            records.append(_record(rel, str(wav), "SpeechCommands", version, label, split,
                                   speaker_id=speaker.group(1) if speaker else None,
                                   task="35-class" if is_v2 else "keyword-unknown-silence"))
        # Silence is a task-level class; no synthetic silence samples are silently added.

    elif name in {"er", "iemocap"}:
        if metadata is None:
            raise ValueError("ER requires --metadata CSV with sample_id,audio_path,speaker_id,label columns")
        if not corpus:
            raise ValueError("ER requires --corpus (for example IEMOCAP)")
        source = _rows(metadata)
        required = {"sample_id", "audio_path", "speaker_id", "label"}
        if not source or not required.issubset(source[0]):
            raise ValueError(f"ER metadata must contain columns: {', '.join(sorted(required))}")
        speakers = sorted({row["speaker_id"] for row in source})
        random.Random(seed).shuffle(speakers)
        if folds < 2 or folds > len(speakers):
            raise ValueError("folds must be between 2 and the number of speakers")
        assignment = {speaker: index % folds for index, speaker in enumerate(speakers)}
        for row in source:
            fold = assignment[row["speaker_id"]]
            records.append(_record(row["sample_id"], _path(root, row["audio_path"]), corpus,
                version or "user-specified", row["label"], f"fold{fold + 1}", speaker_id=row["speaker_id"],
                fold=fold + 1, split_protocol=f"speaker_group_kfold:{folds}", split_seed=seed))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return _write(records, output)


def read_manifest(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"sample_id", "audio_path", "dataset", "dataset_version", "labels", "split"}
    for number, row in enumerate(records, 1):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"Manifest row {number} missing fields: {sorted(missing)}")
    ids = [row["sample_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate sample_id values")
    return records


def manifest_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
