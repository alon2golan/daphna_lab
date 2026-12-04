"""Dataset registry: one spec per supported ``run-al`` dataset.

The trainer, objectives, per-run plots and cross-run summaries read dataset
rules (split protocol, task, label field, class vocabulary, graphed metrics)
from here instead of checking dataset names. Every alias maps to one spec.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..task import Task


def dcase_task_number(name: str) -> int | None:
    """DCASE 2016 task (1: scenes, 4: events) for a DCASE alias, else ``None``."""
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if normalized in {"dcase", "dcase2016", "dcase20161"}:
        return 1
    if normalized == "dcase20164":
        return 4
    return None


SINGLE_LABEL_METRICS = ("mAP", "accuracy", "macro_f1", "balanced_accuracy")
MULTI_LABEL_METRICS = ("mAP", "micro_f1", "macro_f1")
SEGMENT_METRICS = ("segment_er", "segment_f_score")
LOWER_IS_BETTER = frozenset({"segment_er"})

DEFAULT_POOL_SPLITS = ("train",)
DEFAULT_DEVELOPMENT_SPLITS = ("development", "validation", "dev")
DEFAULT_EVALUATION_SPLITS = ("evaluation", "eval", "test")

URBANSOUND8K_CLASSES = (  # official classID order 0-9
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music")

SPEECH_COMMANDS_V2_CLASSES = (  # the 35 v0.02 keyword folders ("v2-35" task)
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow", "forward",
    "four", "go", "happy", "house", "learn", "left", "marvin", "nine", "no", "off", "on",
    "one", "right", "seven", "sheila", "six", "stop", "three", "tree", "two", "up",
    "visual", "wow", "yes", "zero")


def _scalar(labels: Any) -> str:
    return str(labels)


def _esc50(labels: Any) -> str:
    return str(labels["target"])


def _urbansound8k(labels: Any) -> str:
    return str(labels["class_name"] if isinstance(labels, dict) else labels)


def _label_list(labels: Any) -> list[str]:
    if isinstance(labels, str):
        labels = [value for value in labels.split(",") if value]
    return [str(value) for value in labels]


def _audioset(labels: Any) -> list[str]:
    return [str(value["mid"] if isinstance(value, dict) else value) for value in labels]


def _source_group(record: dict) -> str:
    """Clips cut from one source recording (ESC-50 ``src_file``, UrbanSound8K ``fsID``)."""
    source = record.get("source_id")
    return f"source:{source}" if source not in (None, "") else f"sample:{record['sample_id']}"


def _dcase_group(record: dict) -> str:
    """Segments of one original DCASE recording share the ``aNNN`` / ``bNNN`` prefix."""
    recording = record.get("source_recording_id") or record.get("recording_id")
    if recording in (None, ""):
        return f"sample:{record['sample_id']}"
    return f"recording:{str(recording).split('_')[0]}"


def _speaker_group(record: dict) -> str:
    speaker = record.get("speaker_id")
    return f"speaker:{speaker}" if speaker not in (None, "") else f"sample:{record['sample_id']}"


def _sample_group(record: dict) -> str:
    return f"sample:{record['sample_id']}"


def _present(value: Any) -> bool:
    return value not in (None, "")


def _freesound_source(field_name: str) -> Callable[[dict], str | None]:
    """``freesound:<id>``; numeric IDs are normalized ("100032", 100032 and "100032.0" agree)."""
    def source(record: dict) -> str | None:
        value = record.get(field_name)
        if not _present(value):
            return None
        text = str(value).strip()
        try:
            text = str(int(float(text)))
        except ValueError:
            pass
        return f"freesound:{text}"
    return source


def _youtube_source(record: dict) -> str | None:
    value = record.get("source_video_id")
    return f"youtube:{value}" if _present(value) else None


def _speech_commands_source(record: dict) -> str | None:
    return f"speechcommands:{record['sample_id']}"


def _dcase_source(record: dict) -> str | None:
    recording = record.get("source_recording_id") or record.get("recording_id")
    return f"tut2016:{str(recording).split('_')[0]}" if _present(recording) else None


def _no_source(record: dict) -> str | None:
    return None


def generic_labels(labels: Any) -> list[str] | str:
    """Fallback for manifests that are not in the registry."""
    if isinstance(labels, dict) and "target" in labels:
        return str(labels["target"])
    if isinstance(labels, list):
        return [str(value) for value in labels]
    return str(labels)


@dataclass(frozen=True)
class DatasetSpec:
    """Rules for one dataset.

    ``protocol`` is one of:
      * ``leave_one_fold_out``: each value of the integer ``fold`` field is the
        test set once; every other row is the pool (ESC-50, UrbanSound8K).
      * ``fold_field``: configured ``folds:`` select test rows by ``fold``;
        evaluation splits are never pooled (DCASE 2016). Without ``folds:``
        the official split mapping is used.
      * ``official``: ``pool_splits`` / ``development_splits`` /
        ``evaluation_splits`` (overridable under ``dataset:`` in the config).
    ``vocabulary`` is ``pool`` (sorted labels seen in the training pool),
    ``fixed`` (``fixed_classes``), ``fsd50k`` (``vocabulary.csv``) or
    ``audioset`` (527-class ``class_labels_indices.csv``).
    ``group_fn`` maps a record to the unit a validation holdout keeps together
    (one source recording or speaker), so holdout and pool never share one.
    ``source_fn`` maps a record to a namespaced source-recording ID
    (``freesound:<id>``, ``youtube:<id>``, ...). ESC-50, UrbanSound8K and FSD50K
    share the ``freesound:`` namespace, so the fine-tuning overlap guard sees the
    same recording across datasets.
    """

    key: str
    task: Task
    protocol: str
    label_fn: Callable[[Any], Any]
    vocabulary: str = "pool"
    fixed_classes: tuple[str, ...] = ()
    pool_splits: tuple[str, ...] = DEFAULT_POOL_SPLITS
    development_splits: tuple[str, ...] = DEFAULT_DEVELOPMENT_SPLITS
    evaluation_splits: tuple[str, ...] = DEFAULT_EVALUATION_SPLITS
    pool_development_from_splits: bool = True
    segment_metrics: bool = False
    aliases: tuple[str, ...] = field(default_factory=tuple)
    group_fn: Callable[[dict], str] = _sample_group
    source_fn: Callable[[dict], str | None] = _no_source

    @property
    def label_setting(self) -> str:
        return "single" if self.task == Task.multiclass else "multi"

    @property
    def metrics(self) -> tuple[str, ...]:
        """Metrics graphed in per-run plots and cross-run summaries."""
        base = SINGLE_LABEL_METRICS if self.task == Task.multiclass else MULTI_LABEL_METRICS
        return base + (SEGMENT_METRICS if self.segment_metrics else ())

    def labels(self, record: dict) -> Any:
        return self.label_fn(record["labels"])

    def group(self, record: dict) -> str:
        return self.group_fn(record)

    def source_key(self, record: dict) -> str | None:
        return self.source_fn(record)


_SPECS = (
    DatasetSpec("esc50", Task.multiclass, "leave_one_fold_out", _esc50, aliases=("esc50", "esc-50"),
                group_fn=_source_group, source_fn=_freesound_source("source_id")),
    DatasetSpec("urbansound8k", Task.multiclass, "leave_one_fold_out", _urbansound8k,
                vocabulary="fixed", fixed_classes=URBANSOUND8K_CLASSES,
                aliases=("urbansound8k", "us8k", "urbansound"), group_fn=_source_group,
                source_fn=_freesound_source("source_id")),
    DatasetSpec("speech_commands_v2", Task.multiclass, "official", _scalar,
                vocabulary="fixed", fixed_classes=SPEECH_COMMANDS_V2_CLASSES,
                aliases=("speech_commands_v2", "speechcommands_v2", "ks2", "speech_commands", "speechcommands"),
                group_fn=_speaker_group, source_fn=_speech_commands_source),
    DatasetSpec("fsd50k", Task.multilabel, "official", _label_list, vocabulary="fsd50k",
                development_splits=("val", "validation", "development", "dev"),
                aliases=("fsd50k", "fsd-50k"), source_fn=_freesound_source("clip_id")),
    DatasetSpec("as20k", Task.multilabel, "official", _audioset, vocabulary="audioset",
                aliases=("as20k", "audioset"), source_fn=_youtube_source),
    DatasetSpec("dcase2016_1", Task.multiclass, "fold_field", _scalar,
                pool_development_from_splits=False, group_fn=_dcase_group, source_fn=_dcase_source),
    DatasetSpec("dcase2016_4", Task.multilabel, "fold_field", _label_list,
                pool_development_from_splits=False, segment_metrics=True, group_fn=_dcase_group,
                source_fn=_dcase_source),
)
_BY_ALIAS = {alias: spec for spec in _SPECS for alias in spec.aliases}
_BY_KEY = {spec.key: spec for spec in _SPECS}


def get_spec(name: str) -> DatasetSpec | None:
    """Return the spec for a dataset alias, or ``None`` when unsupported."""
    normalized = str(name).strip().lower()
    task = dcase_task_number(normalized)
    if task is not None:
        return _BY_KEY[f"dcase2016_{task}"]
    return _BY_ALIAS.get(normalized) or _BY_ALIAS.get(normalized.replace("-", "_"))


def resolve_dataset(name: str) -> DatasetSpec:
    spec = get_spec(name)
    if spec is None:
        supported = sorted(_BY_ALIAS) + ["dcase2016-1", "dcase2016-4 (and DCASE aliases)"]
        raise ValueError(f"unsupported dataset {name!r} for run-al; supported: {', '.join(supported)}")
    return spec


def metrics_for(dataset: str, label_setting: str | None = None) -> tuple[str, ...]:
    """Graphed metrics for a dataset, falling back to the label-setting defaults."""
    spec = get_spec(dataset)
    if spec is not None:
        return spec.metrics
    if label_setting == "multi":
        return MULTI_LABEL_METRICS
    if label_setting == "single":
        return SINGLE_LABEL_METRICS
    return ("mAP",)


def _read_csv_column(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"class vocabulary CSV has no rows: {path}")
    preferred = next((name for name in ("mid", "event_class", "class_name", "target") if name in rows[0]), None)
    if preferred is None:
        raise ValueError("class vocabulary CSV must have a mid, event_class, class_name, or target column")
    return [str(row[preferred]) for row in rows]


def _fsd50k_vocabulary_path(dataset_cfg: dict, records: list[dict]) -> Path:
    configured = dataset_cfg.get("vocabulary_file") or dataset_cfg.get("class_names_file")
    if configured:
        return Path(configured).expanduser()
    for record in records:
        audio = record.get("audio_path")
        if not audio:
            continue
        root = Path(audio).parent.parent  # <root>/FSD50K.dev_audio/<clip>.wav
        for folder in ("FSD50K.ground_truth", "ground_truth"):
            candidate = root / folder / "vocabulary.csv"
            if candidate.is_file():
                return candidate
        break
    raise FileNotFoundError("FSD50K needs FSD50K.ground_truth/vocabulary.csv; set dataset.vocabulary_file")


def read_fsd50k_vocabulary(path: Path) -> list[str]:
    """Read the header-less ``index,label,mid`` vocabulary in index order."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if rows and not rows[0][0].strip().isdigit():
        rows = rows[1:]  # tolerate a header row
    rows.sort(key=lambda row: int(row[0]))
    values = [row[1].strip() for row in rows]
    if len(values) != 200:
        raise ValueError(f"FSD50K vocabulary must list 200 classes, found {len(values)} in {path}")
    return values


def class_vocabulary(spec: DatasetSpec | None, dataset_cfg: dict, task: Task | str,
                     pool_labels: list, records: list[dict] | None = None) -> list[str]:
    """Class list for one fold. ``dataset.classes`` / ``class_names_file`` override the spec."""
    configured = dataset_cfg.get("classes")
    vocabulary = spec.vocabulary if spec is not None else "pool"
    if configured is not None:
        values = [str(value) for value in configured]
    elif vocabulary == "fsd50k":
        values = read_fsd50k_vocabulary(_fsd50k_vocabulary_path(dataset_cfg, records or []))
    elif dataset_cfg.get("class_names_file"):
        values = _read_csv_column(Path(dataset_cfg["class_names_file"]))
    elif vocabulary == "fixed":
        values = list(spec.fixed_classes)
    elif Task(task) == Task.multiclass:
        values = sorted({str(label) for label in pool_labels})
    else:
        values = sorted({str(label) for labels in pool_labels for label in labels})
    if len(values) != len(set(values)):
        raise ValueError("class vocabulary contains duplicate identifiers")
    if vocabulary == "audioset" and len(values) != 527:
        raise ValueError("AudioSet-20K requires its complete 527-class vocabulary; set dataset.class_names_file to class_labels_indices.csv")
    return values
