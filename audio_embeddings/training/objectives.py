"""Configurable task objectives and target encoding for audio classifiers."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from ..task import Task
from ..data.registry import generic_labels, get_spec


@dataclass
class Objective:
    name: str
    task: Task
    output: str
    target: str
    reduction: str
    threshold: float | None = None


def resolve_objective(config: dict, dataset: str) -> Objective:
    spec = get_spec(dataset)
    multi_default = spec is not None and spec.task == Task.multilabel
    default = {"name": "bce_with_logits", "task": Task.multilabel, "output": "sigmoid", "target": "multi_hot", "reduction": "mean", "threshold": 0.5} if multi_default else {
        "name": "cross_entropy", "task": Task.multiclass, "output": "softmax", "target": "class_index", "reduction": "mean", "threshold": None}
    merged = {**default, **(config or {})}
    try:
        merged["task"] = Task(merged["task"])
    except ValueError as exc:
        raise ValueError("objective.task must be multiclass or multilabel") from exc
    allowed = {"cross_entropy", "bce_with_logits", "focal_bce"}
    if merged["name"] not in allowed:
        raise ValueError(f"unknown objective {merged['name']!r}; registered objectives: {sorted(allowed)}")
    if merged["task"] == Task.multiclass and merged["name"] != "cross_entropy":
        raise ValueError("multiclass objective currently requires cross_entropy")
    if merged["task"] == Task.multilabel and merged["name"] == "cross_entropy":
        raise ValueError("cross_entropy requires multiclass task")
    return Objective(**merged)


def encode_targets(labels: list, class_names: list[str], objective: Objective) -> np.ndarray:
    indices = {label: i for i, label in enumerate(class_names)}
    if objective.task == Task.multiclass:
        result = []
        for label in labels:
            if label not in indices:
                raise ValueError(f"label {label!r} is not in configured class vocabulary")
            result.append(indices[label])
        return np.asarray(result, dtype=np.int64)
    out = np.zeros((len(labels), len(class_names)), dtype=np.float32)
    for row, sample_labels in enumerate(labels):
        for label in sample_labels:
            if label not in indices:
                raise ValueError(f"label {label!r} is absent from configured class vocabulary; provide dataset.classes or dataset.class_names_file")
            out[row, indices[label]] = 1.0
    return out


def labels_from_record(record: dict, dataset: str, objective: Objective | None = None) -> list[str] | str:
    """Label(s) of one manifest row, read with the dataset's registry rule."""
    spec = get_spec(dataset)
    if spec is not None:
        return spec.labels(record)
    return generic_labels(record["labels"])
