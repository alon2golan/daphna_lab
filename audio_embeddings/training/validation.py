"""Validation sets for leak-free hyperparameter selection.

With a ``validation:`` block in the config, every outer fold gets a validation
set that never touches that fold's test rows:

* ``official``: the dataset's development split (FSD50K ``val``, Speech
  Commands ``validation``).
* ``holdout``: a seeded, stratified subset of the fold's pool, removed from the
  pool before budgets are resolved. Records that share a group (one source
  recording, DCASE recording prefix, speaker; see ``DatasetSpec.group_fn``) are
  kept on the same side, and every class keeps at least one pool group.
* ``auto``: ``official`` when the fold has a development split, else ``holdout``.

Without a ``validation:`` block the folds are left exactly as before.
"""
from __future__ import annotations

import zlib
from typing import Any

import numpy as np

from ..data.registry import DatasetSpec
from ..task import Task

VALIDATION_SOURCES = ("auto", "holdout", "official")
DEFAULT_FRACTION = 0.1
DEFAULT_MIN_PER_CLASS = 2
DEFAULT_SEED = 0


def resolve_validation(config: dict) -> dict | None:
    """Normalized ``validation:`` block, or ``None`` when absent (legacy folds)."""
    value = config.get("validation")
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("validation must be a mapping (source, fraction, min_per_class, seed)")
    unknown = set(value) - {"source", "fraction", "min_per_class", "seed"}
    if unknown:
        raise ValueError(f"unknown validation keys: {sorted(unknown)}")
    resolved = {"source": str(value.get("source", "auto")).lower(),
                "fraction": float(value.get("fraction", DEFAULT_FRACTION)),
                "min_per_class": int(value.get("min_per_class", DEFAULT_MIN_PER_CLASS)),
                "seed": int(value.get("seed", DEFAULT_SEED))}
    if resolved["source"] not in VALIDATION_SOURCES:
        raise ValueError(f"validation.source must be one of {', '.join(VALIDATION_SOURCES)}")
    if not 0 < resolved["fraction"] < 1:
        raise ValueError("validation.fraction must be in (0, 1)")
    if resolved["min_per_class"] < 0:
        raise ValueError("validation.min_per_class must be >= 0")
    return resolved


def _label_set(labels: Any) -> tuple[str, ...]:
    if isinstance(labels, (list, tuple)):
        return tuple(sorted({str(value) for value in labels}))
    return (str(labels),)


def holdout_indices(records: list[dict], pool: np.ndarray, spec: DatasetSpec, labels_of,
                    task: Task | str, *, fraction: float, min_per_class: int, seed: int,
                    fold_name: str) -> np.ndarray:
    """Record indices of a stratified, group-preserving holdout drawn from ``pool``.

    Deterministic in (``seed``, ``fold_name``, pool contents), so every run of a
    sweep that shares the seed holds out the same rows.
    """
    pool = np.asarray(pool, dtype=np.int64)
    if not len(pool):
        return np.empty(0, dtype=np.int64)
    members: dict[str, list[int]] = {}
    for index in pool.tolist():
        members.setdefault(spec.group(records[index]), []).append(int(index))
    keys = sorted(members)
    group_labels = [tuple(sorted({label for index in members[key]
                                  for label in _label_set(labels_of(records[index]))})) for key in keys]
    sizes = np.asarray([len(members[key]) for key in keys])
    rng = np.random.default_rng([int(seed), zlib.crc32(str(fold_name).encode("utf-8"))])
    order = rng.permutation(len(keys))
    groups_with: dict[str, list[int]] = {}
    for position in order.tolist():  # random order within every class
        for label in group_labels[position]:
            groups_with.setdefault(label, []).append(position)
    remaining = {label: len(positions) for label, positions in groups_with.items()}
    chosen = np.zeros(len(keys), dtype=bool)

    def take(position: int) -> bool:
        # Never empty a class from the pool: its vocabulary and budgets need it.
        if chosen[position] or any(remaining[label] <= 1 for label in group_labels[position]):
            return False
        chosen[position] = True
        for label in group_labels[position]:
            remaining[label] -= 1
        return True

    records_per_label = {label: int(sizes[positions].sum()) for label, positions in groups_with.items()}
    rarest_first = sorted(groups_with, key=lambda label: (records_per_label[label], label))
    if Task(task) == Task.multiclass:
        # Per-class quota: the fraction of the class, at least min_per_class.
        for label in rarest_first:
            quota = max(min_per_class, int(round(fraction * records_per_label[label])))
            taken = 0
            for position in groups_with[label]:
                if taken >= quota:
                    break
                if take(position):
                    taken += sizes[position]
    else:
        for label in rarest_first:
            taken = int(sum(sizes[p] for p in groups_with[label] if chosen[p]))
            for position in groups_with[label]:
                if taken >= min_per_class:
                    break
                if take(position):
                    taken += sizes[position]
        target = int(round(fraction * len(pool)))
        total = int(sizes[chosen].sum())
        for position in order.tolist():
            if total >= target:
                break
            if take(position):
                total += sizes[position]
    return np.asarray(sorted(index for position in np.flatnonzero(chosen) for index in members[keys[position]]),
                      dtype=np.int64)


def apply_validation(folds: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], records: list[dict],
                     spec: DatasetSpec, labels_of, task: Task | str, validation: dict | None
                     ) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str | None]]:
    """``(name, pool, validation, test, source)`` per fold; ``source`` is None without a block."""
    if validation is None:
        return [(name, pool, dev, test, None) for name, pool, dev, test in folds]
    result = []
    for name, pool, dev, test in folds:
        source = validation["source"]
        if source == "auto":
            source = "official" if len(dev) else "holdout"
        if source == "official":
            if not len(dev):
                raise ValueError(f"validation.source official: fold {name} has no development split; "
                                 "use source: holdout or auto")
            result.append((name, pool, dev, test, "official"))
            continue
        held = holdout_indices(records, pool, spec, labels_of, task, fraction=validation["fraction"],
                               min_per_class=validation["min_per_class"], seed=validation["seed"],
                               fold_name=name)
        if not len(held):
            raise ValueError(f"validation holdout for fold {name} is empty; raise validation.fraction")
        remaining = np.setdiff1d(np.asarray(pool, dtype=np.int64), held)
        result.append((name, remaining, held, test, "holdout"))
    return result
