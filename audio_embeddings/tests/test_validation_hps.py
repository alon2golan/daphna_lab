"""Part C: validation holdout and leak-free select-hps."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from audio_embeddings.data.registry import get_spec
from audio_embeddings.evaluation.select_hps import select, select_hps
from audio_embeddings.evaluation.summarize import collect
from audio_embeddings.task import Task
from audio_embeddings.training.validation import apply_validation, holdout_indices, resolve_validation

ESC = get_spec("esc50")
DCASE4 = get_spec("dcase2016_4")
DCASE1 = get_spec("dcase2016_1")
FSD = get_spec("fsd50k")


def _esc_records():
    """5 folds x 4 classes x 6 clips, 2 clips per source recording."""
    rows = []
    for fold in range(1, 6):
        for c in range(4):
            for i in range(6):
                rows.append({"sample_id": f"{fold}-{c}-{i}", "labels": {"target": c}, "fold": fold,
                             "source_id": f"src{fold}-{c}-{i // 2}", "split": f"fold{fold}"})
    return rows


def _esc_labels(record):
    return ESC.labels(record)


def _fold(records, fold):
    pool = np.asarray([i for i, r in enumerate(records) if r["fold"] != fold])
    test = np.asarray([i for i, r in enumerate(records) if r["fold"] == fold])
    return pool, test


def test_resolve_validation():
    assert resolve_validation({}) is None
    assert resolve_validation({"validation": {}}) == {"source": "auto", "fraction": 0.1, "min_per_class": 2, "seed": 0}
    for bad in ({"source": "test"}, {"fraction": 0}, {"fraction": 1}, {"min_per_class": -1}, {"oops": 1}):
        with pytest.raises(ValueError):
            resolve_validation({"validation": bad})


def test_holdout_disjoint_stratified_grouped_and_deterministic():
    records = _esc_records()
    pool, test = _fold(records, 1)
    held = holdout_indices(records, pool, ESC, _esc_labels, Task.multiclass, fraction=0.1,
                           min_per_class=2, seed=0, fold_name="fold1")
    assert set(held) <= set(pool) and not set(held) & set(test)
    remaining = set(pool) - set(held)
    classes = {c: [i for i in held if records[i]["labels"]["target"] == c] for c in range(4)}
    # 24 pool clips per class: quota max(2, round(2.4)) = 2 clips, i.e. one 2-clip source group
    assert all(len(items) == 2 for items in classes.values())
    assert all(any(records[i]["labels"]["target"] == c for i in remaining) for c in range(4))
    held_sources = {records[i]["source_id"] for i in held}
    assert not held_sources & {records[i]["source_id"] for i in remaining}
    again = holdout_indices(records, pool, ESC, _esc_labels, Task.multiclass, fraction=0.1,
                            min_per_class=2, seed=0, fold_name="fold1")
    assert np.array_equal(held, again)
    other = holdout_indices(records, pool, ESC, _esc_labels, Task.multiclass, fraction=0.1,
                            min_per_class=2, seed=1, fold_name="fold1")
    assert not np.array_equal(held, other)


def test_holdout_never_empties_a_class():
    records = [{"sample_id": f"s{i}", "labels": {"target": "rare" if i == 0 else "common"}, "fold": 1,
                "split": "fold1"} for i in range(20)]
    pool = np.arange(20)
    held = holdout_indices(records, pool, get_spec("dcase2016_1"), lambda r: r["labels"]["target"],
                           Task.multiclass, fraction=0.5, min_per_class=3, seed=0, fold_name="x")
    assert 0 not in held  # the only "rare" row stays in the pool


def test_dcase_holdout_keeps_recordings_together():
    records = []
    for rec in range(12):
        prefix = ("a" if rec % 2 else "b") + f"{rec:03d}"
        for seg in range(3):
            records.append({"sample_id": f"{prefix}_{seg}", "recording_id": f"{prefix}_{seg * 10}_{seg * 10 + 10}",
                            "labels": ["speech"] + (["car"] if rec % 3 == 0 else []), "fold": "1", "split": "train"})
    pool = np.arange(len(records))
    held = holdout_indices(records, pool, DCASE4, DCASE4.labels, Task.multilabel, fraction=0.25,
                           min_per_class=1, seed=0, fold_name="fold2")
    held_groups = {records[i]["recording_id"].split("_")[0] for i in held}
    rest_groups = {records[i]["recording_id"].split("_")[0] for i in set(pool) - set(held)}
    assert held_groups and not held_groups & rest_groups
    assert len(held) % 3 == 0 and any("car" in records[i]["labels"] for i in held)
    assert len(held) >= round(0.25 * len(records))


def test_apply_validation_sources():
    records = _esc_records()
    pool, test = _fold(records, 1)
    folds = [("fold1", pool, np.empty(0, dtype=int), test)]
    assert apply_validation(folds, records, ESC, _esc_labels, Task.multiclass, None)[0][4] is None
    name, new_pool, held, new_test, source = apply_validation(
        folds, records, ESC, _esc_labels, Task.multiclass, resolve_validation({"validation": {}}))[0]
    assert source == "holdout" and len(new_pool) + len(held) == len(pool) and np.array_equal(new_test, test)
    official = [("official", pool[:50], pool[50:60], test)]
    assert apply_validation(official, records, ESC, _esc_labels, Task.multiclass,
                            resolve_validation({"validation": {"source": "auto"}}))[0][4] == "official"
    with pytest.raises(ValueError, match="no development split"):
        apply_validation(folds, records, ESC, _esc_labels, Task.multiclass,
                         resolve_validation({"validation": {"source": "official"}}))


# ---------------------------------------------------------------- select-hps

def _sweep_rows(lr, val_offset, test_offset, folds=("fold1", "fold2"), method="random", delta=None):
    rows = []
    for fold in folds:
        for seed in (42, 43):
            for budget in (10, 20):
                rows.append({"dataset": "esc50", "backbone": "ssast", "adaptation": "linearprob",
                             "method": method, "delta": delta, "delta_label": delta, "fold": fold, "seed": seed,
                             "budget_unit": "count", "nominal_budget": budget, "actual_queries": budget,
                             "hp": json.dumps({"training.learning_rate": lr}),
                             "mAP": 0.5 + test_offset + 0.01 * budget, "accuracy": 0.4 + test_offset,
                             "val_mAP": 0.5 + val_offset + 0.01 * budget, "val_accuracy": 0.4 + val_offset})
    return rows


def test_select_uses_validation_only():
    rows = _sweep_rows(0.01, 0.10, 0.00) + _sweep_rows(0.001, 0.00, 0.20)
    selection, grid, warnings = select(rows)
    assert {item["fold"] for item in selection} == {"fold1", "fold2"}
    assert all(json.loads(item["hp"]) == {"training.learning_rate": 0.01} for item in selection)
    assert all(item["selection_metric"] == "val_mAP" for item in selection)
    assert sum(item["selected"] for item in grid) == 2 and len(grid) == 4
    corrupted = [dict(row, mAP=-row["mAP"] * 100, accuracy=99.0) for row in rows]
    assert select(corrupted)[0] == selection


def test_select_lower_is_better_and_delta_settings():
    rows = []
    for delta, er in ((0.25, 0.4), (0.5, 0.2)):
        for row in _sweep_rows(0.01, 0, 0, folds=("fold1",), method="probcover", delta=delta):
            row["val_segment_er"] = er
            rows.append(row)
    selection, _, _ = select(rows, "segment_er")
    assert selection[0]["delta_label"] == 0.5 and selection[0]["selection_rule"] == "lower_is_better"


def _write_run(base: Path, name: str, rows: list[dict], hp: dict) -> None:
    path = base / name
    path.mkdir(parents=True)
    (path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    config = {"acquisition": {"method": "random"}, "adaptation": "linearprob",
              "sweep_job": {"index": 0, "parameters": {"acquisition.method": "random", **hp}}}
    (path / "run.json").write_text(json.dumps({"config": config, "metadata_schema_version": 2,
                                               "objective": {"task": "multiclass"}}), encoding="utf-8")


def test_select_hps_end_to_end_and_summarize_filter(tmp_path):
    base = tmp_path / "outputs"
    base.mkdir()
    _write_run(base, "esc50-ssast-aaaaaaaaaaaa", _sweep_rows(0.01, 0.10, 0.00), {"training.learning_rate": 0.01})
    _write_run(base, "esc50-ssast-bbbbbbbbbbbb", _sweep_rows(0.001, 0.00, 0.20), {"training.learning_rate": 0.001})
    out = select_hps(base)
    assert out == base.resolve()
    with (base / "hp_selection.csv").open(encoding="utf-8", newline="") as stream:
        selection = list(csv.DictReader(stream))
    assert len(selection) == 2 and all(row["param:training.learning_rate"] == "0.01" for row in selection)
    for name in ("hp_grid.csv", "hp_selected_scores.csv", "hp_selected_rows.csv", "hp_selection.md"):
        assert (base / name).is_file(), name
    with (base / "hp_selected_scores.csv").open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    assert sorted(float(row["mAP_mean"]) for row in scores) == pytest.approx([0.6, 0.7])
    # summarize now keeps only the selected run's rows
    collection = collect(base)
    assert {row["run_dir"] for row in collection.rows} == {str(base.resolve() / "esc50-ssast-aaaaaaaaaaaa")}
    # select-hps itself ignores an existing hp_selection.csv
    assert len(collect(base, apply_selection=False).rows) == 16


def test_select_hps_without_validation_columns_fails(tmp_path):
    base = tmp_path / "outputs"
    base.mkdir()
    rows = [{k: v for k, v in row.items() if not k.startswith("val_")} for row in _sweep_rows(0.01, 0, 0)]
    _write_run(base, "esc50-ssast-cccccccccccc", rows, {"training.learning_rate": 0.01})
    with pytest.raises(ValueError, match="validation"):
        select_hps(base)
