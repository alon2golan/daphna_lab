"""Registry rules: labels, splits, folds and vocabularies for one row per dataset."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from audio_embeddings.data.manifest import build_manifest, read_manifest
from audio_embeddings.data.registry import (MULTI_LABEL_METRICS, SEGMENT_METRICS, SINGLE_LABEL_METRICS,
                                            SPEECH_COMMANDS_V2_CLASSES, URBANSOUND8K_CLASSES,
                                            class_vocabulary, get_spec, metrics_for, resolve_dataset)
from audio_embeddings.task import Task
from audio_embeddings.training.objectives import labels_from_record, resolve_objective
from audio_embeddings.training.trainer_al import _make_folds


def _write_csv(path: Path, header: list[str] | None, rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if header:
            writer.writerow(header)
        writer.writerows(rows)


def _manifest(tmp_path: Path, dataset: str, root: Path) -> list[dict]:
    output = tmp_path / f"{dataset}.jsonl"
    build_manifest(dataset, root, output)
    return read_manifest(output)


# --- aliases, tasks, metrics -------------------------------------------------

@pytest.mark.parametrize("alias,key", [
    ("esc50", "esc50"), ("urbansound8k", "urbansound8k"), ("us8k", "urbansound8k"),
    ("ks2", "speech_commands_v2"), ("speech_commands_v2", "speech_commands_v2"),
    ("fsd50k", "fsd50k"), ("as20k", "as20k"), ("audioset", "as20k"),
    ("dcase2016-1", "dcase2016_1"), ("dcase", "dcase2016_1"), ("dcase2016_4", "dcase2016_4")])
def test_aliases(alias, key):
    assert resolve_dataset(alias).key == key


def test_unknown_dataset_is_rejected():
    assert get_spec("cifar10") is None
    with pytest.raises(ValueError, match="unsupported dataset"):
        resolve_dataset("cifar10")


def test_metric_lists():
    assert metrics_for("esc50") == SINGLE_LABEL_METRICS
    assert metrics_for("urbansound8k")[0] == "mAP"
    assert metrics_for("fsd50k") == MULTI_LABEL_METRICS
    assert metrics_for("dcase2016-4") == MULTI_LABEL_METRICS + SEGMENT_METRICS
    assert metrics_for("dcase2016-1") == SINGLE_LABEL_METRICS


@pytest.mark.parametrize("dataset,task", [("esc50", Task.multiclass), ("urbansound8k", Task.multiclass),
                                          ("ks2", Task.multiclass), ("fsd50k", Task.multilabel),
                                          ("as20k", Task.multilabel), ("dcase2016-4", Task.multilabel),
                                          ("dcase2016-1", Task.multiclass)])
def test_default_objective(dataset, task):
    assert resolve_objective({}, dataset).task == task


# --- one manifest row per dataset ---------------------------------------------

def test_urbansound8k_labels_folds_and_vocabulary(tmp_path):
    root = tmp_path / "UrbanSound8K"
    rows = [[f"{fold}00-{cid}-0-0.wav", str(1000 + fold), "0", "1", "1", str(fold), str(cid), name]
            for fold in range(1, 11) for cid, name in enumerate(URBANSOUND8K_CLASSES[:3])]
    _write_csv(root / "metadata" / "UrbanSound8K.csv",
               ["slice_file_name", "fsID", "start", "end", "salience", "fold", "classID", "class"], rows)
    records = _manifest(tmp_path, "urbansound8k", root)
    assert records[0]["labels"] == {"class_id": 0, "class_name": "air_conditioner"}
    assert labels_from_record(records[0], "urbansound8k") == "air_conditioner"
    spec = resolve_dataset("urbansound8k")
    folds = _make_folds(records, spec, {}, None)
    assert [name for name, *_ in folds] == [f"fold{n}" for n in range(1, 11)]
    for name, pool, dev, test in folds:
        fold = int(name[4:])
        assert all(records[i]["fold"] == fold for i in test)
        assert all(records[i]["fold"] != fold for i in pool)
        assert len(dev) == 0 and len(pool) + len(test) == len(records)
    pool_labels = [labels_from_record(records[i], "urbansound8k") for i in folds[0][1]]
    assert class_vocabulary(spec, {}, Task.multiclass, pool_labels) == list(URBANSOUND8K_CLASSES)


def test_speech_commands_labels_splits_and_vocabulary(tmp_path):
    root = tmp_path / "speech_commands_v0.02"
    files = {"yes/aaa_nohash_0.wav": "train", "no/bbb_nohash_0.wav": "validation", "up/ccc_nohash_1.wav": "test"}
    for rel in files:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"")
    (root / "_background_noise_").mkdir()
    (root / "_background_noise_" / "noise.wav").write_bytes(b"")
    (root / "validation_list.txt").write_text("no/bbb_nohash_0.wav\n", encoding="utf-8")
    (root / "testing_list.txt").write_text("up/ccc_nohash_1.wav\n", encoding="utf-8")
    records = _manifest(tmp_path, "ks2", root)
    assert {row["sample_id"]: row["split"] for row in records} == files
    assert {labels_from_record(row, "speech_commands_v2") for row in records} == {"yes", "no", "up"}
    spec = resolve_dataset("ks2")
    [(name, pool, dev, test)] = _make_folds(records, spec, {}, None)
    assert name == "official"
    assert [records[i]["split"] for i in pool] == ["train"]
    assert [records[i]["split"] for i in dev] == ["validation"]
    assert [records[i]["split"] for i in test] == ["test"]
    vocabulary = class_vocabulary(spec, {}, Task.multiclass, ["yes"])
    assert vocabulary == list(SPEECH_COMMANDS_V2_CLASSES) and len(vocabulary) == 35


def test_fsd50k_labels_splits_and_vocabulary(tmp_path):
    root = tmp_path / "FSD50K"
    truth = root / "FSD50K.ground_truth"
    _write_csv(truth / "dev.csv", ["fname", "labels", "mids", "split"],
               [["1", "Bark,Dog,Animal", "/m/1,/m/2,/m/3", "train"], ["2", "Rain", "/m/4", "val"]])
    _write_csv(truth / "eval.csv", ["fname", "labels", "mids"], [["3", "Bark,Animal", "/m/1,/m/3"]])
    names = ["Bark", "Dog", "Animal", "Rain"] + [f"Class_{n}" for n in range(196)]
    _write_csv(truth / "vocabulary.csv", None, [[str(i), name, f"/m/{i}"] for i, name in enumerate(names)])
    (root / "FSD50K.dev_audio").mkdir()
    records = _manifest(tmp_path, "fsd50k", root)
    by_id = {row["sample_id"]: row for row in records}
    assert labels_from_record(by_id["1"], "fsd50k") == ["Bark", "Dog", "Animal"]
    assert {row["split"] for row in records} == {"train", "val", "evaluation"}
    spec = resolve_dataset("fsd50k")
    [(name, pool, dev, test)] = _make_folds(records, spec, {}, None)
    assert [records[i]["sample_id"] for i in pool] == ["1"]
    assert [records[i]["sample_id"] for i in dev] == ["2"]
    assert [records[i]["sample_id"] for i in test] == ["3"]
    vocabulary = class_vocabulary(spec, {}, Task.multilabel, [], records)  # auto-discovered next to the audio
    assert vocabulary == names
    explicit = class_vocabulary(spec, {"vocabulary_file": str(truth / "vocabulary.csv")}, Task.multilabel, [])
    assert explicit == names


def test_fsd50k_vocabulary_must_have_200_classes(tmp_path):
    path = tmp_path / "vocabulary.csv"
    _write_csv(path, None, [["0", "Bark", "/m/1"]])
    with pytest.raises(ValueError, match="200 classes"):
        class_vocabulary(resolve_dataset("fsd50k"), {"vocabulary_file": str(path)}, Task.multilabel, [])


# --- existing datasets reproduce the pre-registry rules exactly -----------------

def _legacy_labels(record, dataset):
    labels = record["labels"]
    from audio_embeddings.data.registry import dcase_task_number
    task_number = dcase_task_number(dataset)
    if task_number == 1:
        return str(labels)
    if task_number == 4:
        return [str(value) for value in labels]
    if dataset.lower() == "esc50":
        return str(labels["target"])
    if dataset.lower() in {"as20k", "audioset"}:
        return [str(value["mid"] if isinstance(value, dict) else value) for value in labels]
    raise AssertionError(dataset)


def _legacy_make_folds(records, dataset, dataset_cfg, requested):
    from audio_embeddings.data.registry import dcase_task_number
    split_names = np.asarray([str(row["split"]).lower() for row in records])
    data = dataset.lower()
    if data == "esc50":
        folds = requested or sorted({int(row["fold"]) for row in records})
        result = []
        for fold in folds:
            test = np.asarray([i for i, row in enumerate(records) if int(row.get("fold", -1)) == int(fold)])
            pool = np.asarray([i for i, row in enumerate(records) if int(row.get("fold", -1)) != int(fold)])
            result.append((f"fold{fold}", pool, np.empty(0, dtype=int), test))
        return result
    if requested and dataset_cfg.get("fold_field", True):
        result = []
        for fold in requested:
            test = np.flatnonzero(np.asarray([str(row.get("fold", "")) == str(fold) and split_names[i] not in {"evaluation", "eval", "test"} for i, row in enumerate(records)]))
            pool_mask = np.asarray([str(row.get("fold", "")) != str(fold) and split_names[i] not in {"evaluation", "eval", "test"} for i, row in enumerate(records)])
            if dcase_task_number(data) is not None:
                dev = np.empty(0, dtype=int)
            else:
                dev_mask = np.isin(split_names, ["development", "validation", "dev"])
                pool_mask &= ~dev_mask
                dev = np.flatnonzero(dev_mask)
            pool = np.flatnonzero(pool_mask)
            if len(test) and len(pool):
                result.append((f"fold{fold}", pool, dev, test))
        if result:
            return result
    pool = np.flatnonzero(np.isin(split_names, ["train"]))
    development = np.flatnonzero(np.isin(split_names, ["development", "validation", "dev"]))
    test = np.flatnonzero(np.isin(split_names, ["evaluation", "eval", "test"]))
    return [("official", pool, development, test)]


def _records_for(dataset):
    rng = np.random.default_rng(0)
    if dataset == "esc50":
        return [{"sample_id": f"{i}.wav", "labels": {"target": int(i % 12), "category": "x"},
                 "split": f"fold{i % 5 + 1}", "fold": i % 5 + 1} for i in range(60)]
    if dataset == "as20k":
        return [{"sample_id": f"v{i}", "labels": [{"mid": f"/m/{j}", "name": "x"} for j in rng.choice(9, 2, replace=False)],
                 "split": "train" if i < 40 else "evaluation"} for i in range(60)]
    if dataset == "dcase2016-1":
        return [{"sample_id": f"a{i:03d}", "labels": ["beach", "bus", "home"][i % 3],
                 "split": f"fold{i % 4 + 1}", "fold": str(i % 4 + 1)} for i in range(48)] + [
                {"sample_id": f"e{i:03d}", "labels": "bus", "split": "evaluation", "fold": "1"} for i in range(6)]
    if dataset == "dcase2016_4":
        return [{"sample_id": f"a{i:03d}_0000", "labels": sorted({["dog", "car", "bird"][i % 3], "speech"}),
                 "split": "development", "fold": str(i % 4 + 1)} for i in range(40)] + [
                {"sample_id": f"e{i:03d}_0000", "labels": ["car"], "split": "evaluation", "fold": "1"} for i in range(5)]
    raise AssertionError(dataset)


@pytest.mark.parametrize("dataset,requested", [("esc50", None), ("esc50", [2, 3]), ("as20k", None),
                                               ("dcase2016-1", [1, 2, 3, 4]), ("dcase2016-1", None),
                                               ("dcase2016_4", [1, 2]), ("as20k", [1])])
def test_existing_datasets_match_legacy_rules(dataset, requested):
    records = _records_for(dataset)
    spec = resolve_dataset(dataset)
    old = _legacy_make_folds(records, dataset, {}, requested)
    if any(not len(pool) or not len(test) for _, pool, _, test in old):
        with pytest.raises(ValueError, match="split mapping"):  # the legacy code raised here too
            _make_folds(records, spec, {}, requested)
    else:
        new = _make_folds(records, spec, {}, requested)
        assert len(new) == len(old)
        for (n1, p1, d1, t1), (n2, p2, d2, t2) in zip(new, old):
            assert n1 == n2
            assert np.array_equal(p1, p2) and np.array_equal(d1, d2) and np.array_equal(t1, t2)
    for record in records:
        assert labels_from_record(record, dataset) == _legacy_labels(record, dataset)
    labels = [labels_from_record(record, dataset) for record in records]
    task = resolve_objective({}, dataset).task
    if dataset != "as20k":  # AS-20K requires the 527-class file both before and after
        expected = (sorted({str(v) for v in labels}) if task == Task.multiclass
                    else sorted({str(v) for row in labels for v in row}))
        assert class_vocabulary(spec, {}, task, labels) == expected
    else:
        with pytest.raises(ValueError, match="527"):
            class_vocabulary(spec, {}, task, labels)


def test_configured_classes_override_spec():
    spec = resolve_dataset("urbansound8k")
    assert class_vocabulary(spec, {"classes": ["a", "b"]}, Task.multiclass, []) == ["a", "b"]
    assert json.dumps(class_vocabulary(spec, {}, Task.multiclass, [])) == json.dumps(list(URBANSOUND8K_CLASSES))
