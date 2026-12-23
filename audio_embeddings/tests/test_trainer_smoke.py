"""End-to-end ``run_experiment`` on synthetic features for each new dataset (CPU, seconds).

Feature extraction is replaced by a stub that writes a feature cache with
class-dependent random embeddings, so the AL loop, folds, vocabularies,
metrics, reporting and ``summarize`` run exactly as in a real linear-probe run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audio_embeddings.data.registry import SPEECH_COMMANDS_V2_CLASSES, URBANSOUND8K_CLASSES
from audio_embeddings.evaluation.summarize import summarize
from audio_embeddings.training import trainer_al

METHODS = ["random", "probcover", "margin", "core_set", "max_herding", "typiclust", "typiclust_old"]
REAL_WRITE_SCORES = trainer_al.write_scores


def _stub_extract(manifest, model_name, checkpoint, output, **_):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = np.random.default_rng(0)
    centres = {}
    embeddings = []
    for record in records:
        labels = record["labels"]
        key = json.dumps(labels, sort_keys=True)
        centres.setdefault(key, rng.normal(size=16))
        embeddings.append(centres[key] + 0.3 * rng.normal(size=16))
    np.savez(output / "embeddings.npz", sample_ids=np.asarray([r["sample_id"] for r in records]),
             embeddings=np.asarray(embeddings, dtype=np.float32))
    (output / "failures.json").write_text("[]", encoding="utf-8")
    (output / "run.json").write_text(json.dumps({"preprocessing_id": "stub", "feature_cache_complete": True}),
                                     encoding="utf-8")
    return output


def _record(sample_id, labels, split, **extra):
    return {"sample_id": sample_id, "audio_path": None, "dataset": "x", "dataset_version": "1",
            "labels": labels, "split": split, **extra}


def _urbansound8k():
    return [_record(f"{fold}-{c}-{i}.wav", {"class_id": c, "class_name": name}, f"fold{fold}", fold=fold)
            for fold in (1, 2, 3) for c, name in enumerate(URBANSOUND8K_CLASSES[:5]) for i in range(4)]


def _speech_commands():
    words = SPEECH_COMMANDS_V2_CLASSES[:6]
    return [_record(f"{w}/{split}{i}_nohash_0.wav", w, split)
            for split, count in (("train", 8), ("validation", 2), ("test", 3)) for w in words for i in range(count)]


def _fsd50k():
    names = ["Bark", "Dog", "Rain", "Car"]
    rows = []
    for split, count in (("train", 30), ("val", 10), ("evaluation", 12)):
        for i in range(count):
            labels = [names[i % 4]] + ([names[(i + 1) % 4]] if i % 3 == 0 else [])
            rows.append(_record(f"{split}{i}", labels, split, clip_id=f"{split}{i}"))
    return rows


CASES = {
    "urbansound8k": (_urbansound8k, {"folds": [1, 2]}, {"methods": METHODS}),
    "speech_commands_v2": (_speech_commands, {}, {"methods": METHODS}),
    # 200-class threshold tuning is slow on CPU; geometry is covered by the other two cases
    "fsd50k": (_fsd50k, {}, {"multilabel": True, "methods": ["random", "probcover", "margin"]}),
}


@pytest.mark.parametrize("dataset", sorted(CASES))
def test_run_experiment_on_new_dataset(dataset, tmp_path, monkeypatch):
    _run_case(dataset, tmp_path, monkeypatch, *CASES[dataset])


def test_probcover_tune_delta(tmp_path, monkeypatch):
    """tune_delta: one ProbCover setting per fold whose radius comes from the purity rule."""
    acquisition = {"methods": ["probcover"], "feature_transform": "l2", "delta": 0.9,
                   "deltas": [0.5, 0.9], "tune_delta": True, "block_size": 5}
    rows = _run_case("urbansound8k", tmp_path, monkeypatch, _urbansound8k,
                     {"folds": [1, 2], "acquisition": acquisition}, {"methods": ["probcover"]})
    al_rows = [row for row in rows if row["method"] == "probcover"]
    assert al_rows and all(row["delta_selection"]["delta_mode"] == "purity_tuned" for row in al_rows)
    assert all(row["delta"] == row["delta_selection"]["delta"] for row in al_rows)
    # one setting (not the two configured deltas): 2 folds x 1 seed x 2 budgets
    assert len(al_rows) == 4


def test_validation_holdout_and_val_columns(tmp_path, monkeypatch):
    validation = {"validation": {"source": "auto", "fraction": 0.2, "min_per_class": 1, "seed": 0},
                  "sweep_job": {"index": 3, "parameters": {"training.learning_rate": 0.01}}}
    us8k = _run_case("urbansound8k", tmp_path / "us", monkeypatch, _urbansound8k,
                     {"folds": [1, 2], **validation}, {"methods": ["random", "probcover"]})
    for row in us8k:
        assert row["validation_source"] == "holdout" and row["validation_samples_scored"] > 0
        assert {"val_mAP", "val_accuracy"} <= set(row)
        assert json.loads(row["hp"]) == {"training.learning_rate": 0.01}
    reference = [row for row in us8k if row["method"] == "full_label_supervised_reference"]
    # pool of 2 folds x 5 classes x 4 clips = 40, minus round(0.2 * 8) = 2 clips per class
    assert {row["nominal_budget"] for row in reference} == {40 - 5 * 2}
    assert {row["validation_samples_scored"] for row in reference} == {10}
    sc = _run_case("speech_commands_v2", tmp_path / "sc", monkeypatch, _speech_commands, validation,
                   {"methods": ["random"]})
    assert {row["validation_source"] for row in sc} == {"official"}
    assert {row["validation_samples_scored"] for row in sc} == {12}


def _run_case(dataset, tmp_path, monkeypatch, builder, extra_config, flags):
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(trainer_al, "extract", _stub_extract)
    real_write_scores = REAL_WRITE_SCORES
    # per-budget plots are redrawn after every budget; draw them once at the end instead
    monkeypatch.setattr(trainer_al, "write_scores", lambda run_dir, rows: None)
    methods = flags["methods"]
    records = builder()
    manifest = tmp_path / f"{dataset}.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"stub")
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"source": "stub", "pretraining_data": "none", "license": "none",
                                      "evaluation_audio_excluded": True, "supervised_finetuning": False}),
                          encoding="utf-8")
    dataset_cfg = {"name": dataset, "manifest": str(manifest)}
    if dataset == "fsd50k":
        vocabulary = tmp_path / "vocabulary.csv"
        names = ["Bark", "Dog", "Rain", "Car"] + [f"Class_{n}" for n in range(196)]
        vocabulary.write_text("".join(f"{i},{name},/m/{i}\n" for i, name in enumerate(names)), encoding="utf-8")
        dataset_cfg["vocabulary_file"] = str(vocabulary)
    output = tmp_path / "runs"
    config = {"dataset": dataset_cfg,
              "model": {"name": "ssast", "checkpoint": str(checkpoint), "checkpoint_metadata": str(provenance)},
              "adaptation": "linearprob", "device": "cpu", "output": str(output), "seeds": [42],
              "budget": {"unit": "count", "values": [4, 8]},
              "training": {"epochs": 5, "batch_size": 16, "learning_rate": 0.01, "predict_batch_size": 7},
              "acquisition": {"methods": methods, "initial_random_count": 1, "feature_transform": "l2",
                              "delta": 0.9, "sigma": 0.5, "block_size": 5},
              **extra_config}
    run_dir = trainer_al.run_experiment(config)
    rows = [json.loads(line) for line in (run_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    real_write_scores(run_dir, rows)
    for metric in ("mAP", "micro_f1") if flags.get("multilabel") else ("mAP", "accuracy", "balanced_accuracy"):
        assert list(run_dir.glob(f"*-{metric}.png")), metric  # per-run plots use the registry metric list
    folds = {row["fold"] for row in rows}
    al_rows = [row for row in rows if row["method"] != "full_label_supervised_reference"]
    assert len(al_rows) == len(folds) * len(methods) * 2
    assert {row["actual_queries"] for row in al_rows} == {4, 8}
    for row in al_rows:
        assert 0.0 <= row["mAP"] <= 1.0
        if flags.get("multilabel"):
            assert {"micro_f1", "macro_f1"} <= set(row) and len(row["classes"]) == 200
        else:
            assert {"accuracy", "balanced_accuracy", "macro_f1"} <= set(row)
    if dataset == "urbansound8k":
        assert folds == {"fold1", "fold2"} and rows[0]["classes"] == list(URBANSOUND8K_CLASSES)
    if "validation" not in extra_config:
        assert all(row["validation_source"] is None and row["hp"] == "{}" for row in rows)
        assert any("val_mAP" in row for row in rows) == (dataset != "urbansound8k")  # official dev split only
    if dataset == "speech_commands_v2":
        assert folds == {"official"} and len(rows[0]["classes"]) == 35
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_json["metadata_schema_version"] == 2
    if "typiclust" in methods:  # recorded so official-TypiClust runs never share a run dir with old ones
        assert run_json["config"]["acquisition"]["typiclust_max_clusters"] == 500
    summary = summarize(output, tmp_path / "summary")
    assert (summary / "combined_scores.csv").is_file()
    assert list(summary.glob("summary_*_ssast_mAP.png"))
    return rows
