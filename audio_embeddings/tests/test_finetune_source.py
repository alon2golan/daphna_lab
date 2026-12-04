"""Part B: finetune-source overlap guard, provenance and the run-al guard."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch

from audio_embeddings import fine_tune
from audio_embeddings.data.overlap import check_target, values_digest
from audio_embeddings.data.registry import get_spec
from audio_embeddings.training import finetune_source as ft
from audio_embeddings.training.trainer_al import _validate_provenance


class _TinyAdapter:
    """Stands in for BeatsModel: 1-second windows, a linear 'encoder'."""
    name, sample_rate, window_seconds, device = "beats", 16000, 1.0, "cpu"

    def __init__(self, *_, **__):
        torch.manual_seed(0)
        self.model = torch.nn.Sequential(torch.nn.Linear(16000, 8))
        self.checkpoint_config = {"tiny": True}

    def encode_tensor(self, batch, encoder=None):
        return (encoder if encoder is not None else self.model)(batch)


def _soundfile_audio(path, sample_rate, channel_mode="mean"):
    data, _ = soundfile.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.mean(axis=1))


def _wav(path: Path, seed: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), np.random.default_rng(seed).normal(scale=0.1, size=16000).astype("float32"), 16000)
    return str(path)


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "create_model", _TinyAdapter)
    monkeypatch.setattr(fine_tune, "load_audio", _soundfile_audio)
    audio = tmp_path / "audio"
    names = ["Bark", "Rain"]
    source_rows = [{"sample_id": str(100 + i), "audio_path": _wav(audio / f"fsd{i}.wav", i), "dataset": "FSD50K",
                    "dataset_version": "1.0", "labels": [names[i % 2]], "split": "train" if i < 8 else "val",
                    "clip_id": str(100 + i)} for i in range(10)]
    source_rows.append({"sample_id": "999", "audio_path": _wav(audio / "eval.wav", 99), "dataset": "FSD50K",
                        "dataset_version": "1.0", "labels": ["Bark"], "split": "evaluation", "clip_id": "999"})
    source = _write(tmp_path / "fsd50k.jsonl", source_rows)
    vocabulary = tmp_path / "vocabulary.csv"
    vocabulary.write_text("".join(f"{i},{name},/m/{i}\n" for i, name in enumerate(names + [f"C{n}" for n in range(198)])),
                          encoding="utf-8")
    # ESC-50 target: clip 1-101 comes from Freesound 101 (a source clip); clip 1-7 is a byte copy of fsd5.wav
    copy = audio / "esc_copy.wav"
    shutil.copyfile(audio / "fsd5.wav", copy)
    target_rows = [
        {"sample_id": "1-101-A.wav", "audio_path": _wav(audio / "esc1.wav", 50), "dataset": "ESC-50", "dataset_version": "2",
         "labels": {"target": 0}, "split": "fold1", "fold": 1, "source_id": "101"},
        {"sample_id": "1-7-A.wav", "audio_path": str(copy), "dataset": "ESC-50", "dataset_version": "2",
         "labels": {"target": 1}, "split": "fold1", "fold": 1, "source_id": "777777"},
        {"sample_id": "2-5-A.wav", "audio_path": _wav(audio / "esc3.wav", 51), "dataset": "ESC-50", "dataset_version": "2",
         "labels": {"target": 1}, "split": "fold2", "fold": 2, "source_id": "555555"}]
    target = _write(tmp_path / "esc50.jsonl", target_rows)
    checkpoint = tmp_path / "base.pt"
    checkpoint.write_bytes(b"base")
    metadata = tmp_path / "base.provenance.json"
    metadata.write_text(json.dumps({"source": "BEATs", "pretraining_data": "AudioSet (unlabeled)", "license": "MIT",
                                    "evaluation_audio_excluded": True, "supervised_finetuning": False}),
                        encoding="utf-8")
    config = {"model": {"name": "beats", "checkpoint": str(checkpoint), "checkpoint_metadata": str(metadata)},
              "sources": [{"dataset": "fsd50k", "manifest": str(source), "splits": ["train", "val"],
                           "vocabulary_file": str(vocabulary)}],
              "exclude_targets": [str(target)], "overlap_policy": "exclude",
              "training": {"epochs": 1, "batch_size": 4, "learning_rate": 1e-3}, "device": "cpu",
              "output": str(tmp_path / "checkpoints")}
    return {"config": config, "target": target, "target_rows": target_rows, "tmp": tmp_path}


def test_exclude_removes_shared_id_and_identical_audio(setup):
    output = ft.finetune_source(setup["config"])
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["supervised_finetuning"] is True and provenance["evaluation_audio_excluded"] is True
    assert provenance["excluded_overlap"] == {"esc50.jsonl": {"source_ids": 1, "audio_hashes": 1}}
    (dataset,) = provenance["finetune_datasets"]
    assert dataset["dataset"] == "fsd50k" and dataset["samples_used"] == 8 and dataset["splits"] == ["train", "val"]
    ids = json.loads((output / "finetune_ids.json").read_text(encoding="utf-8"))
    assert "freesound:101" not in ids["source_ids"] and "freesound:105" not in ids["source_ids"]
    assert "freesound:999" not in ids["source_ids"]  # evaluation split never used
    assert values_digest(ids["source_ids"]) == provenance["source_id_sha256"]
    saved = torch.load(output / "beats_finetuned.pt", weights_only=False)
    assert set(saved) == {"cfg", "model"} and saved["cfg"] == {"tiny": True}


def test_fail_policy_and_evaluation_split(setup):
    with pytest.raises(ValueError, match="overlap_policy is fail"):
        ft.finetune_source({**setup["config"], "overlap_policy": "fail"})
    bad = dict(setup["config"])
    bad["sources"] = [dict(bad["sources"][0], splits=["train", "evaluation"])]
    with pytest.raises(ValueError, match="evaluation split"):
        ft.finetune_source(bad)


def test_run_al_guard(setup):
    output = ft.finetune_source(setup["config"])
    metadata = output / "provenance.json"
    provenance = json.loads(metadata.read_text(encoding="utf-8"))
    assert _validate_provenance({"checkpoint_metadata": str(metadata)})["supervised_finetuning"] is True
    esc = get_spec("esc50")
    clean = [row for row in setup["target_rows"] if row["sample_id"] == "2-5-A.wav"]
    clean_manifest = _write(setup["tmp"] / "clean.jsonl", clean)
    report = check_target(provenance, metadata, clean_manifest, clean, esc)
    assert report["overlap"] == 0 and report["finetune_datasets"][0]["dataset"] == "fsd50k"
    # A target holding a source recording is refused, even though it was never in exclude_targets.
    leaked = clean + [{"sample_id": "3-102-A.wav", "audio_path": None, "dataset": "ESC-50", "dataset_version": "2",
                       "labels": {"target": 0}, "split": "fold3", "fold": 3, "source_id": "102"}]
    leaked_manifest = _write(setup["tmp"] / "leaked.jsonl", leaked)
    with pytest.raises(ValueError, match="overlaps the checkpoint"):
        check_target(provenance, metadata, leaked_manifest, leaked, esc)
    with pytest.raises(ValueError, match="same dataset"):
        check_target(provenance, metadata, clean_manifest, clean, get_spec("fsd50k"))
    ids_path = output / "finetune_ids.json"
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    ids["source_ids"].remove("freesound:102")
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    with pytest.raises(ValueError, match="digests"):
        check_target(provenance, metadata, leaked_manifest, leaked, esc)


def test_supervised_checkpoint_without_finetune_datasets_is_refused(tmp_path):
    metadata = tmp_path / "p.json"
    metadata.write_text(json.dumps({"source": "x", "pretraining_data": "x", "license": "x",
                                    "evaluation_audio_excluded": True, "supervised_finetuning": True}),
                        encoding="utf-8")
    with pytest.raises(ValueError, match="finetune_datasets"):
        _validate_provenance({"checkpoint_metadata": str(metadata)})


def test_freesound_namespace_is_shared():
    assert get_spec("esc50").source_key({"sample_id": "a", "source_id": "100032"}) == "freesound:100032"
    assert get_spec("urbansound8k").source_key({"sample_id": "b", "source_id": 100032}) == "freesound:100032"
    assert get_spec("fsd50k").source_key({"sample_id": "c", "clip_id": "100032.0"}) == "freesound:100032"
    assert get_spec("as20k").source_key({"sample_id": "d", "source_video_id": "abc"}) == "youtube:abc"
    assert get_spec("dcase2016_1").source_key({"sample_id": "e", "recording_id": "a001_0_30"}) == "tut2016:a001"
