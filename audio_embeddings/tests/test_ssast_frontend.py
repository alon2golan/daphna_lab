"""SSAST frontend settings: defaults stay the original 10.24 s / 1024-frame setup."""
from pathlib import Path

import pytest
import torch
import torchaudio

from audio_embeddings.cli import _preprocessing_from_config
from audio_embeddings.extraction.slurm import build_extraction_array
from audio_embeddings.models.adapters import SsastModel, ssast_frontend


def _frontend_only(preprocessing):
    """An SsastModel with the frontend state but no checkpoint or encoder."""
    model = object.__new__(SsastModel)
    frontend = ssast_frontend(preprocessing)
    model.torch, model.torchaudio, model.device = torch, torchaudio, "cpu"
    model.input_frames = frontend["input_frames"]
    model.norm_mean, model.norm_std = frontend["norm_mean"], frontend["norm_std"]
    model.remove_dc = frontend["remove_dc"]
    return model


def test_defaults_are_original_setup():
    assert ssast_frontend(None) == {"window_seconds": 10.24, "input_frames": 1024, "patch_tstride": 2,
                                    "norm_mean": -4.2677393, "norm_std": 4.5689974, "remove_dc": False}
    assert ssast_frontend({"window_seconds": 10.24, "channel_mode": "mean"})["input_frames"] == 1024


def test_speech_commands_recipe():
    frontend = ssast_frontend({"window_seconds": 1.0, "input_frames": 128, "patch_tstride": 1,
                               "norm_mean": -6.845978, "norm_std": 5.5654526, "remove_dc": True})
    assert frontend["input_frames"] == 128 and frontend["patch_tstride"] == 1 and frontend["remove_dc"]
    assert ssast_frontend({"window_seconds": 1.28})["input_frames"] == 128


@pytest.mark.parametrize("bad", [{"patch_tstride": 3}, {"input_frames": 1}, {"norm_std": 0},
                                 {"window_seconds": 0}])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        ssast_frontend(bad)


def test_featurize_pads_after_fbank_and_normalizes():
    model = _frontend_only({"window_seconds": 1.0, "input_frames": 128, "norm_mean": -6.845978,
                            "norm_std": 5.5654526, "remove_dc": True})
    wave = torch.randn(16000, generator=torch.Generator().manual_seed(0)) * 0.1 + 0.5
    features = model.featurize([wave])
    assert features.shape == (1, 128, 128)
    # 1 s gives 98 Kaldi frames; the rest is fbank zero padding, normalized as in the paper.
    padded = (0 - -6.845978) / (5.5654526 * 2)
    assert torch.allclose(features[0, 98:], torch.full((30, 128), padded))
    # DC removal: a constant offset does not change the features.
    assert torch.allclose(model.featurize([wave - 0.5]), features, atol=1e-3)


def test_featurize_default_truncates_to_1024():
    model = _frontend_only(None)
    features = model.featurize([torch.randn(int(16000 * 10.24))])
    assert features.shape == (1, 1024, 128)


def test_preprocessing_config_reads_run_yaml(tmp_path):
    (tmp_path / "base.yaml").write_text("preprocessing:\n  window_seconds: 1.0\n  input_frames: 128\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text("base_config: base.yaml\npreprocessing:\n  patch_tstride: 1\n", encoding="utf-8")
    assert _preprocessing_from_config(tmp_path / "child.yaml") == {"window_seconds": 1.0, "input_frames": 128,
                                                                   "patch_tstride": 1}
    assert _preprocessing_from_config(None) is None


def test_extract_array_forwards_preprocessing_config(tmp_path):
    index = tmp_path / "index.json"
    index.write_text('{"archives": [{"archive_id": "a0"}]}', encoding="utf-8")
    config = tmp_path / "run.yaml"
    config.write_text("preprocessing: {}\n", encoding="utf-8")
    _, script = build_extraction_array(tmp_path / "m.jsonl", index, "ssast", tmp_path / "c.pth",
                                       tmp_path / "out", tmp_path / "jobs", preprocessing_config=config)
    assert f"--preprocessing-config {Path(config).resolve()}" in script.replace("'", "")


def test_patch_layout_frontend():
    from audio_embeddings.models.adapters import ssast_frontend as frontend_of
    patch = frontend_of(None, layout="patch")
    assert (patch["patch_layout"], patch["patch_fstride"], patch["patch_tstride"]) == ("patch", 10, 10)
    assert frontend_of({"patch_layout": "patch", "patch_tstride": 16})["patch_tstride"] == 16
    # An explicit layout in the config wins over the detected one; frame settings stay unchanged.
    assert "patch_layout" not in frontend_of({"patch_layout": "frame"}, layout="patch")
    for bad in ({"patch_layout": "patch", "patch_tstride": 17}, {"patch_layout": "voxel"}, {"patch_fstride": 10}):
        with pytest.raises(ValueError):
            frontend_of(bad)


def test_checkpoint_layout_detection(tmp_path):
    from audio_embeddings.models.adapters import _load_ssast_checkpoint
    for shape, layout in (((768, 1, 128, 2), "frame"), ((768, 1, 16, 16), "patch")):
        path = tmp_path / f"{layout}.pth"
        torch.save({"module.v.patch_embed.proj.weight": torch.zeros(shape)}, path)
        assert _load_ssast_checkpoint(path, torch)[1] == layout
    html = tmp_path / "download.pth"
    html.write_bytes(b"<!DOCTYPE html><html>Dropbox</html>")
    with pytest.raises(ValueError, match="download failed"):
        _load_ssast_checkpoint(html, torch)
