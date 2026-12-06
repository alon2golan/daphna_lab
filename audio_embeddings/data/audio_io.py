"""Audio loading, channel handling, resampling, slicing, and windows."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio


def _read_waveform(path: str) -> tuple[torch.Tensor, int]:
    """Decode to a (channels, samples) float tensor and its sample rate.

    torchaudio is the decoder, so every file it can read decodes exactly as before.
    soundfile (libsndfile) is only a fallback for files torchaudio fails to decode:
    torchaudio >= 2.9 goes through TorchCodec/FFmpeg, which raises "Invalid data found
    when processing input" on some valid WAVs, e.g. UrbanSound8K's 24-bit
    WAVE_FORMAT_EXTENSIBLE files. If soundfile cannot read the file either, the original
    torchaudio error is raised.
    """
    try:
        return torchaudio.load(path)
    except RuntimeError as torchaudio_error:
        try:
            import soundfile
            data, source_rate = soundfile.read(path, dtype="float32", always_2d=True)
        except Exception:
            raise torchaudio_error
    return torch.from_numpy(data.T.copy()), int(source_rate)


def load_audio(path: str | Path, sample_rate: int = 16000, channel_mode: str = "mean") -> torch.Tensor:
    waveform, source_rate = _read_waveform(str(path))
    waveform = waveform.to(dtype=torch.float32)
    if channel_mode == "mean":
        waveform = waveform.mean(dim=0, keepdim=True)
    elif channel_mode == "first":
        waveform = waveform[:1]
    else:
        raise ValueError("channel_mode must be 'mean' or 'first'")
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform.squeeze(0)


def slice_audio(waveform: torch.Tensor, sample_rate: int, start_seconds: float, end_seconds: float) -> torch.Tensor:
    start = max(0, int(round(start_seconds * sample_rate)))
    end = max(start, int(round(end_seconds * sample_rate)))
    return waveform[start:end]


def window_audio(waveform: torch.Tensor, sample_rate: int, seconds: float = 10,
                 pad_mode: str = "constant") -> list[torch.Tensor]:
    if waveform.numel() == 0:
        raise ValueError("audio must be nonempty")
    if sample_rate <= 0 or seconds <= 0:
        raise ValueError("sample_rate and seconds must be positive")
    if pad_mode not in {"constant", "edge", "reflect"}:
        raise ValueError("pad_mode must be constant, edge, or reflect")
    size = int(round(sample_rate * seconds))
    result = []
    for start in range(0, len(waveform), size):
        chunk = waveform[start:start + size]
        if len(chunk) < size:
            actual_mode = "constant" if pad_mode == "reflect" and len(chunk) < 2 else pad_mode
            chunk = F.pad(chunk, (0, size - len(chunk)), mode=actual_mode)
        result.append(chunk)
    return result
