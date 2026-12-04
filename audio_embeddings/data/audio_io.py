"""Audio loading, channel handling, resampling, slicing, and windows."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio


def load_audio(path: str | Path, sample_rate: int = 16000, channel_mode: str = "mean") -> torch.Tensor:
    waveform, source_rate = torchaudio.load(str(path))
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
