"""Manifest-backed dataset access preserving global record indices."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from .audio_io import load_audio, slice_audio, window_audio


@dataclass(frozen=True)
class AudioItem:
    global_id: int
    windows: tuple[torch.Tensor, ...]


class AudioDataset:
    def __init__(self, records: list[dict], indices: Iterable[int], *, sample_rate: int = 16000,
                 window_seconds: float = 10, channel_mode: str = "mean", pad_mode: str = "constant"):
        self._records = records
        self.indices = tuple(int(i) for i in indices)
        self.sample_rate = int(sample_rate)
        self.window_seconds = float(window_seconds)
        self.channel_mode = channel_mode
        self.pad_mode = pad_mode
        if len(set(self.indices)) != len(self.indices) or any(i < 0 or i >= len(records) for i in self.indices):
            raise ValueError("indices must be unique valid global manifest indices")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position: int) -> AudioItem:
        global_id = self.indices[position]
        record = self._records[global_id]
        path = record.get("audio_path")
        if not path:
            raise ValueError(f"manifest record {global_id} has no audio_path")
        waveform = load_audio(Path(path), self.sample_rate, self.channel_mode)
        if record.get("start_seconds") is not None or record.get("end_seconds") is not None:
            start = float(record.get("start_seconds", 0))
            end = float(record.get("end_seconds", len(waveform) / self.sample_rate))
            waveform = slice_audio(waveform, self.sample_rate, start, end)
        windows = window_audio(waveform, self.sample_rate, self.window_seconds, self.pad_mode)
        return AudioItem(global_id, tuple(windows))


class AudioDataLoader:
    """Creates split-specific datasets and batches without relabeling global IDs."""

    def __init__(self, records: list[dict], *, sample_rate: int = 16000,
                 window_seconds: float = 10, channel_mode: str = "mean", pad_mode: str = "constant"):
        self._records = records
        self.options = dict(sample_rate=sample_rate, window_seconds=window_seconds,
                            channel_mode=channel_mode, pad_mode=pad_mode)

    def dataset(self, indices: Iterable[int]) -> AudioDataset:
        return AudioDataset(self._records, indices, **self.options)

    def batches(self, indices: Iterable[int], batch_size: int = 16):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        dataset = self.dataset(tuple(indices))
        for start in range(0, len(dataset), batch_size):
            yield [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
