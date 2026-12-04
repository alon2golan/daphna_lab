"""Build the normalized DCASE 2016 Task 1 metadata CSV from the release files.

The CSV is consumed by ``python -m audio_embeddings manifest``. The release's
four ``foldN_test.txt`` lists define the held-out fold for each recording.
"""
from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path, PurePosixPath


def _read_meta(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t", maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"{path}:{line_number}: expected audio path and scene separated by a tab")
        audio_path, scene = (field.strip() for field in fields)
        normalized = PurePosixPath(audio_path).as_posix()
        if PurePosixPath(normalized).is_absolute() or ".." in PurePosixPath(normalized).parts:
            raise ValueError(f"{path}:{line_number}: unsafe relative audio path {audio_path!r}")
        if not normalized.startswith("audio/") or not normalized.lower().endswith(".wav"):
            raise ValueError(f"{path}:{line_number}: expected an audio/<recording>.wav path")
        if not scene:
            raise ValueError(f"{path}:{line_number}: scene label is empty")
        if normalized in labels:
            raise ValueError(f"{path}:{line_number}: duplicate recording {normalized}")
        labels[normalized] = scene
    if not labels:
        raise ValueError(f"no recordings found in {path}")
    return labels


def _read_file_list(path: Path) -> set[str]:
    result: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        audio_path = PurePosixPath(fields[0]).as_posix()
        if PurePosixPath(audio_path).is_absolute() or ".." in PurePosixPath(audio_path).parts:
            raise ValueError(f"{path}:{line_number}: unsafe relative audio path {audio_path!r}")
        if audio_path in result:
            raise ValueError(f"{path}:{line_number}: duplicate recording {audio_path}")
        result.add(audio_path)
    return result


def build_metadata(dataset_root: Path, output: Path, *, check_audio: bool = False) -> int:
    dataset_root = dataset_root.expanduser().resolve()
    metadata_dir = dataset_root / "metadata"
    labels = _read_meta(metadata_dir / "meta.txt")
    setup_dir = metadata_dir / "evaluation_setup"

    rows: list[dict[str, str | int]] = []
    assigned: set[str] = set()
    for fold in range(1, 5):
        train = _read_file_list(setup_dir / f"fold{fold}_train.txt")
        test = _read_file_list(setup_dir / f"fold{fold}_test.txt")
        if train & test:
            raise ValueError(f"fold {fold}: train and test lists overlap")
        if train | test != set(labels):
            missing = sorted(set(labels) - (train | test))
            unknown = sorted((train | test) - set(labels))
            raise ValueError(f"fold {fold}: lists do not partition meta.txt; missing={missing[:5]}, unknown={unknown[:5]}")
        overlap = assigned & test
        if overlap:
            raise ValueError(f"recordings appear in multiple held-out folds: {sorted(overlap)[:5]}")
        assigned.update(test)
        for audio_path in sorted(test):
            full_path = dataset_root.joinpath(*PurePosixPath(audio_path).parts)
            if check_audio and not full_path.is_file():
                raise FileNotFoundError(f"audio file is missing: {full_path}")
            rows.append({
                "recording_id": PurePosixPath(audio_path).stem,
                "audio_path": audio_path,
                "scene": labels[audio_path],
                "fold": fold,
            })

    if assigned != set(labels):
        raise ValueError(f"held-out folds omit recordings: {sorted(set(labels) - assigned)[:5]}")

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("recording_id", "audio_path", "scene", "fold"))
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="DCASE-2016-1 directory containing metadata/ and audio/")
    parser.add_argument("--output", type=Path,
                        help="CSV output (defaults to metadata/dcase2016_task1.csv)")
    parser.add_argument("--check-audio", action="store_true",
                        help="also require every referenced WAV to be extracted under audio/")
    args = parser.parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    output = args.output or (dataset_root / "metadata" / "dcase2016_task1.csv")
    count = build_metadata(dataset_root, output, check_audio=args.check_audio)
    print(f"Wrote {count} DCASE 2016 Task 1 rows to {output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
