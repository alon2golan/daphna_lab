"""Download and unpack Google Speech Commands v0.02 for ``python -m audio_embeddings manifest``.

Deterministic routine (standard library only):
  1. download the official TensorFlow archive into ``downloads/``, resuming
     partial downloads, and verify its size and MD5 (the MD5 published by the
     storage server in its ``x-goog-hash`` header);
  2. extract it with the ``tarfile`` "data" safety filter into
     ``speech_commands_v0.02/`` (the archive has no top-level folder and carries
     its own README.md/LICENSE, so it gets its own subfolder);
  3. verify the 35 keyword folders, the utterance count, and that every entry of
     ``validation_list.txt`` / ``testing_list.txt`` exists;
  4. write ``.prepared.json`` recording the source, checksum and counts.

No audio or list file is modified. ``_background_noise_/`` is kept; the manifest
builder skips folders starting with ``_``. Re-running is a no-op once
``.prepared.json`` exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
ARCHIVE = "speech_commands_v0.02.tar.gz"
SIZE = 2428923189
MD5 = "6b74f3901214cb2c2934e98196829835"
DATA_DIR = "speech_commands_v0.02"
EXPECTED_CLASSES = 35
EXPECTED_UTTERANCES = 105829
CHUNK = 1 << 20


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK * 8), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, size: int, md5: str, retries: int = 20) -> None:
    """Download ``url`` to ``dest`` with HTTP range resume; verify size and MD5."""
    if dest.is_file() and dest.stat().st_size == size and _md5(dest) == md5:
        print(f"[ok] {dest.name} already downloaded and verified", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        headers = {"User-Agent": "dataset-prepare/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if have and response.status != 206:
                    have = 0  # server ignored the range request; restart cleanly
                mode = "ab" if have else "wb"
                next_report = have + (512 << 20)
                with part.open(mode) as stream:
                    for block in iter(lambda: response.read(CHUNK), b""):
                        stream.write(block)
                        have += len(block)
                        if have >= next_report:
                            print(f"  {dest.name}: {have / 2**30:.2f} / {size / 2**30:.2f} GiB", flush=True)
                            next_report += 512 << 20
        except OSError as error:
            wait = min(60, 5 * attempt)
            print(f"  {dest.name}: attempt {attempt} interrupted ({error}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: download incomplete after {retries} attempts")
    actual = _md5(part)
    if actual != md5:
        part.unlink()
        raise RuntimeError(f"{dest.name}: MD5 mismatch (expected {md5}, got {actual}); partial file removed")
    os.replace(part, dest)
    print(f"[ok] {dest.name} downloaded and verified (md5 {md5})", flush=True)


def _replace(source: Path, target: Path, attempts: int = 60) -> None:
    """``os.replace`` that waits out transient Windows locks (antivirus/indexer scanning new files)."""
    for attempt in range(1, attempts + 1):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            time.sleep(min(10, attempt))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="dataset folder (default: the folder containing this script)")
    parser.add_argument("--delete-archives", action="store_true",
                        help="remove downloads/ after a successful preparation")
    args = parser.parse_args()
    if not hasattr(tarfile, "data_filter"):
        sys.exit("Python with tarfile extraction filters is required (3.10.12+, 3.11.4+ or 3.12+)")
    root = args.root.expanduser().resolve()
    marker = root / ".prepared.json"
    if marker.is_file():
        print(f"[ok] already prepared: {marker}")
        return

    archive_path = root / "downloads" / ARCHIVE
    download(URL, archive_path, SIZE, MD5)

    data_root = root / DATA_DIR
    staging = root / (DATA_DIR + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    print(f"extracting {ARCHIVE} ...", flush=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(staging, filter="data")
    if data_root.exists():
        shutil.rmtree(data_root)
    _replace(staging, data_root)

    classes = sorted(p.name for p in data_root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    utterances = sorted(p.relative_to(data_root).as_posix() for c in classes for p in (data_root / c).glob("*.wav"))
    listed = {name: [line for line in (data_root / name).read_text(encoding="utf-8").splitlines() if line]
              for name in ("validation_list.txt", "testing_list.txt")}
    present = set(utterances)
    missing = [entry for entries in listed.values() for entry in entries if entry not in present]
    if len(classes) != EXPECTED_CLASSES or len(utterances) != EXPECTED_UTTERANCES or missing:
        raise RuntimeError(f"verification failed: {len(classes)} classes (expected {EXPECTED_CLASSES}), "
                           f"{len(utterances)} utterances (expected {EXPECTED_UTTERANCES}), "
                           f"{len(missing)} listed files missing, e.g. {missing[:5]}")

    validation, testing = (len(listed[n]) for n in ("validation_list.txt", "testing_list.txt"))
    marker.write_text(json.dumps({
        "dataset": "SpeechCommands", "version": "v0.02", "source": URL, "archive": ARCHIVE, "md5": MD5,
        "manifest_root": DATA_DIR, "classes": classes, "utterances": len(utterances),
        "splits": {"train": len(utterances) - validation - testing, "validation": validation, "test": testing},
        "modifications": "none (extracted into its own subfolder)",
    }, indent=2) + "\n", encoding="utf-8")
    if args.delete_archives:
        shutil.rmtree(root / "downloads")
    print(f"[ok] Speech Commands v2 ready at {data_root} ({len(utterances)} utterances, {len(classes)} classes)")


if __name__ == "__main__":
    main()
