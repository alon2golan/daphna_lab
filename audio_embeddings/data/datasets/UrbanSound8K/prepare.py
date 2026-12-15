"""Download and unpack UrbanSound8K v1.0.0 for ``python -m audio_embeddings manifest``.

Deterministic routine (standard library only):
  1. download the official Zenodo archive (record 1203745) into ``downloads/``,
     resuming partial downloads, and verify its size and MD5;
  2. extract it with the ``tarfile`` "data" safety filter, stripping the
     archive's top-level ``UrbanSound8K/`` folder so that ``audio/foldN/`` and
     ``metadata/UrbanSound8K.csv`` sit directly under the dataset root;
  3. verify that every row of ``metadata/UrbanSound8K.csv`` has its WAV file;
  4. write ``.prepared.json`` recording the source, checksum and counts.

Steps 1-2 are skipped when ``metadata/UrbanSound8K.csv`` already lists all 8,732 clips
and every WAV is present (e.g. the dataset was copied from another machine), and the
download is skipped when ``downloads/`` already holds the verified archive.
No audio or metadata is modified. Re-running is a no-op once ``.prepared.json`` exists.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://zenodo.org/api/records/1203745/files/UrbanSound8K.tar.gz/content"
ARCHIVE = "UrbanSound8K.tar.gz"
SIZE = 6023741708
MD5 = "9aa69802bbf37fb986f71ec1483a196e"
PREFIX = "UrbanSound8K/"
EXPECTED_CLIPS = 8732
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


def _members(archive: tarfile.TarFile):
    for member in archive:
        if not member.name.startswith(PREFIX) or member.name == PREFIX:
            continue
        member.name = member.name[len(PREFIX):]
        yield member


def verify(root: Path) -> list[dict]:
    """Return the metadata rows if every clip it lists is on disk; raise otherwise."""
    metadata = root / "metadata" / "UrbanSound8K.csv"
    if not metadata.is_file():
        raise RuntimeError(f"verification failed: {metadata} not found")
    with metadata.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    missing = [r["slice_file_name"] for r in rows
               if not (root / "audio" / f"fold{r['fold']}" / r["slice_file_name"]).is_file()]
    if len(rows) != EXPECTED_CLIPS or missing:
        raise RuntimeError(f"verification failed: {len(rows)} rows (expected {EXPECTED_CLIPS}), "
                           f"{len(missing)} missing files, e.g. {missing[:5]}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="dataset root (default: the folder containing this script)")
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

    try:
        rows = verify(root)
        prepared_from = "existing extracted files"
        print(f"[ok] all {len(rows)} clips already present; skipping download and extraction", flush=True)
    except RuntimeError as reason:
        print(f"[..] {reason}; preparing from the archive", flush=True)
        archive_path = root / "downloads" / ARCHIVE
        download(URL, archive_path, SIZE, MD5)

        staging = root / ".extract_tmp"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        print(f"extracting {ARCHIVE} ...", flush=True)
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(staging, members=_members(archive), filter="data")
        for child in sorted(staging.iterdir()):
            target = root / child.name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            _replace(child, target)
        staging.rmdir()
        rows = verify(root)
        prepared_from = "archive"

    marker.write_text(json.dumps({
        "dataset": "UrbanSound8K", "version": "1.0.0", "source": URL, "archive": ARCHIVE,
        "md5": MD5, "prepared_from": prepared_from, "clips": len(rows), "folds": sorted({int(r["fold"]) for r in rows}),
        "modifications": "none (top-level UrbanSound8K/ folder stripped on extraction)",
    }, indent=2) + "\n", encoding="utf-8")
    if args.delete_archives and (root / "downloads").exists():
        shutil.rmtree(root / "downloads")
    print(f"[ok] UrbanSound8K ready at {root} ({len(rows)} clips)")


if __name__ == "__main__":
    main()
