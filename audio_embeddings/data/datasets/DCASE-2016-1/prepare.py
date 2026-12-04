"""Download and unpack DCASE 2016 Task 1 (TUT Acoustic Scenes 2016, development) for the manifest.

Deterministic routine (standard library only):
  1. download the 11 official Zenodo files (record 45739, dataset version 1.1)
     into ``downloads/``, resuming partial downloads, and verify each file's
     size and MD5;
  2. extract them with ``zipfile`` (CRC-32 checked on every member), stripping
     the release's top-level ``TUT-acoustic-scenes-2016-development/`` folder:
       audio zips          -> ``audio/<recording>.wav``
       meta and error zips -> ``metadata/`` (meta.txt, error.txt, evaluation_setup/)
       doc zip             -> ``doc/`` (README.md, README.html, EULA.pdf)
  3. verify the 1,170 recordings listed in ``metadata/meta.txt`` (15 scenes x 78),
     that each one has its WAV, and that every WAV is 44.1 kHz 24-bit stereo with
     1,323,001 frames (30 s plus one sample, as released);
  4. write ``metadata/dcase2016_task1.csv`` (recording_id,audio_path,scene,fold)
     with ``prepare_dcase2016_task1_metadata.py``. The manifest builder needs this
     file as ``--metadata``. ``fold`` is the official fold where the recording is
     held out;
  5. write ``.prepared.json`` recording sources, checksums and counts.

No audio or release metadata is modified. Files in ``metadata/`` that are not part
of the release are left alone. Re-running skips finished steps and does nothing
once ``.prepared.json`` exists.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import time
import wave
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

RECORD = "https://zenodo.org/api/records/45739/files/{}/content"
STEM = "TUT-acoustic-scenes-2016-development"
# name -> (size in bytes, md5), as published by Zenodo for record 45739.
FILES = {
    f"{STEM}.doc.zip": (69671, "f94ad46eb36325d9fbce5d60f7fc9926"),
    f"{STEM}.meta.zip": (28815, "779b33da2ebbf8bde494b3c981827251"),
    f"{STEM}.error.zip": (1283, "a0d3e0d81b0a36ece87d0f3a9124a386"),
    f"{STEM}.audio.1.zip": (1070981236, "e39546e65f2e72517b6335aaf0c8323d"),
    f"{STEM}.audio.2.zip": (1067186166, "d36cf3253e2c041f68e937a3fe804807"),
    f"{STEM}.audio.3.zip": (1073644405, "0393a9620ab882b1c26d884eccdcffdd"),
    f"{STEM}.audio.4.zip": (1072111347, "fb3e4e0cd7ea82120ec07031dee558ce"),
    f"{STEM}.audio.5.zip": (1069681513, "a19cf600b33c8f88f6ad607bafd74057"),
    f"{STEM}.audio.6.zip": (1072890150, "591aad3219d1155342572cc1f6af5680"),
    f"{STEM}.audio.7.zip": (1069265197, "9e6c1897789e6bce13ac69c6caedb7ab"),
    f"{STEM}.audio.8.zip": (528461098, "c4718354f48fcc9dfc7305f6cd8325c8"),
}
PREFIX = f"{STEM}/"
EXPECTED_RECORDINGS = 1170
EXPECTED_SCENES = 15
PER_SCENE = 78
SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH = 44100, 2, 3
FRAMES = 30 * SAMPLE_RATE + 1  # every release WAV is 30 s plus one sample (1,323,001 frames)
CHUNK = 1 << 20


# --------------------------------------------------------------------------- download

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
                next_report = have + (256 << 20)
                with part.open(mode) as stream:
                    for block in iter(lambda: response.read(CHUNK), b""):
                        stream.write(block)
                        have += len(block)
                        if have >= next_report:
                            print(f"  {dest.name}: {have / 2**30:.2f} / {size / 2**30:.2f} GiB", flush=True)
                            next_report += 256 << 20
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
    _replace(part, dest)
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


# --------------------------------------------------------------------------- extraction

def _destination(archive_name: str, member: str) -> PurePosixPath | None:
    """Map a release member to its path under the dataset root (``None`` for folders)."""
    if not member.startswith(PREFIX):
        raise ValueError(f"{archive_name}: member {member!r} is outside {PREFIX}")
    relative = PurePosixPath(member[len(PREFIX):])
    if member.endswith("/") or not relative.parts:
        return None
    if relative.is_absolute() or ".." in relative.parts or ":" in member:
        raise ValueError(f"{archive_name}: unsafe member name {member!r}")
    kind = archive_name[len(STEM) + 1:].split(".")[0]  # audio / meta / error / doc
    if kind == "audio":
        if len(relative.parts) != 2 or relative.parts[0] != "audio" or relative.suffix != ".wav":
            raise ValueError(f"{archive_name}: unexpected audio member {member!r}")
        return relative
    return PurePosixPath("doc" if kind == "doc" else "metadata") / relative


def extract(root: Path, archive_path: Path) -> int:
    """Extract one release zip; members already present with the right size are skipped."""
    written = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            relative = _destination(archive_path.name, info.filename)
            if relative is None:
                continue
            target = root.joinpath(*relative.parts)
            if target.is_file() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            with archive.open(info) as source, temporary.open("wb") as stream:
                shutil.copyfileobj(source, stream, CHUNK)  # zipfile raises on CRC mismatch
            _replace(temporary, target)
            written += 1
    print(f"[ok] {archive_path.name}: {written} files extracted", flush=True)
    return written


# --------------------------------------------------------------------------- verification

def _load_metadata_builder():
    # ``python -I`` keeps the script's folder off sys.path, so load the sibling module by path.
    path = Path(__file__).resolve().with_name("prepare_dcase2016_task1_metadata.py")
    spec = importlib.util.spec_from_file_location("prepare_dcase2016_task1_metadata", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_audio(root: Path, labels: dict[str, str]) -> None:
    scenes = Counter(labels.values())
    if len(labels) != EXPECTED_RECORDINGS or len(scenes) != EXPECTED_SCENES or set(scenes.values()) != {PER_SCENE}:
        raise RuntimeError(f"meta.txt: {len(labels)} recordings in {len(scenes)} scenes, expected "
                           f"{EXPECTED_RECORDINGS} in {EXPECTED_SCENES} scenes of {PER_SCENE}: {dict(scenes)}")
    on_disk = {f"audio/{p.name}" for p in (root / "audio").glob("*.wav")}
    missing, unexpected = sorted(set(labels) - on_disk), sorted(on_disk - set(labels))
    if missing or unexpected:
        raise RuntimeError(f"audio/: {len(missing)} missing WAVs, e.g. {missing[:5]}; "
                           f"{len(unexpected)} WAVs not in meta.txt, e.g. {unexpected[:5]}")
    bad = []
    for relative in sorted(labels):
        with wave.open(str(root / relative), "rb") as stream:
            params = (stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getnframes())
        if params != (SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH, FRAMES):
            bad.append((relative, params))
    if bad:
        raise RuntimeError(f"{len(bad)} WAVs differ from (rate, channels, bytes/sample, frames) = "
                           f"{(SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH, FRAMES)}, e.g. {bad[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="dataset root (default: the folder containing this script)")
    parser.add_argument("--workers", type=int, default=2, help="parallel downloads (default: 2)")
    parser.add_argument("--delete-archives", action="store_true",
                        help="remove downloads/ after a successful preparation")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    marker = root / ".prepared.json"
    if marker.is_file():
        print(f"[ok] already prepared: {marker}")
        return
    downloads = root / "downloads"

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        jobs = [pool.submit(download, RECORD.format(name), downloads / name, size, md5)
                for name, (size, md5) in FILES.items()]
        for job in jobs:
            job.result()

    for name in FILES:
        extract(root, downloads / name)

    builder = _load_metadata_builder()
    labels = builder._read_meta(root / "metadata" / "meta.txt")
    verify_audio(root, labels)
    csv_path = root / "metadata" / "dcase2016_task1.csv"
    rows = builder.build_metadata(root, csv_path, check_audio=True)
    print(f"[ok] wrote {csv_path.relative_to(root).as_posix()} ({rows} rows)", flush=True)

    errors = [line for line in (root / "metadata" / "error.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    marker.write_text(json.dumps({
        "dataset": "TUT Acoustic Scenes 2016, Development (DCASE 2016 Task 1)", "version": "1.1",
        "source": "https://zenodo.org/records/45739",
        "files": {name: md5 for name, (_, md5) in FILES.items()},
        "recordings": len(labels), "scenes": sorted(set(labels.values())), "folds": [1, 2, 3, 4],
        "manifest_metadata": "metadata/dcase2016_task1.csv",
        "annotated_audio_errors": {"segments": len(errors),
                                   "recordings": len({line.split()[0] for line in errors})},
        "modifications": "none (top-level folder stripped; metadata/doc files placed in metadata/ and doc/)",
    }, indent=2) + "\n", encoding="utf-8")
    if args.delete_archives:
        shutil.rmtree(downloads)
    print(f"[ok] DCASE 2016 Task 1 ready at {root} ({len(labels)} recordings)")


if __name__ == "__main__":
    main()
