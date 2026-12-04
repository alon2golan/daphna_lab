"""Package audio into checksummed, independently extractable archives."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
from typing import Any, Iterable

from .manifest import manifest_digest, read_manifest


INDEX_SCHEMA_VERSION = 1
DEFAULT_ARCHIVE_BATCH_SIZE = 500


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_member(member: str) -> str:
    path = PurePosixPath(member)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"unsafe archive member path: {member!r}")
    return path.as_posix()


def _zstandard():
    try:
        import zstandard
    except ImportError as exc:
        raise RuntimeError("compact audio archives require zstandard; install audio_embeddings/requirements.txt") from exc
    return zstandard


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _archive_stream(path: Path, entries: list[dict[str, Any]]) -> None:
    zstandard = _zstandard()
    temp_path = path.with_name(f".{path.name}.tmp")
    metadata = {"schema_version": INDEX_SCHEMA_VERSION,
                "archive_id": path.stem.removesuffix(".tar"),
                "members": [{key: entry[key] for key in ("sample_id", "member", "sha256", "size_bytes")}
                            for entry in entries]}
    try:
        with temp_path.open("wb") as raw:
            compressor = zstandard.ZstdCompressor(level=6)
            with compressor.stream_writer(raw, closefd=False) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|") as archive:
                    meta_bytes = json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    info = tarfile.TarInfo("_audio_batch.json")
                    info.size = len(meta_bytes)
                    info.mtime = 0
                    archive.addfile(info, io.BytesIO(meta_bytes))
                    for entry in entries:
                        member = _safe_member(entry["member"])
                        info = archive.gettarinfo(str(entry["source_path"]), arcname=member)
                        info.mtime = 0
                        with Path(entry["source_path"]).open("rb") as source:
                            archive.addfile(info, source)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def pack_audio_batches(manifest_path: Path, output_dir: Path, batch_size: int = DEFAULT_ARCHIVE_BATCH_SIZE,
                       max_uncompressed_bytes: int | None = None) -> Path:
    """Stream source files into `.tar.zst` batches and return the index path."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if max_uncompressed_bytes is not None and max_uncompressed_bytes < 1:
        raise ValueError("max_uncompressed_bytes must be positive")
    manifest_path = Path(manifest_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "audio_index.json"
    if index_path.exists():
        raise FileExistsError(f"audio index already exists: {index_path}")
    records = read_manifest(manifest_path)
    archives: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    current: list[dict[str, Any]] = []
    current_bytes = 0

    def flush() -> None:
        nonlocal current, current_bytes
        if not current:
            return
        archive_id = f"batch-{len(archives):06d}"
        archive_path = output_dir / f"{archive_id}.tar.zst"
        for entry in current:
            entry["member"] = f"audio/{entry['member_token']}{entry['suffix']}"
        _archive_stream(archive_path, current)
        archives.append({"archive_id": archive_id, "path": archive_path.name,
                         "sample_ids": [entry["sample_id"] for entry in current],
                         "sample_count": len(current), "uncompressed_bytes": current_bytes,
                         "sha256": _sha256_file(archive_path),
                         "members": [{key: entry[key] for key in ("sample_id", "member", "sha256", "size_bytes")}
                                     for entry in current]})
        current = []
        current_bytes = 0

    for row in records:
        sample_id = str(row["sample_id"])
        if not row.get("audio_path"):
            failures.append({"sample_id": sample_id, "error": "audio_path is null"})
            continue
        source_path = Path(row["audio_path"]).expanduser()
        if not source_path.is_absolute():
            source_path = Path.cwd() / source_path
        source_path = source_path.resolve()
        if not source_path.is_file():
            failures.append({"sample_id": sample_id, "error": f"audio file does not exist: {source_path}"})
            continue
        size = source_path.stat().st_size
        if current and (len(current) >= batch_size or
                        (max_uncompressed_bytes is not None and current_bytes + size > max_uncompressed_bytes)):
            flush()
        token = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
        current.append({"sample_id": sample_id, "source_path": source_path,
                        "member_token": token, "suffix": source_path.suffix.lower(),
                        "sha256": _sha256_file(source_path), "size_bytes": size})
        current_bytes += size
        if len(current) >= batch_size or (max_uncompressed_bytes is not None and current_bytes >= max_uncompressed_bytes):
            flush()
    flush()
    packaged_ids = {sample_id for archive in archives for sample_id in archive["sample_ids"]}
    failed_ids = {item["sample_id"] for item in failures}
    expected = {str(row["sample_id"]) for row in records}
    if packaged_ids & failed_ids or packaged_ids | failed_ids != expected:
        raise RuntimeError("audio packaging did not account for every manifest sample exactly once")
    index = {"schema_version": INDEX_SCHEMA_VERSION, "manifest": str(manifest_path),
             "manifest_sha256": manifest_digest(manifest_path), "archives": archives,
             "packaging_failures": failures}
    _atomic_json(index_path, index)
    return index_path


def _index(index_path: Path) -> dict[str, Any]:
    value = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if value.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ValueError(f"unsupported audio index schema: {value.get('schema_version')}")
    return value


def extract_audio_batch(index_path: Path, archive_id: str, destination: Path) -> list[dict[str, str]]:
    """Validate and expand one indexed archive under ``destination``."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", archive_id):
        raise ValueError(f"invalid archive ID: {archive_id!r}")
    index_path = Path(index_path).expanduser().resolve()
    index = _index(index_path)
    archive_entry = next((item for item in index["archives"] if item["archive_id"] == archive_id), None)
    if archive_entry is None:
        raise KeyError(f"archive {archive_id!r} is not listed in {index_path}")
    archive_path = (index_path.parent / archive_entry["path"]).resolve()
    if index_path.parent not in archive_path.parents:
        raise ValueError("audio archive path escapes index directory")
    if not archive_path.is_file():
        raise FileNotFoundError(f"audio archive is missing: {archive_path}")
    if _sha256_file(archive_path) != archive_entry["sha256"]:
        raise ValueError(f"audio archive checksum mismatch: {archive_id}")
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    zstandard = _zstandard()
    expected = {}
    sample_ids = set()
    for entry in archive_entry["members"]:
        member = _safe_member(entry["member"])
        sample_id = str(entry["sample_id"])
        if member in expected or sample_id in sample_ids:
            raise ValueError(f"duplicate audio member or sample ID in index for {archive_id}")
        expected[member] = entry
        sample_ids.add(sample_id)
    expanded: list[dict[str, str]] = []
    created_paths: list[str] = []
    seen: set[str] = set()
    saw_metadata = False
    try:
        with archive_path.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as decoded:
            with tarfile.open(fileobj=decoded, mode="r|") as archive:
                for item in archive:
                    member = _safe_member(item.name)
                    if member == "_audio_batch.json":
                        if saw_metadata or not item.isfile():
                            raise ValueError("archive metadata is duplicated or invalid")
                        source = archive.extractfile(item)
                        if source is None:
                            raise ValueError("cannot read archive metadata")
                        with source:
                            embedded = json.loads(source.read().decode("utf-8"))
                        expected_metadata = {"schema_version": INDEX_SCHEMA_VERSION,
                                             "archive_id": archive_id,
                                             "members": [{key: entry[key] for key in ("sample_id", "member", "sha256", "size_bytes")}
                                                         for entry in archive_entry["members"]]}
                        if embedded != expected_metadata:
                            raise ValueError("archive metadata does not match the audio index")
                        saw_metadata = True
                        continue
                    if member not in expected or member in seen or not item.isfile():
                        raise ValueError(f"unexpected or invalid member in archive: {member}")
                    seen.add(member)
                    target = (destination / Path(*PurePosixPath(member).parts)).resolve()
                    if destination not in target.parents:
                        raise ValueError(f"archive member escapes extraction directory: {member}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    created_paths.append(str(target))
                    source = archive.extractfile(item)
                    if source is None:
                        raise ValueError(f"cannot read archive member: {member}")
                    digest = hashlib.sha256()
                    size = 0
                    with source, target.open("wb") as output:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            output.write(block)
                            digest.update(block)
                            size += len(block)
                    metadata = expected[member]
                    if digest.hexdigest() != metadata["sha256"] or size != metadata["size_bytes"]:
                        raise ValueError(f"audio member checksum/size mismatch: {member}")
                    expanded.append({"sample_id": metadata["sample_id"], "audio_path": str(target),
                                     "archive_id": archive_id, "member": member})
        if not saw_metadata:
            raise ValueError("archive metadata is missing")
        if seen != set(expected):
            raise ValueError(f"archive is missing indexed members: {sorted(set(expected) - seen)}")
    except Exception:
        cleanup_expanded_batch(destination, created_paths)
        if destination.exists():
            try:
                destination.rmdir()
            except OSError:
                pass
        raise
    return expanded


def cleanup_expanded_batch(destination: Path, expanded_paths: Iterable[Path | str]) -> None:
    """Remove listed expanded files and empty directories under the given root."""
    destination = Path(destination).expanduser().resolve()
    paths = [Path(path).expanduser().resolve() for path in expanded_paths]
    for path in paths:
        if destination not in path.parents:
            raise ValueError(f"refusing to clean path outside temporary batch root: {path}")
    for path in paths:
        if path.is_file():
            path.unlink()
    dirs = {parent for path in paths for parent in path.parents if parent != destination and destination in parent.parents}
    for directory in sorted(dirs, key=lambda item: len(item.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            continue
    try:
        destination.rmdir()
    except OSError:
        pass
