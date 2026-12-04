"""Download and unpack FSD50K v1.0 for ``python -m audio_embeddings manifest``.

Deterministic routine (standard library only):
  1. download the official Zenodo files (record 4060432) into ``downloads/``,
     resuming partial downloads, and verify each file's size and MD5;
  2. extract the single-file zips (ground truth, metadata, doc) with ``zipfile``;
  3. extract the split audio zips (``FSD50K.dev_audio.z01..z05 + .zip`` and
     ``FSD50K.eval_audio.z01 + .zip``) with the multi-volume reader below, since
     Python's ``zipfile`` cannot open split archives. Every file's CRC-32 and size
     are checked against the zip central directory;
  4. verify that every clip listed in ``ground_truth/dev.csv`` and ``eval.csv``
     has its WAV file (40,966 dev and 10,231 eval clips);
  5. write ``.prepared.json`` recording sources, checksums and counts.

Result: ``FSD50K.dev_audio/``, ``FSD50K.eval_audio/``, ``FSD50K.ground_truth/``,
``FSD50K.metadata/`` and ``FSD50K.doc/`` under the dataset root, which are the
folder names the manifest builder recognizes. No audio or metadata is modified.
Re-running skips finished steps and is a no-op once ``.prepared.json`` exists.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import os
import shutil
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

RECORD = "https://zenodo.org/api/records/4060432/files/{}/content"
# name -> (size in bytes, md5), as published by Zenodo for record 4060432 (v1.0).
FILES = {
    "FSD50K.ground_truth.zip": (334701, "ca27382c195e37d2269c4c866dd73485"),
    "FSD50K.metadata.zip": (6700838, "b9ea0c829a411c1d42adb9da539ed237"),
    "FSD50K.doc.zip": (6984, "3516162b82dc2945d3e7feba0904e800"),
    "FSD50K.eval_audio.z01": (3221225472, "3090670eaeecc013ca1ff84fe4442aeb"),
    "FSD50K.eval_audio.zip": (3037675767, "6fa47636c3a3ad5c7dfeba99f2637982"),
    "FSD50K.dev_audio.z01": (3221225472, "faa7cf4cc076fc34a44a479a5ed862a3"),
    "FSD50K.dev_audio.z02": (3221225472, "8f9b66153e68571164fb1315d00bc7bc"),
    "FSD50K.dev_audio.z03": (3221225472, "1196ef47d267a993d30fa98af54b7159"),
    "FSD50K.dev_audio.z04": (3221225472, "d088ac4e11ba53daf9f7574c11cccac9"),
    "FSD50K.dev_audio.z05": (3221225472, "81356521aa159accd3c35de22da28c7f"),
    "FSD50K.dev_audio.zip": (2306663327, "c480d119b8f7a7e32fdb58f3ea4d6c5a"),
}
SINGLE = ("FSD50K.ground_truth", "FSD50K.metadata", "FSD50K.doc")
SPLIT = {"FSD50K.eval_audio": 1, "FSD50K.dev_audio": 5}  # stem -> number of .zNN volumes
EXPECTED = {"dev": 40966, "eval": 10231}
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


# --------------------------------------------------------------------------- split zip

class SplitZip:
    """Read an Info-ZIP split archive (``.z01``, ``.z02``, ..., ``.zip``).

    Volumes are treated as one concatenated byte stream; offsets in the central
    directory are relative to their own volume and are mapped onto that stream.
    Supports ZIP64, stored and deflated entries (all FSD50K needs).
    """

    def __init__(self, volumes: list[Path]):
        self.volumes = volumes
        self.sizes = [v.stat().st_size for v in volumes]
        self.starts = [sum(self.sizes[:i]) for i in range(len(volumes))]
        self.handles = [v.open("rb") for v in volumes]

    def close(self) -> None:
        for handle in self.handles:
            handle.close()

    def read_at(self, pos: int, count: int) -> bytes:
        out = bytearray()
        while count > 0:
            index = bisect.bisect_right(self.starts, pos) - 1
            offset = pos - self.starts[index]
            handle = self.handles[index]
            handle.seek(offset)
            block = handle.read(min(count, self.sizes[index] - offset))
            if not block:
                raise EOFError(f"read past end of {self.volumes[index].name}")
            out += block
            pos += len(block)
            count -= len(block)
        return bytes(out)

    def _absolute(self, disk: int, offset: int) -> int:
        if disk >= len(self.volumes):
            raise ValueError(f"archive references disk {disk} but only {len(self.volumes)} volumes exist")
        return self.starts[disk] + offset

    def entries(self) -> list[dict]:
        last = len(self.volumes) - 1
        tail_len = min(self.sizes[last], 65536 + 22)
        tail_start = self.starts[last] + self.sizes[last] - tail_len
        tail = self.read_at(tail_start, tail_len)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise ValueError("end of central directory record not found")
        (_, disk_no, cd_disk, _, total, cd_size, cd_offset, _) = struct.unpack("<IHHHHIIH", tail[eocd:eocd + 22])
        if eocd >= 20 and tail[eocd - 20:eocd - 16] == b"PK\x06\x07":
            _, z64_disk, z64_offset, total_disks = struct.unpack("<IIQI", tail[eocd - 20:eocd])
            record = self.read_at(self._absolute(z64_disk, z64_offset), 56)
            if record[:4] != b"PK\x06\x06":
                raise ValueError("ZIP64 end of central directory record not found")
            (_, _, _, _, disk_no, cd_disk, _, total, cd_size, cd_offset) = struct.unpack("<IQHHIIQQQQ", record)
            if total_disks != len(self.volumes):
                raise ValueError(f"archive spans {total_disks} volumes, found {len(self.volumes)}")
        if disk_no != last:
            raise ValueError(f"last volume reports disk {disk_no}, expected {last}")
        directory = self.read_at(self._absolute(cd_disk, cd_offset), cd_size)
        result, pos = [], 0
        while pos < len(directory):
            if directory[pos:pos + 4] != b"PK\x01\x02":
                raise ValueError(f"bad central directory header at offset {pos}")
            (flags, method, crc, comp, uncomp, name_len, extra_len, comment_len, disk,
             local) = struct.unpack("<8xHH4xIIIHHHH6xI", directory[pos:pos + 46])
            raw_name = directory[pos + 46:pos + 46 + name_len]
            extra = directory[pos + 46 + name_len:pos + 46 + name_len + extra_len]
            pos += 46 + name_len + extra_len + comment_len
            # ZIP64 extended information: only the saturated fields are present, in this order.
            xpos = 0
            while xpos + 4 <= len(extra):
                tag, length = struct.unpack("<HH", extra[xpos:xpos + 4])
                if tag == 0x0001:
                    data, dpos = extra[xpos + 4:xpos + 4 + length], 0
                    if uncomp == 0xFFFFFFFF:
                        uncomp, = struct.unpack("<Q", data[dpos:dpos + 8]); dpos += 8
                    if comp == 0xFFFFFFFF:
                        comp, = struct.unpack("<Q", data[dpos:dpos + 8]); dpos += 8
                    if local == 0xFFFFFFFF:
                        local, = struct.unpack("<Q", data[dpos:dpos + 8]); dpos += 8
                    if disk == 0xFFFF:
                        disk, = struct.unpack("<I", data[dpos:dpos + 4]); dpos += 4
                xpos += 4 + length
            name = raw_name.decode("utf-8" if flags & 0x800 else "cp437")
            result.append({"name": name, "flags": flags, "method": method, "crc": crc,
                           "comp": comp, "uncomp": uncomp, "offset": self._absolute(disk, local)})
        if len(result) != total:
            raise ValueError(f"central directory lists {len(result)} entries, expected {total}")
        return result

    def extract(self, entry: dict, dest_root: Path) -> None:
        parts = PurePosixPath(entry["name"]).parts
        if not parts or PurePosixPath(entry["name"]).is_absolute() or ".." in parts or ":" in entry["name"]:
            raise ValueError(f"unsafe member name {entry['name']!r}")
        target = dest_root.joinpath(*parts)
        if entry["name"].endswith("/"):
            target.mkdir(parents=True, exist_ok=True)
            return
        if entry["flags"] & 0x1:
            raise ValueError(f"encrypted member {entry['name']!r}")
        if entry["method"] not in (0, 8):
            raise ValueError(f"unsupported compression method {entry['method']} for {entry['name']!r}")
        header = self.read_at(entry["offset"], 30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header for {entry['name']!r}")
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        pos = entry["offset"] + 30 + name_len + extra_len
        remaining = entry["comp"]
        inflater = zlib.decompressobj(-15) if entry["method"] == 8 else None
        crc, written = 0, 0
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        with temporary.open("wb") as stream:
            while remaining:
                block = self.read_at(pos, min(remaining, CHUNK * 4))
                pos += len(block)
                remaining -= len(block)
                data = inflater.decompress(block) if inflater else block
                crc = zlib.crc32(data, crc)
                written += len(data)
                stream.write(data)
            if inflater:
                data = inflater.flush()
                crc = zlib.crc32(data, crc)
                written += len(data)
                stream.write(data)
        if crc != entry["crc"] or written != entry["uncomp"]:
            temporary.unlink()
            raise ValueError(f"CRC/size mismatch for {entry['name']!r}")
        _replace(temporary, target)


# --------------------------------------------------------------------------- extraction

def _install(staging: Path, root: Path, stem: str) -> None:
    """Move the archive's single top-level folder from ``staging`` to ``root/stem``."""
    children = [c for c in staging.iterdir() if not c.name.startswith("__MACOSX")]
    if len(children) != 1 or not children[0].is_dir():
        raise RuntimeError(f"{stem}: expected one top-level folder, found {[c.name for c in children]}")
    target = root / stem
    if target.exists():
        shutil.rmtree(target)
    _replace(children[0], target)
    shutil.rmtree(staging)


def extract_single(root: Path, downloads: Path, stem: str) -> None:
    if (root / stem).is_dir():
        print(f"[ok] {stem}/ already extracted", flush=True)
        return
    staging = root / f".{stem}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    with zipfile.ZipFile(downloads / f"{stem}.zip") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"{stem}.zip: corrupt member {bad}")
        archive.extractall(staging)
    _install(staging, root, stem)
    print(f"[ok] extracted {stem}/", flush=True)


def extract_split(root: Path, downloads: Path, stem: str, parts: int) -> None:
    if (root / stem).is_dir():
        print(f"[ok] {stem}/ already extracted", flush=True)
        return
    volumes = [downloads / f"{stem}.z{i:02d}" for i in range(1, parts + 1)] + [downloads / f"{stem}.zip"]
    staging = root / f".{stem}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    archive = SplitZip(volumes)
    try:
        entries = archive.entries()
        print(f"extracting {stem} ({len(entries)} entries from {len(volumes)} volumes) ...", flush=True)
        for number, entry in enumerate(entries, 1):
            archive.extract(entry, staging)
            if number % 5000 == 0:
                print(f"  {stem}: {number} / {len(entries)}", flush=True)
    finally:
        archive.close()
    _install(staging, root, stem)
    print(f"[ok] extracted {stem}/", flush=True)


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

    for stem in SINGLE:
        extract_single(root, downloads, stem)
    for stem, parts in SPLIT.items():
        extract_split(root, downloads, stem, parts)

    counts = {}
    for split, folder in (("dev", "FSD50K.dev_audio"), ("eval", "FSD50K.eval_audio")):
        with (root / "FSD50K.ground_truth" / f"{split}.csv").open(newline="", encoding="utf-8-sig") as stream:
            clips = [row["fname"] for row in csv.DictReader(stream)]
        missing = [c for c in clips if not (root / folder / f"{c}.wav").is_file()]
        if len(clips) != EXPECTED[split] or missing:
            raise RuntimeError(f"{split}: {len(clips)} clips (expected {EXPECTED[split]}), "
                               f"{len(missing)} missing WAVs, e.g. {missing[:5]}")
        counts[split] = len(clips)

    marker.write_text(json.dumps({
        "dataset": "FSD50K", "version": "1.0", "source": "https://zenodo.org/records/4060432",
        "files": {name: md5 for name, (_, md5) in FILES.items()}, "clips": counts,
        "modifications": "none (split audio zips merged by reading volumes in order)",
    }, indent=2) + "\n", encoding="utf-8")
    if args.delete_archives:
        shutil.rmtree(downloads)
    print(f"[ok] FSD50K ready at {root} ({counts['dev']} dev + {counts['eval']} eval clips)")


if __name__ == "__main__":
    main()
