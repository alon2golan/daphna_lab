"""Digests of the code a feature cache depends on: the adapter module and the vendored sources.

Kept out of ``adapters.py`` on purpose: the whole of ``adapters.py`` is hashed into
every cache's identity, so editing it makes existing caches stale.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..io_utils import sha256_file

ADAPTERS_PATH = Path(__file__).resolve().parent / "adapters.py"
_VENDORED = Path(__file__).resolve().parents[1] / "models_src"
DEFAULT_SOURCES = {"beats": _VENDORED / "BEATs", "ssast": _VENDORED / "SSAST" / "src"}
_BEATS_FILES = ("BEATs.py", "modules.py", "backbone.py")


def adapter_sha256() -> str:
    return sha256_file(ADAPTERS_PATH)


def official_source_sha256(model_name: str, source: Path | None = None) -> str | None:
    """Digest of the vendored source files ``model_name`` runs, or ``None`` for other models.

    BEATs: SHA-256 over (file name, file SHA-256) of its three model files.
    SSAST: SHA-256 of ``models/ast_models.py``.
    """
    if model_name not in DEFAULT_SOURCES:
        return None
    source = Path(source) if source else DEFAULT_SOURCES[model_name]
    if model_name == "ssast":
        source_file = source / "models" / "ast_models.py"
        if not source_file.is_file():
            raise FileNotFoundError(f"Missing official SSAST source file: {source_file}")
        return sha256_file(source_file)
    digest = hashlib.sha256()
    for name in _BEATS_FILES:
        source_file = source / name
        if not source_file.is_file():
            raise FileNotFoundError(f"Missing official BEATs source file: {source_file}")
        digest.update(name.encode())
        digest.update(bytes.fromhex(sha256_file(source_file)))
    return digest.hexdigest()
