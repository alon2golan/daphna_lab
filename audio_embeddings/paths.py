"""Path rules shared by commands that write outputs."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_outside_repo(path: Path) -> Path:
    """Resolve ``path`` and refuse locations inside the repository."""
    resolved = Path(path).expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError("experiment outputs must be outside the repository")
    return resolved
