"""Small file helpers shared by solver port adapters."""

from __future__ import annotations

from pathlib import Path


def read_text(path: Path) -> str | None:
    """Return ``path`` as text, or ``None`` when the file is absent."""
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")
