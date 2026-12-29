"""Reads ``Annn``, OpenCourant's binary animation files."""

from __future__ import annotations

from pathlib import Path

from ._records import Animation


def read_animation(path: Path) -> Animation:
    """Read one frame.

    Raises
    ------
    ValueError
        If the file is cut short, has bytes left over, or is another format.
    """
    raise NotImplementedError
