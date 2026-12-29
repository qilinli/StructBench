"""Reads ``T01``, OpenCourant's binary time history."""

from __future__ import annotations

from pathlib import Path

from ._records import History


def read_history(path: Path) -> History:
    """Read every sample.

    Raises
    ------
    ValueError
        If a record is cut short or the layout is not the supported one.
    """
    raise NotImplementedError
