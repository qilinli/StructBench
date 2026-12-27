"""Nodal displacement, velocity and acceleration from a CalculiX ``.frd`` file."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

#: The dataset name of each nodal field in the file.
FIELDS = {"DISP": "displacement", "VELO": "velocity", "ACCE": "acceleration"}
_END_MARK = "9999"
_WIDTH = 12
_FIRST = 13  # column of the first value, after the key and the node number
#: One ``%12.5E`` value. The look-ahead ends a two-digit exponent correctly when
#: the next value is glued to it.
_VALUE = re.compile(r"[+-]?\d\.\d{5}E[+-]\d{2,3}(?=[+-]|\s|$|\d\.)")


def _three_values(line: str) -> list[float]:
    """The three values of a node row, which need not be blank-separated."""
    text = line[_FIRST:].rstrip("\n")
    if len(text) == 3 * _WIDTH:
        return [float(text[i : i + _WIDTH]) for i in range(0, 3 * _WIDTH, _WIDTH)]
    # A negative value with a three-digit exponent is a column too wide.
    words = _VALUE.findall(text)
    if len(words) != 3 or "".join(words) != text.replace(" ", ""):
        raise ValueError(f"unreadable node row {line.rstrip()!r}")
    return [float(word) for word in words]


def frd_is_complete(path: Path) -> bool:
    """Whether the file exists and ends with CalculiX's end mark."""
    if not path.is_file():
        return False
    with path.open("rb") as file:
        file.seek(max(0, path.stat().st_size - 64), os.SEEK_SET)
        lines = file.read().decode("ascii", errors="replace").splitlines()
    return bool(lines) and lines[-1].strip() == _END_MARK


def read_frd(
    path: Path, node_ids: NDArray[np.int64]
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """Stream the nodal fields of ``node_ids``, in the file's units.

    A node may be asked for more than once.

    Returns
    -------
    time : ndarray, shape (n_frames,)
    fields : dict of ndarray, shape (n_frames, len(node_ids), 3)
        One entry per value of :data:`FIELDS`.

    Raises
    ------
    ValueError
        If the file is cut off, a value is missing or not finite, or the three
        fields are not written at the same times.
    """
    labels, order = np.unique(node_ids, return_inverse=True)
    position = {int(node): row for row, node in enumerate(labels)}
    times: dict[str, list[float]] = {name: [] for name in FIELDS.values()}
    frames: dict[str, list[NDArray[np.float64]]] = {name: [] for name in times}
    time = float("nan")
    block: NDArray[np.float64] | None = None
    ended = False
    with path.open(encoding="ascii", errors="replace") as lines:
        for line in lines:
            if line.startswith(" -1"):
                if block is not None:
                    row = position.get(int(line[3:_FIRST]))
                    if row is not None:
                        block[row] = _three_values(line)
            elif line.startswith("  100CL"):
                # The counter before the time is glued to the key from frame
                # 9,900 on; the time keeps its columns.
                time = float(line[12:24])
            elif line.startswith(" -4"):
                name = FIELDS.get(line[5:13].strip())
                if name is not None:
                    block = np.full((len(position), 3), np.nan)
                    times[name].append(time)
                    frames[name].append(block)
            elif line.startswith(" -3"):
                if block is not None and not np.isfinite(block).all():
                    raise ValueError(f"{path.name}: missing or non-finite value")
                block = None
            ended = line.strip() == _END_MARK
    if not ended:
        raise ValueError(f"{path.name}: cut off before its end mark")
    clock = times["displacement"]
    if not clock or any(t != clock for t in times.values()):
        raise ValueError(f"{path.name}: nodal fields are absent or not on one clock")
    return np.array(clock), {name: np.stack(f)[:, order] for name, f in frames.items()}
