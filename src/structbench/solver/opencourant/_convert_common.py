"""Pure array helpers the OpenCourant converter uses."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

_INTERVAL_RTOL = 1e-5


def map_label_positions(
    labels: NDArray[Any], among: NDArray[Any], what: str
) -> NDArray[np.int64]:
    """0-based positions of ``labels`` in ``among``; raises on a missing label."""
    lookup = {int(label): i for i, label in enumerate(among)}
    if len(lookup) != len(among):
        raise ValueError(f"{what} labels repeat; one value per {what} is expected")
    try:
        flat = [lookup[int(label)] for label in labels.ravel()]
    except KeyError as exc:
        raise ValueError(f"{what} label {exc.args[0]} is not in the kept set") from None
    return np.asarray(flat, dtype=np.int64).reshape(labels.shape)


def trim_off_interval_end_frame(time: NDArray[Any], source: str) -> int:
    """How many frames to keep: all, or all but a last one off the interval."""
    if len(time) < 3:
        return len(time)
    dt = np.diff(time.astype(np.float64))
    step = float(np.median(dt[:-1]))
    tol = _INTERVAL_RTOL * abs(step) + 4.0 * float(
        np.spacing(np.float32(np.abs(time).max()))
    )
    if np.any(np.abs(dt[:-1] - step) > tol):
        raise ValueError(
            f"{source}: frame times are not uniform (intervals "
            f"{dt[:-1].min():.6g} to {dt[:-1].max():.6g}); the canonical time "
            "axis must be (ADR-0012)"
        )
    return len(time) if abs(dt[-1] - step) <= tol else len(time) - 1