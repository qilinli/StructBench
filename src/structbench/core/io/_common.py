"""Array and identity helpers the solver adapters share.

Everything here is pure and knows no solver's file format.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "map_label_positions",
    "mint_ids",
    "pad_voigt_2d",
    "reconstruct_uniform_clock",
    "reorder_voigt_xz_yz",
    "trim_off_interval_end_frame",
]


def mint_ids(names: list[str]) -> dict[str, int]:
    """Deterministic integer ids for named entities, by first appearance.

    Abaqus names its parts and materials; ``PartTraits.part_id`` and
    ``MaterialInput.material_id`` are integers. Nothing in the solver's own
    output supplies one -- unlike an LS-DYNA ``*PART``, whose explicit id the
    d3plot repeats -- so the integers are minted, and this function is the
    single authority for that minting (ADR-0068).

    The response side must not mint independently. The conversion glue maps
    stored entities onto these ids **by name** using this function, and the
    ``.odb`` extractor emits names rather than ids. Two processes agreeing on
    an ordering by luck is exactly how ``elements_without_input_part`` would
    come to blame a dataset for a bookkeeping mismatch.
    """
    minted: dict[str, int] = {}
    for name in names:
        if name not in minted:
            minted[name] = len(minted) + 1
    return minted


def map_label_positions(
    labels: NDArray[Any], among: NDArray[Any], what: str
) -> NDArray[np.int64]:
    """0-based positions of ``labels`` in ``among``; raises on a missing label.

    A label ``among`` holds twice is refused: keeping either copy would pick
    one value for an entity that has two.
    """
    lookup = {int(label): i for i, label in enumerate(among)}
    if len(lookup) != len(among):
        raise ValueError(f"{what} labels repeat; one value per {what} is expected")
    try:
        flat = [lookup[int(label)] for label in labels.ravel()]
    except KeyError as exc:
        raise ValueError(f"{what} label {exc.args[0]} is not in the kept set") from None
    return np.asarray(flat, dtype=np.int64).reshape(labels.shape)


#: Tolerance on a frame interval, relative to the interval itself. Frame times
#: may have been written in single precision, whatever they are stored as, so
#: four single-precision ulps at the largest time are added on top.
_INTERVAL_RTOL = 1e-5


def trim_off_interval_end_frame(time: NDArray[Any], source: str) -> int:
    """How many frames to keep: all, or all but a last one off the interval.

    The canonical time axis of pipeline-generated data is strictly uniform
    (ADR-0012, amended 2026-10-01). A solver that writes a field frame at the
    step's end time lands off the interval when the step time is not a
    multiple of it; with at least three frames and interior intervals that
    agree, a final interval that differs drops the final frame. Interior
    intervals that disagree raise ``ValueError`` naming ``source``. Times
    recorded in single precision carry rounding of a few single-precision ulps
    (3e-11 s at 0.4 ms on a 1 us clock); the tolerance allows for it.
    """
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


#: Significant decimal digits tried for the frame interval, fewest first.
_INTERVAL_DIGITS = range(1, 10)


def reconstruct_uniform_clock(time: NDArray[Any]) -> NDArray[np.float64]:
    """The strictly uniform clock that single-precision frame times record.

    Only for a solver that samples at exact multiples of an interval and
    rounds the times it writes (Abaqus with ``TIME MARKS=YES``; ADR-0073
    D13). On a clock that really drifts, such as output every N increments,
    this would replace true times with invented ones.

    The times are read as the rounded record of ``t0 + i * interval``. The
    interval is estimated from the span and taken as the shortest decimal
    number consistent with that record (the estimate is off by at most one
    single-precision ulp of the largest time over the span); the axis is its
    exact multiples from the first frame's time.
    """
    t = time.astype(np.float64)
    if len(t) < 2:
        return t
    n = len(t) - 1
    estimate = (float(t[-1]) - float(t[0])) / n
    slack = float(np.spacing(np.float32(np.abs(t).max()))) / n
    interval = estimate
    for digits in _INTERVAL_DIGITS:
        candidate = float(f"{estimate:.{digits}g}")
        if abs(candidate - estimate) <= slack:
            interval = candidate
            break
    return float(t[0]) + np.arange(len(t), dtype=np.float64) * interval


def pad_voigt_2d(tensor: NDArray[Any]) -> NDArray[Any]:
    """``(..., 4)`` in-plane ``xx yy zz xy`` -> ``(..., 6)`` with zero ``yz zx``."""
    out_of_plane = np.zeros((*tensor.shape[:-1], 2), dtype=tensor.dtype)
    return np.concatenate([tensor, out_of_plane], axis=-1)


def reorder_voigt_xz_yz(tensor: NDArray[Any]) -> NDArray[Any]:
    """``(..., 6)`` in ``xx yy zz xy xz yz`` -> canonical ``xx yy zz xy yz zx``."""
    return tensor[..., [0, 1, 2, 3, 5, 4]]
