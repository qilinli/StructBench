"""The helpers every solver adapter shares: units, ids, labels, clocks, tensors."""

from __future__ import annotations

import numpy as np
import pytest

from structbench.core import unit_factors
from structbench.core.io._common import (
    map_label_positions,
    mint_ids,
    pad_voigt_2d,
    reconstruct_uniform_clock,
    reorder_voigt_xz_yz,
    trim_off_interval_end_frame,
)


def test_unit_factors_convert_a_consistent_system_to_si() -> None:
    f = unit_factors("t-mm-s")
    assert f["stress"] == pytest.approx(1e6)  # MPa
    assert f["density"] == pytest.approx(1e12)
    assert f["energy"] == pytest.approx(1e-3)  # mJ
    for bad in ("t-mm", "stone-mm-s"):
        with pytest.raises(ValueError):
            unit_factors(bad)


def test_ids_are_minted_by_first_appearance() -> None:
    assert mint_ids(["ROD", "WALL", "ROD"]) == {"ROD": 1, "WALL": 2}


def test_labels_map_to_positions_and_keep_their_shape() -> None:
    among = np.array([10, 30, 20])
    positions = map_label_positions(np.array([[20, 10], [30, 30]]), among, "node")
    assert positions.tolist() == [[2, 0], [1, 1]]
    assert positions.dtype == np.int64


@pytest.mark.parametrize("among", [[10, 30], [10, 20, 20]], ids=["missing", "repeated"])
def test_a_label_without_exactly_one_position_is_refused(among: list[int]) -> None:
    with pytest.raises(ValueError, match="node label"):
        map_label_positions(np.array([20]), np.array(among), "node")


@pytest.mark.parametrize(
    ("time", "kept"),
    [
        ([0.0, 1.0, 2.0, 3.0], 4),
        ([0.0, 1.0, 2.0, 2.4], 3),
        ([0.0, 0.4], 2),
    ],
    ids=["uniform", "last off the interval", "too few to tell"],
)
def test_only_a_last_frame_off_the_interval_is_trimmed(
    time: list[float], kept: int
) -> None:
    assert trim_off_interval_end_frame(np.array(time), "run") == kept


def test_interior_frames_off_the_interval_are_refused_by_source() -> None:
    with pytest.raises(ValueError, match="run-7"):
        trim_off_interval_end_frame(np.array([0.0, 1.0, 1.7, 3.0, 4.0]), "run-7")


def test_a_single_precision_clock_is_read_back_as_exact_multiples() -> None:
    exact = np.arange(401) * 1e-6
    recorded = exact.astype(np.float32)
    assert not np.array_equal(recorded.astype(np.float64), exact)
    assert np.array_equal(reconstruct_uniform_clock(recorded), exact)


def test_an_in_plane_tensor_gains_zero_out_of_plane_shears() -> None:
    in_plane = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    padded = pad_voigt_2d(in_plane)
    assert padded.tolist() == [[1.0, 2.0, 3.0, 4.0, 0.0, 0.0]]
    assert padded.dtype == np.float32


def test_a_tensor_written_xz_before_yz_is_put_in_canonical_order() -> None:
    # xx, yy, zz, xy, xz, yz -> xx, yy, zz, xy, yz, zx
    written = np.array([[[11.0, 22.0, 33.0, 12.0, 13.0, 23.0]]])
    assert reorder_voigt_xz_yz(written).tolist() == [
        [[11.0, 22.0, 33.0, 12.0, 23.0, 13.0]]
    ]
