"""OpenCourant history records and full-revolution energy scaling."""

import math
import struct
from pathlib import Path

import numpy as np
import pytest
from opencourant_fixtures import unpack_fixture

from structbench.solvers.opencourant._files import join_decks, split_deck
from structbench.solvers.opencourant._records import T01_GLOBALS
from structbench.solvers.opencourant.t01 import read_history, scaled_energy_terms


def test_join_decks_round_trip() -> None:
    starter, engine = "/BEGIN\n/END\n", "#RADIOSS ENGINE\n/RUN\n"
    assert split_deck(join_decks(starter, engine)) == (starter, engine)


@pytest.mark.parametrize(
    ("starter", "engine"),
    [
        ("/END\n", ""),
        ("#RADIOSS ENGINE\n/END\n", "#RADIOSS ENGINE\n/RUN\n"),
        ("/END\n", "#RADIOSS ENGINE\n/RUN\n#RADIOSS ENGINE\n"),
    ],
)
def test_reject_missing_or_duplicate_engine(starter: str, engine: str) -> None:
    with pytest.raises(ValueError):
        join_decks(starter, engine)


@pytest.fixture
def history_file(tmp_path: Path) -> Path:
    return unpack_fixture("tied_wedge", tmp_path) / "tied_wedgeT01"


def test_tied_wedge_history(history_file: Path) -> None:
    history = read_history(history_file)
    np.testing.assert_array_equal(history.time, np.arange(5) * 2**-10, strict=True)
    g = history.globals
    assert len(g) == 23
    assert tuple(g) == T01_GLOBALS
    assert set(history.parts) == {1}
    part = history.parts[1]
    assert set(part) == {
        "internal",
        "kinetic",
        "momentum_x",
        "momentum_y",
        "momentum_z",
        "mass",
        "hourglass",
        "shear_internal",
        "kinetic_rotation",
        "plastic_work",
    }
    for series in (*g.values(), *part.values()):
        assert series.shape == (5,)
        assert series.dtype == np.float64
    assert g["kinetic"][0] == 1731.4512939453125
    assert part["kinetic"][0] == 1758.9346923828125
    assert part["mass"][0] == 0.15634974837303162
    assert part["plastic_work"][-1] == 90.39427947998047

    assert set(history.walls) == {1}
    impulses = history.walls[1]
    assert impulses.shape == (5, 6)
    assert impulses.dtype == np.float64
    np.testing.assert_array_equal(impulses[0], [0, 0, -0.3664447069168091, 0, 0, 0])
    assert impulses[-1, 2] == -1.7499115467071533

    balance = (
        g["internal"]
        + g["kinetic"]
        + g["kinetic_rotation"]
        + g["spring"]
        + g["contact"]
        + g["hourglass"]
        - g["external_work"]
    )
    peak = np.max(np.abs(g["net_total"]))
    assert np.max(np.abs(balance - g["net_total"])) / peak < 1e-6


def test_truncated_crash(tmp_path: Path) -> None:
    path = unpack_fixture("truncated_crash", tmp_path) / "truncated_crashT01"
    with pytest.raises(ValueError):
        read_history(path)


def test_shear_and_rotational_channels_and_wall_order(history_file: Path) -> None:
    # These channels are zero in the real run. Give each a distinct first value.
    data = bytearray(history_file.read_bytes())
    struct.pack_into(">2f", data, 960, 12, 34)  # part codes 21, 24
    struct.pack_into(">6f", data, 980, 1, 2, 3, 4, 5, 6)
    history_file.write_bytes(data)
    history = read_history(history_file)
    assert history.parts[1]["shear_internal"][0] == 12
    assert history.parts[1]["kinetic_rotation"][0] == 34
    np.testing.assert_array_equal(history.walls[1][0], [1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize(
    "length", [0, 350, 816, -1], ids=["empty", "header", "no-samples", "sample"]
)
def test_incomplete_history(history_file: Path, length: int) -> None:
    history_file.write_bytes(history_file.read_bytes()[:length])
    with pytest.raises(ValueError):
        read_history(history_file)


def test_trailing_garbage(history_file: Path) -> None:
    history_file.write_bytes(history_file.read_bytes() + b"garbage")
    with pytest.raises(ValueError):
        read_history(history_file)


@pytest.mark.parametrize(
    ("offset", "value"),
    [
        pytest.param(4, 3041, id="magic"),
        pytest.param(88, 80, id="header-trailer"),
        pytest.param(216, 2, id="global-code"),
        pytest.param(364, 0, id="part-references-placeholder-material"),
        pytest.param(384, 99, id="part-code"),
        pytest.param(672, 0, id="group-kind"),
        pytest.param(788, 6, id="wall-code"),
        pytest.param(828, 88, id="sample-width"),
        pytest.param(924, 88, id="sample-trailer"),
        pytest.param(1012, 0, id="duplicate-time"),
        pytest.param(1204, 0, id="decreasing-time"),
        pytest.param(1204, 0x7FC00000, id="nan-time"),
        pytest.param(856, 0, id="zero-time-step"),
        pytest.param(832, 0x7F800000, id="infinite-global"),
        pytest.param(932, 0x7FC00000, id="nan-part"),
        pytest.param(980, 0x7F800000, id="infinite-wall"),
    ],
)
def test_corrupt_history(history_file: Path, offset: int, value: int) -> None:
    data = bytearray(history_file.read_bytes())
    struct.pack_into(">i", data, offset, value)
    history_file.write_bytes(data)
    with pytest.raises(ValueError):
        read_history(history_file)


@pytest.mark.parametrize("factor", [1.0, math.tau / math.sin(math.radians(2))])
def test_scaled_energy_terms(history_file: Path, factor: float) -> None:
    history = read_history(history_file)
    terms = scaled_energy_terms(history, factor=factor)
    expected = {
        "internal",
        "kinetic",
        "kinetic_rotation",
        "spring",
        "contact",
        "hourglass",
        "plastic_work",
        "external_work",
        "net_total",
        "added_mass",
        "mass",
    }
    assert set(terms) == expected | {"solver_total"}
    for name in expected:
        np.testing.assert_array_equal(terms[name], history.globals[name] * factor)
    np.testing.assert_array_equal(
        terms["solver_total"], terms["net_total"] + terms["external_work"]
    )


@pytest.mark.parametrize("factor", [0.0, -1.0, math.inf, math.nan])
def test_invalid_scale_factor(history_file: Path, factor: float) -> None:
    history = read_history(history_file)
    with pytest.raises(ValueError):
        scaled_energy_terms(history, factor=factor)


def test_scaled_term_overflow(history_file: Path) -> None:
    history = read_history(history_file)
    with pytest.raises(ValueError):
        scaled_energy_terms(history, factor=1e308)


def test_solver_total_overflow(history_file: Path) -> None:
    history = read_history(history_file)
    history.globals["net_total"][:] = 1e308
    history.globals["external_work"][:] = 1e308
    with pytest.raises(ValueError):
        scaled_energy_terms(history, factor=1.0)
