"""An OpenCourant wedge run as a 2D axisymmetric case, on the real copper rod."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from opencourant_fixtures import UNITS, unpack_fixture

from structbench.core import Case, DeclaredFacts, Response, validate
from structbench.datasets import von_mises_from_voigt
from structbench.solvers.opencourant import (
    OpenCourantCaseConverter,
    OpenCourantInputReader,
)
from structbench.solvers.opencourant._records import Animation
from structbench.solvers.opencourant.anim import read_animation
from structbench.solvers.opencourant.t01 import read_history
from structbench.validation.measures.taylor import taylor_outcome
from structbench.verification.measures import measure_case

#: Full revolution over a two-degree wedge.
_REVOLUTION = 2.0 * math.pi / math.sin(math.radians(2.0))
_INTERVAL = 2.0**-10  # [ms]
_FRAMES = range(1, 6)
#: The rod's mass [kg]: 40 mm long, 5 mm in radius.
_MASS = 8960.0 * math.pi * 0.005**2 * 0.040


def _convert(case_dir: Path, *, dimension: int = 2) -> Case:
    return OpenCourantCaseConverter().convert_to_case(
        case_dir, source_units=UNITS, dimension=dimension, case_id=case_dir.name
    )


def _response(case: Case) -> Response:
    assert case.response is not None
    return case.response


def _rows(frame: Animation, labels: Iterable[int]) -> list[int]:
    """Where the frame holds these nodes, which it does not keep in label order."""
    return [frame.node_id.tolist().index(label) for label in labels]


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return unpack_fixture("tied_wedge", tmp_path)


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An unpacked run that no test changes."""
    return unpack_fixture("tied_wedge", tmp_path_factory.mktemp("source"))


@pytest.fixture(scope="module")
def converted(source: Path) -> Case:
    return _convert(source)


# --- what the case holds ------------------------------------------------------


def test_the_case_is_the_front_face_in_r_z(converted: Case) -> None:
    validate(converted)
    coords, block = converted.nodes.coords, converted.elements["solid"]
    assert (converted.metadata.dimension, coords.shape) == (2, (5 * 33, 2))
    np.testing.assert_allclose(coords.min(axis=0), 0.0, atol=0.0)
    np.testing.assert_allclose(coords.max(axis=0), [0.005, 0.040], rtol=1e-12)
    corners = coords[block.connectivity]
    np.testing.assert_allclose(
        corners - corners[:, :1],
        np.broadcast_to(
            np.array([[0, 0], [1.25, 0], [1.25, 1.25], [0, 1.25]]) * 1e-3,
            (4 * 32, 4, 2),
        ),
        atol=1e-15,
    )
    provenance = converted.metadata.provenance
    assert provenance is not None
    assert (provenance.solver_name, provenance.solver_version) == (
        "OpenCourant",
        "cb760c206e34",
    )
    (material,) = converted.materials
    assert material.canonical_model == "elastic_plastic_isotropic"
    assert material.source_params == {
        "density": pytest.approx(8960.0),
        "youngs_modulus": pytest.approx(124e9),
        "poisson_ratio": 0.34,
        "yield_table": [[0.0, 10.0], pytest.approx([200e6, 5200e6])],
    }


def test_the_first_frame_is_the_one_the_solver_wrote(converted: Case) -> None:
    """OpenCourant writes it after the wall has stopped the nodes that touch it."""
    response = _response(converted)
    np.testing.assert_array_equal(response.time, np.arange(5) * _INTERVAL * 1e-3)
    on_wall = converted.nodes.coords[:, 1] == 0.0
    velocity = response.node["velocity"][0]
    assert not velocity[on_wall].any()
    np.testing.assert_array_equal(velocity[~on_wall], [[0.0, -150.0]] * (5 * 32))
    for name in ("displacement", "acceleration"):
        assert not response.node[name][0].any()
    for values in response.element["solid"].values():
        assert not values[0].any()


@pytest.mark.parametrize("number", _FRAMES)
def test_the_projection_keeps_the_radius(
    converted: Case, source: Path, number: int
) -> None:
    frame = read_animation(source / f"tied_wedgeA{number:03}")
    rows = _rows(frame, converted.nodes.node_id)
    u = _response(converted).node["displacement"][number - 1].astype(np.float64)
    r, z = (converted.nodes.coords + u).T
    x, y, axial = frame.coords[rows].T * 1e-3
    # The file's single precision is 2.4e-10 m at this radius and 1.9e-9 at 40 mm.
    np.testing.assert_allclose(r, np.hypot(x, y), rtol=0.0, atol=3e-10)
    np.testing.assert_allclose(z, axial, rtol=0.0, atol=2e-9)
    in_plane = frame.vectors["Displacement"][rows, :2] * 1e-3
    np.testing.assert_allclose(
        np.abs(u[:, 0]), np.hypot(*in_plane.T), rtol=0.0, atol=1e-10
    )


@pytest.mark.parametrize("number", _FRAMES)
def test_the_stress_has_the_solvers_own_invariants(
    converted: Case, source: Path, number: int
) -> None:
    frame = read_animation(source / f"tied_wedgeA{number:03}")
    solid = _response(converted).element["solid"]
    stress = solid["stress"][number - 1].astype(np.float64)
    assert stress.shape == (4 * 32, 6)
    np.testing.assert_allclose(
        von_mises_from_voigt(stress), frame.scalars["Von Mises"] * 1e6, atol=1e3
    )
    np.testing.assert_allclose(
        -stress[:, :3].mean(axis=1), frame.scalars["Pressure"] * 1e6, atol=1e3
    )
    np.testing.assert_allclose(
        solid["effective_plastic_strain"][number - 1], frame.scalars["Plastic Strain"]
    )
    assert np.abs(frame.tensors["Stress"][:, 3:5]).max() * 1e6 < 1.0


def test_the_stress_is_ordered_rr_zz_hoop_rz(converted: Case) -> None:
    # The file's xx, yy, zz and zx of element 1, in MPa: 1346.895, 1348.431,
    # 1054.130, and a shear that is not zero.
    stress = _response(converted).element["solid"]["stress"][-1]
    np.testing.assert_allclose(
        stress[0, :3], [1346.895e6, 1054.130e6, 1348.431e6], rtol=1e-6
    )
    assert np.abs(stress[:, 3]).max() == pytest.approx(129.9359e6)
    assert not stress[:, 4:].any()


def test_the_energies_are_the_whole_rods(converted: Case, source: Path) -> None:
    stored = _response(converted).globals_
    printed = read_history(source / "tied_wedgeT01").globals
    for name, term in {
        "kinetic_energy": "kinetic",
        "internal_energy": "internal",
        "hourglass_energy": "hourglass",
        "plastic_dissipation": "plastic_work",
        "external_work": "external_work",
    }.items():
        np.testing.assert_allclose(
            stored[name], printed[term] * _REVOLUTION * 1e-3, rtol=1e-6, err_msg=name
        )
    # The wall holds the face still, so half a layer of 32 carries no energy.
    kinetic = 0.5 * _MASS * 150.0**2 * (1.0 - 0.5 / 32)
    assert stored["kinetic_energy"][0] == pytest.approx(kinetic, rel=1e-6)
    np.testing.assert_allclose(
        stored["total_energy"],
        stored["kinetic_energy"] + stored["internal_energy"],
        rtol=1e-6,
    )
    balance = stored["total_energy"] - stored["external_work"]
    np.testing.assert_allclose(balance, kinetic, rtol=1e-5)


def test_the_wall_force_is_what_slows_the_rod(converted: Case, source: Path) -> None:
    response = _response(converted)
    force = response.globals_["reaction_force_2_wall"]
    assert (force > 0.0).all()  # it pushes the rod up, off the wall
    momentum = read_history(source / "tied_wedgeT01").globals["momentum_z"]
    gained = (momentum[-1] - momentum[0]) * _REVOLUTION * 1e-3  # [N s]
    assert np.trapezoid(force, response.time) == pytest.approx(gained, rel=1e-5)


def test_the_verifier_measures_the_case(converted: Case) -> None:
    facts = OpenCourantInputReader().read_input_facts(
        converted.metadata.source_deck or "", source_units=UNITS
    )
    measured = measure_case(
        converted, facts, DeclaredFacts(unit_system=UNITS), case_id="tied_wedge"
    )
    value = {row.quantity: row.value for row in measured.measurements}
    for name in (
        "elements_without_input_part",
        "input_requests_required_evidence",
        "nonfinite_count",
        "plastic_dissipation_excess_max",
        "state_variable_decrease_max",
        "terminal_artifact_frames",
        "time_axis_monotone",
    ):
        assert value[name] == 0, name
    assert value["yield_ratio_max"] == pytest.approx(1.0, abs=1e-5)
    assert value["response_magnitudes_plausible"] == pytest.approx(211.5105)
    # The deck starts the rod in contact and lets it run four steps past its last
    # frame, and the verifier sees both.
    assert value["initial_state_matches_input"] == 1.0
    assert value["reached_end_time"] == pytest.approx(4096 / 4100)


def test_the_taylor_outcome_is_measurable(converted: Case) -> None:
    outcome = taylor_outcome(converted)
    assert outcome.length == pytest.approx(39.41307e-3, rel=1e-6)
    assert outcome.largest_radius == pytest.approx(5.683081e-3, rel=1e-6)
    assert outcome.lateral_radii[0] == pytest.approx(5.010819e-3, rel=1e-6)
    # The top is still in free flight.
    fallen = 0.040 - outcome.length
    assert fallen == pytest.approx(150.0 * 4 * _INTERVAL * 1e-3, rel=5e-3)


# --- which files a case needs --------------------------------------------------


@pytest.mark.parametrize(
    "missing", ["tied_wedge_0000.rad", "tied_wedgeT01", "tied_wedgeA*", "runner.log"]
)
def test_a_run_needs_its_files(run_dir: Path, missing: str) -> None:
    converter = OpenCourantCaseConverter()
    assert converter.is_convertible(run_dir)
    assert converter.is_convertible(run_dir, "tied_wedge")
    assert not converter.is_convertible(run_dir, "another")
    for path in list(run_dir.glob(missing)):
        path.unlink()
    assert not converter.is_convertible(run_dir)


def test_an_empty_folder_is_not_convertible(tmp_path: Path) -> None:
    assert not OpenCourantCaseConverter().is_convertible(tmp_path)


# --- what is refused ----------------------------------------------------------


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def _set_time(path: Path, time: float) -> None:
    data = bytearray(path.read_bytes())
    struct.pack_into(">f", data, 4, time)
    path.write_bytes(data)


def _overwrite(path: Path, old: NDArray[np.float64], new: NDArray[np.float64]) -> None:
    """Replace one array of an animation file, found by its bytes."""
    data, block = path.read_bytes(), old.astype(">f4").tobytes()
    assert data.count(block) == 1
    path.write_bytes(data.replace(block, new.astype(">f4").tobytes()))


def test_a_wedge_is_not_a_3d_case(run_dir: Path) -> None:
    with pytest.raises(ValueError, match="2D"):
        _convert(run_dir, dimension=3)


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("truncated_crash", "normal end"),
        ("error_termination", "dangling_reference"),
    ],
)
def test_a_failed_run_is_refused(tmp_path: Path, name: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        _convert(unpack_fixture(name, tmp_path))


def test_an_unsupported_deck_is_refused(run_dir: Path) -> None:
    _edit(run_dir / "tied_wedge_0000.rad", "/BRICK/1", "/PENTA6/1")
    with pytest.raises(ValueError, match="PENTA6"):
        _convert(run_dir)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # An energy error stops the engine, which still exits 0 and prints this.
        ("     TOTAL NUMBER", "     USER BREAK \n     TOTAL NUMBER"),
        # So does a time step below the minimum.
        (
            "     TOTAL NUMBER",
            " **ERROR : NODAL TIME STEP LESS OR EQUAL DTMIN N= 7\n     TOTAL NUMBER",
        ),
        ("              0 ERROR(S)", "             10 ERROR(S)"),
        ("     NORMAL TERMINATION      \n", ""),
    ],
    ids=["energy-error", "minimum-step", "starter-errors", "no-end"],
)
def test_a_run_that_did_not_end_normally_is_refused(
    run_dir: Path, old: str, new: str
) -> None:
    _edit(run_dir / "runner.log", old, new)
    with pytest.raises(ValueError, match="normal end"):
        _convert(run_dir)


def test_the_starters_normal_end_is_not_the_engines(run_dir: Path) -> None:
    """A starter without a warning prints the engine's words."""
    log = run_dir / "runner.log"
    _edit(log, "TERMINATION WITH WARNING", "NORMAL TERMINATION")
    head, engine, _ = log.read_text().partition(" ROOT: tied_wedge")
    log.write_text(head + engine)
    with pytest.raises(ValueError, match="normal end"):
        _convert(run_dir)


def _apart(front: NDArray[np.float64], back: NDArray[np.float64]) -> None:
    back[0] += 0.01


def _sheared(front: NDArray[np.float64], back: NDArray[np.float64]) -> None:
    back[2] += 0.01


def _swirling(front: NDArray[np.float64], back: NDArray[np.float64]) -> None:
    """Both nodes turn about the axis, each in its own face's normal direction."""
    for node, angle in ((front, -math.radians(1.0)), (back, math.radians(1.0))):
        node[:2] += 0.01 * np.array([-math.sin(angle), math.cos(angle)])


@pytest.mark.parametrize("field", ["Displacement", "Velocity", "Acceleration"])
@pytest.mark.parametrize("move", [_apart, _sheared, _swirling])
def test_a_response_that_is_not_axisymmetric_is_refused(
    run_dir: Path,
    field: str,
    move: Callable[[NDArray[np.float64], NDArray[np.float64]], None],
) -> None:
    path = run_dir / "tied_wedgeA003"
    frame = read_animation(path)
    old = frame.vectors[field]
    peak = np.abs(old).max()
    new = old / peak
    front, back = _rows(frame, (5, 9))  # a pair on the outer edge of the impact face
    move(new[front], new[back])
    _overwrite(path, old, new * peak)
    with pytest.raises(ValueError, match="axisymmetric"):
        _convert(run_dir)


def test_coordinates_that_are_not_the_decks_are_refused(run_dir: Path) -> None:
    path = run_dir / "tied_wedgeA003"
    frame = read_animation(path)
    old = frame.coords
    new = old.copy()
    new[_rows(frame, [9]), 0] += 5e-3  # [mm]
    _overwrite(path, old, new)
    with pytest.raises(ValueError, match="deck's mesh"):
        _convert(run_dir)


@pytest.mark.parametrize("component", [3, 4], ids=["xy", "yz"])
def test_shear_out_of_the_plane_is_refused_above_the_limit(
    run_dir: Path, component: int
) -> None:
    path = run_dir / "tied_wedgeA003"
    old = read_animation(path).tensors["Stress"]
    new = old.copy()
    new[7, component] = -0.19  # [MPa]
    _overwrite(path, old, new)
    _convert(run_dir)
    beyond = new.copy()
    beyond[7, component] = -0.21
    _overwrite(path, new, beyond)
    with pytest.raises(ValueError, match="shear"):
        _convert(run_dir)


def test_a_deleted_element_is_refused(run_dir: Path) -> None:
    path = run_dir / "tied_wedgeA003"
    data = path.read_bytes()
    assert data.count(b"\1" * 128) == 1
    path.write_bytes(data.replace(b"\1" * 128, b"\1" * 127 + b"\0"))
    with pytest.raises(ValueError, match="intact"):
        _convert(run_dir)


def test_a_field_the_run_did_not_write_is_named(run_dir: Path) -> None:
    path = run_dir / "tied_wedgeA003"
    path.write_bytes(path.read_bytes().replace(b"Plastic Strain", b"Plastic Strait"))
    with pytest.raises(ValueError, match="Plastic Strain"):
        _convert(run_dir)


# --- the clock ----------------------------------------------------------------


def test_a_frame_off_the_interval_is_refused(run_dir: Path) -> None:
    _set_time(run_dir / "tied_wedgeA003", 2.001 * _INTERVAL)
    with pytest.raises(ValueError, match="not uniform"):
        _convert(run_dir)


@pytest.mark.parametrize("missing", [{1}, {2}, {3}, {4}, {5}, {2, 4}, {2, 3, 4, 5}])
def test_a_missing_frame_is_refused(run_dir: Path, missing: set[int]) -> None:
    for number in missing:
        (run_dir / f"tied_wedgeA{number:03}").unlink()
    with pytest.raises(ValueError, match="not uniform|do not cover"):
        _convert(run_dir)


def test_a_frame_without_a_history_sample_is_refused(run_dir: Path) -> None:
    path = run_dir / "tied_wedgeT01"
    data, sample = path.read_bytes(), struct.pack(">f", 3 * _INTERVAL)
    assert data.count(sample) == 1
    path.write_bytes(data.replace(sample, struct.pack(">f", 3.01 * _INTERVAL)))
    with pytest.raises(ValueError, match="T01 has no sample"):
        _convert(run_dir)


def test_the_frame_written_when_the_run_stops_is_dropped(
    run_dir: Path, converted: Case
) -> None:
    """Without an end of its own, ``/ANIM/DT`` adds one that ``T01`` lacks."""
    last = run_dir / "tied_wedgeA006"
    last.write_bytes((run_dir / "tied_wedgeA005").read_bytes())
    _set_time(last, 0.003910064697265625)
    response = _response(_convert(run_dir))
    np.testing.assert_array_equal(response.time, _response(converted).time)
    assert {len(v) for v in response.globals_.values()} == {5}


def test_a_finer_history_is_sampled_at_the_frames(
    run_dir: Path, converted: Case
) -> None:
    _edit(
        run_dir / "tied_wedge_0000.rad",
        "0.0 0.0009765625 0.00390625",
        "0.0 0.001953125 0.00390625",
    )
    for number in (2, 4):
        (run_dir / f"tied_wedgeA{number:03}").unlink()
    coarse, fine = _response(_convert(run_dir)), _response(converted)
    np.testing.assert_array_equal(coarse.time, fine.time[::2])
    for name, values in fine.globals_.items():
        np.testing.assert_array_equal(coarse.globals_[name], values[::2])
