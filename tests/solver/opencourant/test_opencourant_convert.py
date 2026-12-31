"""An OpenCourant wedge run as a 2D axisymmetric case, on the real copper rod."""

from __future__ import annotations

import math
import re
import struct
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.solver.opencourant.fixtures import UNITS, unpack_fixture

from structbench.core import Case, DeclaredFacts, Response, UnitsAnchor, validate
from structbench.datasets import von_mises_from_voigt
from structbench.solver.opencourant import (
    OpenCourantCaseConverter,
    OpenCourantInputReader,
    OpenCourantRunEvidenceReader,
)
from structbench.solver.opencourant._records import Animation
from structbench.solver.opencourant.anim import read_animation
from structbench.solver.opencourant.t01 import read_history
from structbench.validation.measures.taylor import taylor_outcome
from structbench.verification import Verdict
from structbench.verification.criteria import judge
from structbench.verification.measures import measure_case
from structbench.verification.results import DatasetMeasurements

#: Full revolution over a two-degree wedge.
_REVOLUTION = 2.0 * math.pi / math.sin(math.radians(2.0))
_INTERVAL = 2.0**-10  # [ms]
_FRAMES = range(1, 6)
#: The rod's mass [kg]: 40 mm long, 5 mm in radius.
_MASS = 8960.0 * math.pi * 0.005**2 * 0.040
#: ``T01``'s bytes before its first sample, and in each.
_HEADER, _SAMPLE = 816, 192
#: Where the kinetic energy, the mass and ``FNZ`` are in a sample.
_KINETIC, _WEDGE_MASS, _FNZ = 20, 36, 172
#: Where an animation file of this mesh holds its integer arrays.
_WALL_FACES, _NODE_IDS, _CELLS, _CELL_IDS = 3971, 17253, 18497, 27707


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


def test_the_first_frame_is_the_start_the_deck_states(converted: Case) -> None:
    """The rod starts 1 um above the wall, so no node has been stopped yet."""
    response = _response(converted)
    np.testing.assert_array_equal(response.time, np.arange(5) * _INTERVAL * 1e-3)
    velocity = response.node["velocity"][0]
    np.testing.assert_array_equal(velocity, [[0.0, -150.0]] * (5 * 33))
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
    # The file's xx, yy, zz and zx of element 1, in MPa: 1320.240, 1321.850,
    # 1028.329, and a shear that is not zero.
    stress = _response(converted).element["solid"]["stress"][-1]
    np.testing.assert_allclose(
        stress[0, :3], [1320.240e6, 1028.329e6, 1321.850e6], rtol=1e-6
    )
    assert np.abs(stress[:, 3]).max() == pytest.approx(129.6494e6)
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
    kinetic = 0.5 * _MASS * 150.0**2
    assert kinetic == pytest.approx(316.6725, rel=1e-6)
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
    assert value["response_magnitudes_plausible"] == pytest.approx(211.7409)
    assert value["initial_state_matches_input"] == 0.0
    assert value["reached_end_time"] == 1.0


def test_only_the_solvers_missing_version_fails_the_judge(
    converted: Case, source: Path
) -> None:
    """OpenCourant prints a commit and no version, which a dataset accepts as a gap."""
    facts = OpenCourantInputReader().read_input_facts(
        converted.metadata.source_deck or "", source_units=UNITS
    )
    declared = DeclaredFacts(
        unit_system=UNITS,
        anchors=(UnitsAnchor("density", 8960.0, 3, "material:1:density", "handbook"),),
        fields=frozenset(
            {
                *("node/displacement", "node/velocity", "node/acceleration"),
                *("solid/stress", "solid/effective_plastic_strain"),
                *("global/kinetic_energy", "global/internal_energy"),
                *("global/hourglass_energy", "global/total_energy"),
                *("global/plastic_dissipation", "global/external_work"),
                "global/reaction_force_2_wall",
            }
        ),
        discretisation="FEM",
        erosion=False,
        yield_table=((0.0, 10.0), (200e6, 5200e6)),
        material_family="copper_alloys",
    )
    run = OpenCourantRunEvidenceReader().read_run_evidence(source, source_units=UNITS)
    measured = measure_case(converted, facts, declared, case_id="tied_wedge", run=run)
    report = judge(DatasetMeasurements(None, None, "0", {}, (measured,)))
    row = {result.quantity: result for result in report.cases[0].results}

    for name, value in (
        ("initial_state_matches_input", 0.0),
        ("reached_end_time", 1.0),
    ):
        assert (row[name].verdict, row[name].value) == (Verdict.PASS, value)
    assert [n for n, r in row.items() if r.verdict is Verdict.FAIL] == [
        "solver_identity_complete"
    ]
    assert Counter(result.verdict for result in row.values()) == {
        Verdict.PASS: 19,
        Verdict.FAIL: 1,
        Verdict.NOT_APPLICABLE: 14,
        Verdict.NOT_ASSESSABLE: 32,
    }
    assert not [n for n, r in row.items() if r.reason == "source_unreadable"]

    pytest.importorskip("scipy")
    from structbench.datagen.preflight import step_verification

    for accepted, verdict in (((), "fail"), (("solver_identity_complete",), "pass")):
        pilot = SimpleNamespace(accepted_gaps=accepted)
        assert (
            step_verification(report, SimpleNamespace(pilot=pilot)).verdict == verdict
        )


def test_the_taylor_outcome_is_measurable(converted: Case) -> None:
    outcome = taylor_outcome(converted)
    assert outcome.length == pytest.approx(39.41371e-3, rel=1e-6)
    assert outcome.largest_radius == pytest.approx(5.682044e-3, rel=1e-6)
    assert outcome.lateral_radii[0] == pytest.approx(5.010926e-3, rel=1e-6)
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


def _set_history(path: Path, sample: int, at: int, value: float) -> None:
    data = bytearray(path.read_bytes())
    struct.pack_into(">f", data, _HEADER + sample * _SAMPLE + at, value)
    path.write_bytes(data)


def _rename_field(path: Path, name: str) -> None:
    """Hide a field from the reader under a name of the same length."""
    data, old = path.read_bytes(), name.encode()
    assert old in data
    path.write_bytes(data.replace(old, old[:-1] + b"~"))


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


def test_an_abort_that_only_the_listing_reports_is_refused(run_dir: Path) -> None:
    listing = run_dir / "tied_wedge_0001.out"
    _edit(listing, "     TOTAL NUMBER", "     USER BREAK \n     TOTAL NUMBER")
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


def _labels_reversed(cells: NDArray[np.int32], labels: NDArray[np.int32]) -> None:
    labels[:] = labels[::-1].copy()


def _two_labels_swapped(cells: NDArray[np.int32], labels: NDArray[np.int32]) -> None:
    labels[[40, 41]] = labels[[41, 40]]


def _cells_reversed(cells: NDArray[np.int32], labels: NDArray[np.int32]) -> None:
    cells[:] = cells[::-1].copy()


def _corners_turned(cells: NDArray[np.int32], labels: NDArray[np.int32]) -> None:
    cells[40] = cells[40, [1, 2, 3, 0, 5, 6, 7, 4]]


def _axis_cell_reversed(cells: NDArray[np.int32], labels: NDArray[np.int32]) -> None:
    cells[0] = cells[0, ::-1].copy()


@pytest.mark.parametrize(
    "permute",
    [
        _labels_reversed,
        _two_labels_swapped,
        _cells_reversed,
        _corners_turned,
        _axis_cell_reversed,
    ],
)
def test_an_element_that_is_not_the_decks_brick_is_refused(
    run_dir: Path, permute: Callable[[NDArray[np.int32], NDArray[np.int32]], None]
) -> None:
    path = run_dir / "tied_wedgeA003"
    data = bytearray(path.read_bytes())
    cells = np.frombuffer(data, ">i4", 128 * 8, _CELLS).reshape(128, 8)
    permute(cells, np.frombuffer(data, ">i4", 128, _CELL_IDS))
    path.write_bytes(data)
    with pytest.raises(ValueError, match="does not join the deck's nodes"):
        _convert(run_dir)


def test_a_node_the_deck_lacks_is_refused(run_dir: Path) -> None:
    """A fast one would hide faces that move apart, as the tolerance is relative."""
    path = run_dir / "tied_wedgeA003"
    frame = read_animation(path)
    old = frame.vectors["Velocity"]
    new = old.copy()
    _apart(*new[_rows(frame, (5, 9))])
    _overwrite(path, old, new)
    data = bytearray(path.read_bytes())
    # One corner of the wall's display face becomes a node of the model.
    np.frombuffer(data, ">i4", 8, _WALL_FACES)[:] = 297
    np.frombuffer(data, ">i4", 302, _NODE_IDS)[298] = 999
    for vectors in (6381, 10005, 13629):
        np.frombuffer(data, ">f4", 3, vectors + 298 * 12)[:] = 1e9
    path.write_bytes(data)
    assert 999 in read_animation(path).node_id
    with pytest.raises(ValueError, match="the deck's nodes and no others"):
        _convert(run_dir)


def test_a_rod_far_below_the_origin_converts(run_dir: Path, converted: Case) -> None:
    """Single precision is relative to the size of a coordinate, whatever its sign."""
    deck = run_dir / "tied_wedge_0000.rad"
    node = re.compile(r"^( +\d+(?: +-?\d\.\d{14}){2})( +\d+\.\d{14})$", re.M)
    text, n_nodes = node.subn(
        lambda row: f"{row[1]}{float(row[2]) - 1000.0:20.14f}", deck.read_text()
    )
    assert n_nodes == 297
    deck.write_text(text)
    _edit(deck, f"{-0.001:>20}\n", f"{-1000.001:>20}\n")
    for number in _FRAMES:
        path = run_dir / f"tied_wedgeA{number:03}"
        old = read_animation(path).coords
        _overwrite(path, old, old - [0.0, 0.0, 1000.0])
    low = _convert(run_dir)
    np.testing.assert_allclose(low.nodes.coords[:, 1].min(), -1.0, rtol=1e-12)
    np.testing.assert_array_equal(
        _response(low).node["displacement"], _response(converted).node["displacement"]
    )


def test_a_stress_that_overflows_is_refused(run_dir: Path) -> None:
    """The file's single precision holds 1e35 MPa, and the case's not 1e41 Pa."""
    path = run_dir / "tied_wedgeA003"
    old = read_animation(path).tensors["Stress"]
    new = old.copy()
    new[7, 0] = 1e35
    _overwrite(path, old, new)
    with pytest.raises(ValueError, match="stress overflows"):
        _convert(run_dir)


def test_a_wall_force_that_overflows_is_refused(run_dir: Path) -> None:
    _set_history(run_dir / "tied_wedgeT01", 4, _FNZ, -1e36)
    with pytest.raises(ValueError, match="reaction_force_2_wall overflows"):
        _convert(run_dir)


def test_a_deleted_element_is_refused(run_dir: Path) -> None:
    path = run_dir / "tied_wedgeA003"
    data = path.read_bytes()
    assert data.count(b"\1" * 128) == 1
    path.write_bytes(data.replace(b"\1" * 128, b"\1" * 127 + b"\0"))
    with pytest.raises(ValueError, match="intact"):
        _convert(run_dir)


def test_a_field_the_run_did_not_write_is_named(run_dir: Path) -> None:
    _rename_field(run_dir / "tied_wedgeA003", "Plastic Strain")
    with pytest.raises(ValueError, match="A003 does not hold .*Plastic Strain"):
        _convert(run_dir)


def _make_elastic(run_dir: Path) -> None:
    deck = run_dir / "tied_wedge_0000.rad"
    text, n_cards = re.subn(
        r"/MAT/PLAS_JOHNS/1\n((?:.*\n){4}.*0\.34).*\n(?:.*\n){6}",
        r"/MAT/ELAST/1\n\1\n",
        deck.read_text(),
    )
    assert n_cards == 1
    deck.write_text(text)


def test_an_elastic_run_needs_no_plastic_strain(run_dir: Path) -> None:
    _make_elastic(run_dir)
    assert "effective_plastic_strain" in _response(_convert(run_dir)).element["solid"]
    for number in _FRAMES:
        _rename_field(run_dir / f"tied_wedgeA{number:03}", "Plastic Strain")
    case = _convert(run_dir)
    assert case.materials[0].canonical_model == "linear_elastic"
    assert _response(case).element["solid"].keys() == {"stress"}


def test_a_run_needs_no_acceleration(run_dir: Path) -> None:
    for number in _FRAMES:
        _rename_field(run_dir / f"tied_wedgeA{number:03}", "Acceleration")
    assert _response(_convert(run_dir)).node.keys() == {"displacement", "velocity"}


@pytest.mark.parametrize("lacking", [{1}, {3}, {5}, {2, 3, 4, 5}])
@pytest.mark.parametrize("field", ["Acceleration", "Plastic Strain"])
def test_an_optional_field_in_only_some_frames_is_refused(
    run_dir: Path, field: str, lacking: set[int]
) -> None:
    _make_elastic(run_dir)
    for number in lacking:
        _rename_field(run_dir / f"tied_wedgeA{number:03}", field)
    with pytest.raises(ValueError, match=f"only some frames hold .*{field}"):
        _convert(run_dir)


# --- whose history it is ------------------------------------------------------

#: What ``T01`` starts with when the same rod starts on the wall, which has then
#: already stopped its face: the wedge's kinetic energy [mJ] and ``FNZ`` [g mm/ms].
_ON_WALL = {_KINETIC: 1731.4512939453125, _FNZ: -0.3664447069168091}


def test_a_history_of_a_rod_on_the_wall_is_refused(run_dir: Path) -> None:
    for at, value in _ON_WALL.items():
        _set_history(run_dir / "tied_wedgeT01", 0, at, value)
    with pytest.raises(ValueError, match="T01 starts with .* J of kinetic energy"):
        _convert(run_dir)


def test_a_rod_that_starts_on_the_wall_converts(run_dir: Path) -> None:
    _edit(run_dir / "tied_wedge_0000.rad", f"{-0.001:>20}\n", f"{0:>20}\n")
    for at, value in _ON_WALL.items():
        _set_history(run_dir / "tied_wedgeT01", 0, at, value)
    path = run_dir / "tied_wedgeA001"
    frame = read_animation(path)
    old = frame.vectors["Velocity"]
    moving = frame.coords[:, 2:] > 0.0
    _overwrite(path, old, old * moving)
    case = _convert(run_dir)
    velocity = _response(case).node["velocity"][0]
    np.testing.assert_array_equal(velocity[:, 1] == 0.0, case.nodes.coords[:, 1] == 0.0)
    # Half a layer of 32 carries no energy.
    kinetic = 0.5 * _MASS * 150.0**2 * (1.0 - 0.5 / 32)
    assert _response(case).globals_["kinetic_energy"][0] == pytest.approx(kinetic)


@pytest.mark.parametrize(
    ("at", "quantity"), [(_KINETIC, "J of kinetic energy"), (_WEDGE_MASS, "kg")]
)
@pytest.mark.parametrize("factor", [0.0, 0.9999, 1.0001])
def test_a_history_that_starts_unlike_the_rod_is_refused(
    run_dir: Path, at: int, quantity: str, factor: float
) -> None:
    path = run_dir / "tied_wedgeT01"
    (value,) = struct.unpack_from(">f", path.read_bytes(), _HEADER + at)
    _set_history(path, 0, at, value * factor)
    with pytest.raises(ValueError, match=f"T01 starts with .* {quantity}, but"):
        _convert(run_dir)


@pytest.mark.parametrize("labels", [(316, 656), (736,)], ids=["part", "wall"])
def test_a_history_of_another_part_or_wall_is_refused(
    run_dir: Path, labels: tuple[int, ...]
) -> None:
    path = run_dir / "tied_wedgeT01"
    data = bytearray(path.read_bytes())
    for at in labels:
        assert struct.unpack_from(">i", data, at) == (1,)
        struct.pack_into(">i", data, at, 7)
    path.write_bytes(data)
    history = read_history(path)
    assert 7 in {*history.parts, *history.walls}
    with pytest.raises(ValueError, match="T01 is not of the deck's rod"):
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


def test_a_decimal_clock_that_misses_its_last_frame_is_refused(run_dir: Path) -> None:
    """In single precision 0.2 is above 0.2, so 0.3 is less than 0.1 after it."""
    deck = run_dir / "tied_wedge_0000.rad"
    _edit(deck, "0.003910064697265625", "0.3")
    _edit(deck, "0.0 0.0009765625 0.00390625", "0.0 0.1 0.3")
    for k in range(5):
        _set_history(run_dir / "tied_wedgeT01", k, 4, 0.1 * k)
        _set_time(run_dir / f"tied_wedgeA{k + 1:03}", 0.1 * k)
    (run_dir / "tied_wedgeA005").unlink()
    assert _response(_convert(run_dir)).time[-1] == pytest.approx(0.3e-3)
    (run_dir / "tied_wedgeA004").unlink()
    with pytest.raises(ValueError, match="do not cover"):
        _convert(run_dir)


def test_frames_after_the_decks_end_are_refused(run_dir: Path) -> None:
    deck = run_dir / "tied_wedge_0000.rad"
    _edit(deck, "0.003910064697265625", repr(2 * _INTERVAL + 4 * 2.0**-20))
    _edit(deck, "0.0 0.0009765625 0.00390625", "0.0 0.0009765625 0.001953125")
    with pytest.raises(ValueError, match="do not cover"):
        _convert(run_dir)
    for number in (4, 5):
        (run_dir / f"tied_wedgeA{number:03}").unlink()
    assert len(_response(_convert(run_dir)).time) == 3


@pytest.mark.parametrize("intervals", [5.0, 5.3])
def test_one_frame_long_after_the_end_is_refused(
    run_dir: Path, intervals: float
) -> None:
    last = run_dir / "tied_wedgeA006"
    last.write_bytes((run_dir / "tied_wedgeA005").read_bytes())
    _set_time(last, intervals * _INTERVAL)
    with pytest.raises(ValueError, match="do not cover"):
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
    wall = "reaction_force_2_wall"
    for name, values in fine.globals_.items():
        if name != wall:
            np.testing.assert_array_equal(coarse.globals_[name], values[::2])
    # The force is the mean between frames, so only its impulse stays the same.
    pushed = [np.trapezoid(r.globals_[wall], r.time) for r in (coarse, fine)]
    assert pushed[0] == pytest.approx(pushed[1])


@pytest.mark.parametrize("ratio", [5, 10])
def test_a_finer_history_keeps_the_walls_impulse(
    run_dir: Path, converted: Case, ratio: int
) -> None:
    """The wall pushes in the last of the finer samples before each frame."""
    path = run_dir / "tied_wedgeT01"
    on_wall = read_history(path).walls[1][:, 2] * _REVOLUTION * 1e-3  # [N s]
    data = path.read_bytes()
    finer = []
    for k in range(4):
        sample = bytearray(data[_HEADER + k * _SAMPLE :][:_SAMPLE])
        for i in range(ratio):
            struct.pack_into(">f", sample, 4, (k + i / ratio) * _INTERVAL)
            finer.append(bytes(sample))
    path.write_bytes(b"".join([data[:_HEADER], *finer, data[-_SAMPLE:]]))
    assert len(read_history(path).time) == 4 * ratio + 1
    _edit(
        run_dir / "tied_wedge_0000.rad",
        "/TFILE\n0.0009765625\n",
        f"/TFILE\n{_INTERVAL / ratio!r}\n",
    )
    response = _response(_convert(run_dir))
    force = response.globals_["reaction_force_2_wall"]
    pushed = np.trapezoid(force, response.time)
    assert pushed == pytest.approx(on_wall[0] - on_wall[-1], rel=1e-6)
    np.testing.assert_array_equal(
        force, _response(converted).globals_["reaction_force_2_wall"]
    )
