"""The offline CalculiX readers on a tied wedge (ADR-0081/0082, Phase 4A).

``tied_wedge`` is real CalculiX 2.24 output: a 4x32 copper rod at 150 m/s,
three output frames 1 us apart. Its ``.frd`` and ``.dat`` are gzipped to stay
small. ``truncated_sigsegv`` is that run cut off mid-line. ``exit0_error`` is a
real failed run with the end line added that an exit-0 failure would print.
"""

from __future__ import annotations

import gzip
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from structbench.core import (
    Case,
    DeclaredFacts,
    EvidenceRequestAudit,
    InputFacts,
    RunEvidence,
    SolverIdentity,
    read_case,
    write_case,
)
from structbench.solvers.calculix import (
    CalculiXCaseConverter,
    CalculiXInputReader,
    CalculiXRunEvidenceReader,
)
from structbench.solvers.calculix.dat import PrintedResults, read_dat
from structbench.solvers.calculix.frd import read_frd
from structbench.validation.measures.taylor import taylor_outcome
from structbench.verification.measures import measure_case

_FIXTURES = Path(__file__).parents[1] / "fixtures" / "calculix"
_DECK = (_FIXTURES / "tied_wedge" / "tied_wedge.inp").read_text()
_UNITS = "g-mm-ms"
#: Full revolution over a two-degree wedge.
_REVOLUTION = 2.0 * math.pi / math.sin(math.radians(2.0))


def _unpack(name: str, into: Path) -> Path:
    """Copy a fixture run to ``into``, with its gzipped files expanded."""
    target = into / name
    target.mkdir()
    for source in (_FIXTURES / name).iterdir():
        if source.suffix == ".gz":
            (target / source.stem).write_bytes(gzip.decompress(source.read_bytes()))
        else:
            shutil.copy(source, target)
    return target


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return _unpack("tied_wedge", tmp_path)


def _edit(path: Path, old: str, new: str, count: int = -1) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, count))


def _facts(deck: str = _DECK) -> InputFacts:
    return CalculiXInputReader().read_input_facts(deck, source_units=_UNITS)


def _evidence(case_dir: Path, **options: bool) -> RunEvidence:
    return CalculiXRunEvidenceReader().read_run_evidence(
        case_dir, source_units=_UNITS, **options
    )


def _convert(case_dir: Path) -> Case:
    return CalculiXCaseConverter().convert_to_case(
        case_dir, source_units=_UNITS, dimension=2, case_id=case_dir.name
    )


# --- the deck -----------------------------------------------------------------


def test_the_deck_establishes_an_axisymmetric_explicit_impact() -> None:
    facts = _facts()
    assert facts.solver == "calculix"
    assert (facts.dimension, facts.plane_strain) == (2, False)
    assert facts.time_integration == "explicit"
    assert facts.end_time == pytest.approx(3e-6)
    assert facts.contact_defined is True
    assert facts.prescribed_motion_defined is False
    assert facts.erosion_enabled is False
    assert facts.rigid_planes == ()
    assert facts.other_termination_criteria == frozenset()
    assert facts.unparsable == frozenset()
    # A step above the stable one makes CalculiX scale mass; the deck cannot say.
    assert facts.mass_scaling_enabled is None


def test_the_wall_is_neither_a_part_nor_a_material() -> None:
    facts = _facts()
    (part,), (material,) = facts.parts, facts.materials
    assert (part.discretisation, part.under_integrated) == ("solid", False)
    assert part.material_id == material.material_id
    assert material.canonical_model == "elastic_plastic_isotropic"
    assert material.density == pytest.approx(8960.0)
    assert material.youngs_modulus == pytest.approx(124e9)
    assert material.shear_modulus == pytest.approx(124e9 / 2.68)
    assert material.yield_table is not None
    assert material.yield_table[0] == (0.0, 10.0)
    assert material.yield_table[1] == pytest.approx((200e6, 5200e6))


def test_one_plastic_row_is_perfect_plasticity_and_none_is_elastic() -> None:
    flat = re.sub(r"(\*PLASTIC\n[^\n]+\n)[^\n*]+\n", r"\1", _DECK)
    table = _facts(flat).materials[0].yield_table
    assert table is not None
    assert (table[0], table[1]) == ((0.0, 1.0), pytest.approx((200e6, 200e6)))
    elastic = re.sub(r"\*PLASTIC\n[^\n]+\n[^\n*]+\n", "", _DECK)
    assert _facts(elastic).materials[0].canonical_model == "linear_elastic"


def test_the_initial_velocity_is_stated_on_the_2d_mesh() -> None:
    state = _facts().initial_state
    assert state is not None and state.velocity is not None
    ((nodes, dof, value),) = state.velocity
    assert (len(nodes), dof, value) == (5 * 33, 2, pytest.approx(-150.0))
    assert state.hardening == ()


def test_a_generated_set_reads_like_a_listed_one() -> None:
    generated = re.sub(
        r"\*NSET, NSET=ROD_NODES\n[^*]+",
        "*NSET, NSET=ROD_NODES, GENERATE\n1, 297, 1\n",
        _DECK,
    )
    assert generated != _DECK
    assert _facts(generated) == _facts()


@pytest.mark.parametrize("kind", ["CAX4", "CAX4R", "CPE4", "C3D8", "C3D8R", "C3D10"])
def test_an_unsupported_element_type_is_refused(kind: str) -> None:
    facts = _facts(_DECK.replace("TYPE=C3D8I", f"TYPE={kind}"))
    assert f"unsupported_element_type:{kind}" in facts.unparsable
    assert facts.dimension is None and facts.parts == ()
    assert facts.evidence_request_audit == EvidenceRequestAudit.unsupported()


def test_a_planar_axisymmetric_deck_is_refused() -> None:
    facts = _facts(
        "*NODE\n1, 0, 0\n2, 1, 0\n3, 1, 1\n4, 0, 1\n"
        "*ELEMENT, TYPE=CAX4, ELSET=ROD\n1, 1, 2, 3, 4\n"
        "*MATERIAL, NAME=CU\n*ELASTIC\n124000, 0.34\n*DENSITY\n8.96e-3\n"
        "*SOLID SECTION, ELSET=ROD, MATERIAL=CU\n"
        "*STEP\n*DYNAMIC, EXPLICIT, DIRECT\n1e-5, 1e-3\n*END STEP\n"
    )
    assert facts.unparsable == {"unsupported_element_type:CAX4"}
    assert facts.evidence_request_audit == EvidenceRequestAudit.unsupported()


def test_faces_that_are_not_a_symmetric_wedge_are_refused() -> None:
    facts = _facts(_DECK.replace("\n9, 4.999238476, 0.08", "\n9, 4.999238476, 0.09"))
    assert facts.unparsable == {"unsupported_deck_shape"}
    assert facts.dimension is None


def test_an_include_hides_the_input() -> None:
    facts = _facts("*INCLUDE, INPUT=mesh.inp\n" + _DECK)
    assert facts.unparsable == {"include"}
    assert facts.evidence_request_audit == EvidenceRequestAudit.unassessed_input()
    assert facts.initial_state is not None
    assert facts.initial_state.velocity is None
    assert facts.initial_state.hardening is None


def test_a_card_the_reader_does_not_know_is_named() -> None:
    facts = _facts(_DECK.replace("*END STEP", "*MODEL CHANGE, REMOVE\n*END STEP"))
    assert facts.unparsable == {"unread_card:MODELCHANGE"}
    assert facts.erosion_enabled is None


def test_initial_conditions_the_2d_case_cannot_state_are_refused() -> None:
    for row in ("ROD_NODES, 1, -150.0", "FMINUS, 3, -150.0"):  # sideways, one face
        facts = _facts(_DECK.replace("ROD_NODES, 3, -150.0", row))
        assert facts.unparsable == {"initial_velocity"}
        assert facts.initial_state is not None
        assert facts.initial_state.velocity is None
    strained = _facts(
        _DECK.replace(
            "*STEP,",
            "*INITIAL CONDITIONS, TYPE=PLASTIC STRAIN\n1, 1, 0.01, 0, 0, 0, 0, 0\n"
            "*STEP,",
        )
    )
    assert strained.unparsable == {"initial_condition:PLASTICSTRAIN"}
    assert strained.initial_state is not None
    assert strained.initial_state.hardening is None


def test_an_increment_limit_below_the_end_time_is_a_criterion() -> None:
    facts = _facts(_DECK.replace("INC=4000000", "INC=100"))
    assert facts.other_termination_criteria == {"step_limit"}


# --- the output request audit -------------------------------------------------


def test_the_deck_requests_all_the_evidence() -> None:
    audit = _facts().evidence_request_audit
    assert audit is not None
    assert (audit.status, audit.missing) == ("checked", frozenset())


@pytest.mark.parametrize(
    ("old", "new", "missing"),
    [
        ("EXPLICIT, DIRECT", "EXPLICIT", "step:direct"),
        ("*NODE FILE,", "*NODE FILE, TIME POINTS=T,", "step:no_time_points"),
        ("U, V, A", "V, A", "node_file:u"),
        ("U, V, A", "U, A", "node_file:v"),
        ("U, V, A", "U, V", "node_file:a"),
        ("S, PEEQ", "PEEQ", "el_print:s"),
        ("S, PEEQ", "S", "el_print:peeq"),
        ("ELSE, ELKE", "EVOL", "el_print:energy"),
        ("FILE, FREQUENCY=221", "FILE, FREQUENCY=9", "output:matched_frequency"),
        ("\nRF\n", "\nU\n", "wall:reaction"),
        ("284, 1, -1.0", "284, 1, 1.0", "equation:face_ties"),
        ("284, 3, -1.0", "284, 3, 1.0", "equation:face_ties"),
    ],
)
def test_a_request_the_deck_lacks_is_named(old: str, new: str, missing: str) -> None:
    assert old in _DECK
    audit = _facts(_DECK.replace(old, new)).evidence_request_audit
    assert audit is not None
    assert (audit.status, audit.missing) == ("checked", {missing})


def test_an_implicit_deck_has_no_audit() -> None:
    facts = _facts(_DECK.replace("*DYNAMIC, EXPLICIT, DIRECT", "*DYNAMIC, DIRECT"))
    assert facts.time_integration == "implicit"
    assert facts.evidence_request_audit == EvidenceRequestAudit.unsupported()


# --- the run record -----------------------------------------------------------


def test_a_finished_run_is_identified_and_normal(run_dir: Path) -> None:
    run = _evidence(run_dir)
    assert run.identity == SolverIdentity(
        "calculix", version="2.24", parallel_layout="omp:1"
    )
    assert run.termination is not None
    (end,) = run.termination
    assert (end.status, end.criterion) == ("normal", "end_time")
    assert end.final_time == pytest.approx(3e-6)
    assert (run.n_errors, run.n_warnings) == (0, 0)
    assert run.unparsable == frozenset()


def test_the_ledger_is_the_full_rod_and_closes(run_dir: Path) -> None:
    ledger = _evidence(run_dir).ledger
    assert ledger is not None and ledger.solver_total is not None
    rod_mass = 8960.0 * math.pi * 0.005**2 * 0.040
    start = 0.5 * rod_mass * 150.0**2
    assert ledger.time == pytest.approx([0.0, 1e-6, 2e-6, 3e-6])
    assert ledger.terms["kinetic"][0] == pytest.approx(start, rel=1e-6)
    assert ledger.solver_total[0] == ledger.terms["kinetic"][0]
    # 1680.914 mJ is the kinetic energy the log prints for the wedge at 1 us.
    assert ledger.terms["kinetic"][1] == pytest.approx(
        1680.914e-3 * _REVOLUTION, rel=1e-6
    )
    assert "plastic_dissipation" not in ledger.terms
    assert "zero_energy_mode" not in ledger.terms
    for frame, total in enumerate(ledger.solver_total):
        summed = sum(s * ledger.terms[k][frame] for k, s in ledger.identity.items())
        assert summed == pytest.approx(total, rel=1e-6)


def test_damping_and_friction_enter_the_ledger(run_dir: Path) -> None:
    log = run_dir / "runner.log"
    plain = _evidence(run_dir).ledger
    _edit(log, "damping forces = 0.000000e+00", "damping forces = -1.000000e+01")
    _edit(log, "due to friction = 0.000000e+00", "due to friction = 5.000000e+00")
    ledger = _evidence(run_dir).ledger
    assert plain is not None and plain.solver_total is not None
    assert ledger is not None and ledger.solver_total is not None
    unit = 1e-3 * _REVOLUTION
    assert ledger.terms["damping"][1] == pytest.approx(10.0 * unit)
    assert ledger.terms["contact"][1] - plain.terms["contact"][1] == pytest.approx(
        5.0 * unit
    )
    assert ledger.solver_total[1] - plain.solver_total[1] == pytest.approx(10.0 * unit)


def test_energy_added_by_mass_scaling_has_no_ledger(run_dir: Path) -> None:
    _edit(
        run_dir / "runner.log",
        " energy increase",
        " artificial energy due to selective mass scaling = 1.000000e+00\n"
        " energy increase",
    )
    run = _evidence(run_dir)
    assert run.ledger is None
    assert run.unparsable == {"energy_ledger"}


def test_a_value_cut_off_mid_write_is_not_read(run_dir: Path) -> None:
    log = run_dir / "runner.log"
    text = log.read_text()
    log.write_text(text[: text.rindex(" total energy  = 1.7") + 20])
    ledger = _evidence(run_dir).ledger
    assert ledger is not None and len(ledger.time) == 3


def test_the_ledger_is_optional_and_needs_the_deck(run_dir: Path) -> None:
    (run_dir / "tied_wedge.inp").unlink()
    fast = _evidence(run_dir, include_ledger=False)
    assert fast.ledger is None and fast.unparsable == frozenset()
    assert fast.termination is not None and fast.termination[0].status == "normal"
    assert _evidence(run_dir).unparsable == {"energy_ledger"}


def test_only_an_archived_run_may_lack_its_field_file(run_dir: Path) -> None:
    (run_dir / "tied_wedge.frd").unlink()
    archived = _evidence(run_dir, archived=True).termination
    live = _evidence(run_dir).termination
    assert archived is not None and archived[0].status == "normal"
    assert live is not None and live[0].status == "none"


def test_a_finished_log_with_a_cut_field_file_is_not_normal(run_dir: Path) -> None:
    frd = run_dir / "tied_wedge.frd"
    frd.write_bytes(frd.read_bytes()[:-20])
    end = _evidence(run_dir).termination
    assert end is not None and end[0].status == "none"


def test_a_killed_run_has_no_termination_statement(tmp_path: Path) -> None:
    case_dir = _unpack("truncated_sigsegv", tmp_path)
    shutil.copy(
        _FIXTURES / "tied_wedge" / "tied_wedge.inp", case_dir / f"{case_dir.name}.inp"
    )
    run = _evidence(case_dir)
    assert run.termination is not None
    assert run.termination[0].status == "none"
    assert run.termination[0].criterion is None
    assert run.termination[0].final_time == pytest.approx(1e-6)
    assert run.n_errors == 0
    assert run.ledger is not None and len(run.ledger.time) == 2
    with pytest.raises(ValueError, match="cut off"):
        read_frd(case_dir / f"{case_dir.name}.frd", np.array([1, 2]))


def test_an_error_in_a_log_that_finished_is_an_error(tmp_path: Path) -> None:
    run = _evidence(_unpack("exit0_error", tmp_path), archived=True)
    assert run.termination is not None
    assert run.termination[0].status == "error"
    assert run.n_errors == 1


def test_a_directory_without_a_log_establishes_nothing(tmp_path: Path) -> None:
    assert _evidence(tmp_path) == RunEvidence()


# --- the field file -----------------------------------------------------------

_ROW = " -1         1 1.00000E+00 2.00000E+00 3.00000E+00\n"


def _frd(
    row: str = _ROW, header: str = "  100CL  101 1.00000E-03", tail: str = " 9999\n"
) -> str:
    blocks = "".join(
        f"{header}           1                     1    1           1\n"
        f" -4  {name}        4    1\n -5  D1          1    2    1    0\n{row} -3\n"
        for name in ("DISP", "VELO", "ACCE")
    )
    return f"    1C\n    2C\n{_ROW} -3\n{blocks}{tail}"


def _read_one_node(path: Path, text: str) -> tuple[float, list[float]]:
    path.write_text(text)
    time, fields = read_frd(path, np.array([1]))
    return float(time[0]), fields["acceleration"][0, 0].tolist()


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ("-1.23456E+00-2.34567E-01-3.45678E+02", [-1.23456, -0.234567, -345.678]),
        ("-1.23456E-100-2.34567E-01 3.45678E+02", [-1.23456e-100, -0.234567, 345.678]),
        (
            "-1.23456E+001.23456E-100-3.45678E-101",
            [-1.23456, 1.23456e-100, -3.45678e-101],
        ),
    ],
)
def test_glued_values_are_split(
    tmp_path: Path, values: str, expected: list[float]
) -> None:
    text = _frd(row=f" -1         1{values}\n")
    assert _read_one_node(tmp_path / "a.frd", text)[1] == expected


def test_a_frame_counter_glued_to_its_key_leaves_the_time(tmp_path: Path) -> None:
    text = _frd(header="  100CL10100 9.99900E-01")
    assert _read_one_node(tmp_path / "a.frd", text)[0] == 0.9999


@pytest.mark.parametrize(
    "text",
    [
        _frd(row=" -1         1************ 2.00000E+00 3.00000E+00\n"),
        _frd(row=" -1         1         NaN 2.00000E+00 3.00000E+00\n"),
        _frd(row=" -1         1    Infinity 2.00000E+00 3.00000E+00\n"),
        _frd(row=" -1         1 1.00000E+00 2.00000E+00\n"),
        _frd(row=_ROW.replace("  1 ", "  2 ")),
        _frd(tail=""),
        _frd().replace("ACCE", "STRE"),
    ],
    ids=["stars", "nan", "inf", "short", "no-node", "no-end-mark", "no-acceleration"],
)
def test_a_field_file_with_a_gap_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError):
        _read_one_node(tmp_path / "a.frd", text)


# --- the print file -----------------------------------------------------------


def _dat(
    *times: str,
    point: str = " 3.000000E+00 4.000000E+00 5.000000E+00 6.000000E+00 7.000000E+00"
    " 8.000000E+00",
) -> str:
    """One element with two integration points, in CalculiX's own layout."""
    first = " 1.000000E+00 2.000000E+00 3.000000E+00 4.000000E+00 5.000000E+00"
    return "".join(
        "\n                                INCREMENT *****\n\n\n"
        " stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set ROD and time "
        f" {time}\n\n         7   1{first} 6.000000E+00\n         7   2{point}\n\n"
        " equivalent plastic strain (elem, integ.pnt.,pe)for set ROD and time "
        f" {time}\n\n         7   1 1.000000E-01\n         7   2 3.000000E-01\n\n"
        f" forces (fx,fy,fz) for set WALL and time  {time}\n\n"
        "         9 9.000000E+00 9.000000E+00 9.000000E+00\n\n"
        f" total force (fx,fy,fz) for set WALL and time  {time}\n\n"
        "        1.000000E+00 2.000000E+00 3.000000E+00\n"
        for time in times
    )


def _read_one_element(path: Path, text: str) -> PrintedResults:
    path.write_text(text)
    return read_dat(path, np.array([7]), np.array([2]), "set WALL")


def test_print_blocks_are_keyed_by_time_and_averaged(tmp_path: Path) -> None:
    text = _dat("0.1000000E-02", "0.2000000E-02")
    printed = _read_one_element(tmp_path / "a.dat", text)
    assert printed.time.tolist() == [0.001, 0.002]
    # Printed as xx yy zz xy xz yz; stored as xx yy zz xy yz zx.
    np.testing.assert_allclose(printed.stress[1, 0], [2, 3, 4, 5, 7, 6])
    np.testing.assert_allclose(printed.plastic_strain, [[0.2], [0.2]])
    np.testing.assert_allclose(printed.reaction, [[1, 2, 3], [1, 2, 3]])


@pytest.mark.parametrize(
    "text",
    [
        _dat("0.1000000E-02", point=" *************" * 6),
        _dat("0.1000000E-02", point="           NaN" * 6),
        _dat("0.1000000E-02", point=" 1.000000E+00"),
        _dat("0.1000000E-02").replace("         7   2 3.000000E-01\n", ""),
        _dat("0.1000000E-02")[:-1],
        _dat("0.1000000E-02").rsplit(" total force", 1)[0],
        _dat("0.2000000E-02", "0.1000000E-02"),
        "",
    ],
    ids=["stars", "nan", "short", "no-point", "cut", "no-force", "backwards", "empty"],
)
def test_a_print_file_with_a_gap_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError):
        _read_one_element(tmp_path / "a.dat", text)


# --- the case -----------------------------------------------------------------


@pytest.fixture(scope="module")
def converted(tmp_path_factory: pytest.TempPathFactory) -> Case:
    return _convert(_unpack("tied_wedge", tmp_path_factory.mktemp("converted")))


def test_the_case_is_the_front_face_in_r_z(converted: Case) -> None:
    coords, block = converted.nodes.coords, converted.elements["solid"]
    assert (converted.metadata.dimension, coords.shape) == (2, (5 * 33, 2))
    assert coords.min() == 0.0
    np.testing.assert_allclose(coords.max(axis=0), [0.005, 0.040], rtol=1e-6)
    assert block.connectivity.shape == (4 * 32, 4)
    corners = coords[block.connectivity]
    np.testing.assert_allclose(
        corners - corners[:, :1],
        np.broadcast_to(
            np.array([[0, 0], [1.25, 0], [1.25, 1.25], [0, 1.25]]) * 1e-3, corners.shape
        ),
        atol=1e-9,
    )
    provenance = converted.metadata.provenance
    assert provenance is not None
    assert (provenance.solver_name, provenance.solver_version) == ("CalculiX", "2.24")


def test_the_first_frame_is_the_stated_initial_state(converted: Case) -> None:
    response = converted.response
    assert response is not None
    np.testing.assert_allclose(response.time, [0.0, 1e-6, 2e-6, 3e-6])
    np.testing.assert_array_equal(
        response.node["velocity"][0], np.tile([0.0, -150.0], (5 * 33, 1))
    )
    for name in ("displacement", "acceleration"):
        assert not response.node[name][0].any()
    for values in response.element["solid"].values():
        assert not values[0].any()


def test_the_response_is_cylindrical_si_for_the_whole_rod(converted: Case) -> None:
    response = converted.response
    assert response is not None
    # The top is still in free flight: 150 m/s down for 1 us.
    top = converted.nodes.coords[:, 1] > 0.039
    np.testing.assert_allclose(
        response.node["displacement"][1, top],
        np.tile([0.0, -150e-6], (top.sum(), 1)),
        atol=1e-9,
    )
    axis = converted.nodes.coords[:, 0] == 0.0
    assert not response.node["displacement"][:, axis, 0].any()
    # Node 8 prints an x displacement of 0.162889 mm on a face 1 degree off x.
    assert response.node["displacement"][1, converted.nodes.node_id == 8, 0] == (
        pytest.approx(0.162889e-3 / math.cos(math.radians(1.0)), rel=1e-5)
    )
    # The means of what element 1 prints at its two points, in MPa.
    rr, zz, hoop = -2997.8790, -2847.9900, -2997.8780
    rz = (-101.6653 - 17.34601) / 2.0
    np.testing.assert_allclose(
        response.element["solid"]["stress"][1, 0],
        np.array([rr, zz, hoop, rz, 0.0, 0.0]) * 1e6,
        rtol=1e-6,
    )
    # The wall carries 2051.226 N on the wedge at 1 us.
    assert response.globals_["reaction_force_2_wall"][1] == pytest.approx(
        2051.226 * _REVOLUTION, rel=1e-6
    )


def test_the_case_survives_storage(converted: Case, tmp_path: Path) -> None:
    write_case(converted, tmp_path / "case.h5")
    stored = read_case(tmp_path / "case.h5")
    assert stored.response is not None and converted.response is not None
    np.testing.assert_array_equal(stored.nodes.coords, converted.nodes.coords)
    for name, values in converted.response.node.items():
        np.testing.assert_array_equal(stored.response.node[name], values)
    assert stored.materials[0].source_params["density"] == pytest.approx(8960.0)
    assert stored.materials[0].canonical_model == "elastic_plastic_isotropic"
    assert _facts(stored.metadata.source_deck or "") == _facts()


def test_the_verifier_accepts_the_case(converted: Case, run_dir: Path) -> None:
    measured = measure_case(
        converted,
        _facts(),
        DeclaredFacts(unit_system=_UNITS),
        case_id="tied_wedge",
        run=_evidence(run_dir),
    )
    value = {row.quantity: row.value for row in measured.measurements}
    for name in (
        "elements_without_input_part",
        "energy_gain_max",
        "initial_state_matches_input",
        "input_requests_required_evidence",
        "nonfinite_count",
        "solver_error_count",
        "state_variable_decrease_max",
    ):
        assert value[name] == 0, name
    assert value["terminated_normally"] == value["reached_end_time"] == 1
    assert value["stored_globals_match_ledger"] == pytest.approx(0.0, abs=1e-5)
    assert value["yield_ratio_max"] == pytest.approx(1.0, abs=1e-3)
    # The penalty contact takes 1.1 % of the energy in the first microsecond.
    assert value["energy_loss_max"] == pytest.approx(0.0112, abs=1e-3)
    assert value["energy_residual_final"] == pytest.approx(0.0, abs=0.02)


def test_the_taylor_outcome_is_measurable(converted: Case) -> None:
    outcome = taylor_outcome(converted)
    assert outcome.length == pytest.approx(0.040 - 150.0 * 3e-6, rel=5e-3)
    assert outcome.largest_radius > 0.005


def test_conversion_only_reads(run_dir: Path) -> None:
    before = {p.name: p.stat().st_mtime_ns for p in run_dir.iterdir()}
    _convert(run_dir)
    assert {p.name: p.stat().st_mtime_ns for p in run_dir.iterdir()} == before


@pytest.mark.parametrize(
    "missing", ["tied_wedge.inp", "tied_wedge.frd", "tied_wedge.dat", "runner.log"]
)
def test_a_run_needs_all_four_files(run_dir: Path, missing: str) -> None:
    converter = CalculiXCaseConverter()
    assert converter.is_convertible(run_dir)
    assert converter.is_convertible(run_dir, "tied_wedge")
    (run_dir / missing).unlink()
    assert not converter.is_convertible(run_dir)


def test_shear_out_of_the_plane_is_refused_above_the_limit(run_dir: Path) -> None:
    dat = run_dir / "tied_wedge.dat"
    # Two integration points, so the element's mean is half of either value.
    old = "-2.870317E+03 -7.428087E-14"
    _edit(dat, old, "-2.870317E+03  1.900000E-03", 1)
    _convert(run_dir)
    _edit(dat, "-2.870317E+03  1.900000E-03", "-2.870317E+03  2.100000E-03", 1)
    with pytest.raises(ValueError, match="shear"):
        _convert(run_dir)


def test_file_clocks_may_differ_only_by_rounding(run_dir: Path) -> None:
    dat = run_dir / "tied_wedge.dat"
    _edit(dat, "0.1000000E-02", "0.1000010E-02")
    _convert(run_dir)
    _edit(dat, "0.1000010E-02", "0.1000100E-02")
    with pytest.raises(ValueError, match="times disagree"):
        _convert(run_dir)


def test_wall_force_may_come_from_the_contact_print(
    run_dir: Path, converted: Case
) -> None:
    """Text as CalculiX 2.24 prints it for ``*CONTACT PRINT`` with ``CF``."""
    surfaces = "ROD_SURF, MASTER=WALL_SURF"
    _edit(
        run_dir / "tied_wedge.inp",
        "*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY=221\nRF",
        f"*CONTACT PRINT, SLAVE={surfaces}, FREQUENCY=221\nCF",
    )
    dat = run_dir / "tied_wedge.dat"
    text, count = re.subn(
        r" total force \(fx,fy,fz\) for set WALL_NODES and time  (\S+)\n\n"
        r" +(\S+ +\S+ +\S+)\n",
        r" statistics for slave set ROD_SURF, master set WALL_SURF and time  \1\n\n"
        r"   total surface force (fx,fy,fz) and moment about the origin (mx,my,mz)\n\n"
        r"    \2  0.000000E+00  0.000000E+00  0.000000E+00\n\n"
        r"   center of gravity and mean normal\n\n              NaN           NaN\n",
        dat.read_text(),
    )
    assert count == 3
    dat.write_text(text)
    audit = _facts((run_dir / "tied_wedge.inp").read_text()).evidence_request_audit
    assert audit is not None and audit.missing == frozenset()
    response = _convert(run_dir).response
    assert response is not None and converted.response is not None
    np.testing.assert_array_equal(
        response.globals_["reaction_force_2_wall"],
        converted.response.globals_["reaction_force_2_wall"],
    )


def test_a_last_frame_off_the_interval_is_dropped(run_dir: Path) -> None:
    _edit(run_dir / "tied_wedge.frd", " 3.00000E-03  ", " 2.50000E-03  ")
    _edit(run_dir / "tied_wedge.dat", "0.3000000E-02", "0.2500000E-02")
    _edit(run_dir / "runner.log", "time=3.000000e-03", "time=2.500000e-03")
    response = _convert(run_dir).response
    assert response is not None
    np.testing.assert_allclose(response.time, [0.0, 1e-6, 2e-6])
    assert {len(v) for v in response.globals_.values()} == {3}


@pytest.mark.parametrize(
    "moved",
    [
        # Nodes 2 and 3 are one tied pair: one moves outward, or both turn.
        {3: " 9.99848E+01 1.74524E+00"},
        {2: " 1.74524E+00 9.99848E+01", 3: "-1.74524E+00 9.99848E+01"},
    ],
    ids=["apart", "swirl"],
)
def test_a_response_that_is_not_axisymmetric_is_refused(
    run_dir: Path, moved: dict[int, str]
) -> None:
    frd = run_dir / "tied_wedge.frd"
    head, mark, velocity = frd.read_text().partition(" -4  VELO")
    for node, in_plane in moved.items():
        velocity = re.sub(
            rf"( -1 {{9}}{node}).{{24}}", rf"\g<1>{in_plane}", velocity, count=1
        )
    frd.write_text(head + mark + velocity)
    with pytest.raises(ValueError, match="axisymmetric"):
        _convert(run_dir)


def test_a_run_that_cannot_become_a_case_is_refused(run_dir: Path) -> None:
    with pytest.raises(ValueError, match="2D"):
        CalculiXCaseConverter().convert_to_case(
            run_dir, source_units=_UNITS, dimension=3, case_id="tied_wedge"
        )
    log = (run_dir / "runner.log").read_text()
    (run_dir / "runner.log").write_text(log + " *ERROR in nonlingeo\n")
    with pytest.raises(ValueError, match="normal end"):
        _convert(run_dir)
    (run_dir / "runner.log").write_text(log)
    _edit(run_dir / "tied_wedge.inp", "TYPE=C3D8I", "TYPE=C3D8R")
    with pytest.raises(ValueError, match="unsupported_element_type:C3D8R"):
        _convert(run_dir)
