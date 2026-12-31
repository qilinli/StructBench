"""OpenCourant bound through ``bound_solvers`` and ``solver_for``.

Each capability has its own test file. Here they are reached through the bound
solver, on the real run ``tied_wedge``. No OpenCourant binary is needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.solver.opencourant.fixtures import UNITS, unpack_fixture

from structbench.solver import DirectReadSolver, bound_solvers, solver_for
from structbench.solver.opencourant import opencourant_solver

_CAPABILITIES = (
    *("template", "deck_writer", "input_reader", "runner"),
    *("evidence_reader", "converter", "conformance", "archiver"),
)


@pytest.fixture
def solver() -> DirectReadSolver:
    found = solver_for("opencourant")
    assert found is not None
    return found


def test_opencourant_is_an_experimental_direct_read_solver() -> None:
    solver = opencourant_solver()
    assert isinstance(solver, DirectReadSolver)
    assert (solver.name, solver.display_name) == ("opencourant", "OpenCourant")
    assert solver.aliases == ("openradioss",)
    assert solver.status == "experimental"
    assert solver.deck_extension == ".rad"
    assert solver.deck_filename("c01") == "c01_0000.rad"
    assert not hasattr(solver, "exporter")


def test_bound_solvers_include_opencourant() -> None:
    assert {s.name for s in bound_solvers()} >= {"lsdyna", "abaqus", "opencourant"}


def test_every_datagen_port_is_wired() -> None:
    solver = opencourant_solver()
    for name in _CAPABILITIES:
        assert getattr(solver, name) is not None, name
    assert solver.template.example_name == "opencourant_copper_rod"


@pytest.mark.parametrize(
    "name", ["opencourant", "OpenCourant", "openradioss", "OpenRadioss"]
)
def test_solver_for_resolves_opencourant(solver: DirectReadSolver, name: str) -> None:
    assert solver_for(name) is solver


def test_commercial_radioss_is_not_opencourant() -> None:
    assert solver_for("radioss") is None


def test_every_reader_names_the_solver_it_is_registered_as(
    solver: DirectReadSolver, tmp_path: Path
) -> None:
    case_dir = unpack_fixture("tied_wedge", tmp_path)
    deck = (case_dir / solver.deck_filename("tied_wedge")).read_text()
    facts = solver.input_reader.read_input_facts(deck, source_units=UNITS)
    assert (facts.solver, facts.unparsable) == (solver.name, frozenset())

    run = solver.evidence_reader.read_run_evidence(case_dir, source_units=UNITS)
    assert run.identity is not None and run.identity.name == solver.name
    assert run.termination is not None and run.termination[0].status == "normal"

    assert solver.converter.is_convertible(case_dir)
    case = solver.converter.convert_to_case(
        case_dir, source_units=UNITS, dimension=2, case_id="tied_wedge"
    )
    assert case.metadata.provenance is not None
    assert solver_for(case.metadata.provenance.solver_name) is solver


def test_the_run_is_checked_and_archived(solver: DirectReadSolver, tmp_path: Path) -> None:
    case_dir = unpack_fixture("tied_wedge", tmp_path)
    deck = (case_dir / solver.deck_filename("tied_wedge")).read_text()
    assert solver.conformance.needs_separate_deck is False
    assert solver.conformance.prepare_conformance_deck(deck) == deck
    probe = solver.conformance.check_conformance(case_dir, source_units=UNITS)
    assert (probe.status, probe.extra_failures) == ("assessed", ())

    plan = solver.archiver.archive_artifacts(case_dir, "tied_wedge")
    assert [path.name for path in plan.retained_files] == [
        f"tied_wedgeA00{n}" for n in range(1, 6)
    ]
    refusal = solver.archiver.vouch_for_prune(
        tmp_path, "tied_wedge", plan.retained_files, solver_status=solver.status
    )
    assert refusal is not None and "ADR-0079" in refusal


def test_classify_completion_on_a_normal_run(solver: DirectReadSolver, tmp_path: Path) -> None:
    case_dir = unpack_fixture("tied_wedge", tmp_path)
    assert solver.runner.classify_completion(case_dir, "tied_wedge") == "completed"