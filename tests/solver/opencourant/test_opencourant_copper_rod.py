"""Public copper-rod case: ``solver_for``, ports, and the ``tied_wedge`` run.

``tied_wedge`` is real OpenCourant output for the conformance rod (4×32 wedge,
150 m/s, 1 µm gap). The example definition lives at
``structbench.datagen.examples.opencourant_copper_rod``. No OpenCourant binary.
"""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

import pytest
from tests.solver.opencourant.fixtures import UNITS, unpack_fixture

from structbench.solver import DirectReadSolver, bound_solvers, solver_for
from structbench.solver.opencourant import opencourant_solver
_EXAMPLE = "opencourant_copper_rod"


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
    assert solver.template.example_name == _EXAMPLE


def test_bound_solvers_and_solver_for_include_opencourant(solver: DirectReadSolver) -> None:
    assert {s.name for s in bound_solvers()} >= {"lsdyna", "abaqus", "opencourant"}
    for name in ("opencourant", "OpenCourant", "openradioss", "OpenRadioss"):
        assert solver_for(name) is solver
    assert solver_for("radioss") is None


def test_the_example_deck_is_readable(solver: DirectReadSolver) -> None:
    root = resources.files("structbench.datagen.examples") / _EXAMPLE
    with resources.as_file(root) as dataset:
        fixed = tomllib.loads((dataset / "dataset.toml").read_text(encoding="utf-8"))[
            "fixed"
        ]
        from structbench.datagen.definition import load_problem

        problem = load_problem(dataset)
        params = {**fixed, "v0": 150.0, "refine": 1}
        deck = problem.input_deck(params, None)
    facts = solver.input_reader.read_input_facts(deck, source_units="g-mm-ms")
    assert facts.solver == solver.name and facts.unparsable == frozenset()


def test_ports_read_the_tied_wedge_copper_rod_run(
    solver: DirectReadSolver, tmp_path: Path
) -> None:
    """Input, evidence, and conversion through the bound solver on the public run."""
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

    assert solver.conformance.check_conformance(case_dir, source_units=UNITS).status == (
        "assessed"
    )