"""OpenCourant as the registry ships it.

Each capability has its own test file. Here they are reached through the registry, on
the real run ``tied_wedge``. No OpenCourant is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from opencourant_fixtures import FIXTURES, UNITS, unpack_fixture

from structbench.core import Solver
from structbench.solvers import default_registry
from structbench.solvers.opencourant import opencourant_solver

_CAPABILITIES = (
    *("input_reader", "evidence_reader", "converter", "runner"),
    *("exporter", "conformance", "archiver", "template"),
)


@pytest.fixture
def solver() -> Solver:
    return default_registry().require("opencourant")


# --- the registry -------------------------------------------------------------


def test_opencourant_is_an_experimental_solver_that_generates_data() -> None:
    solver = opencourant_solver()
    assert (solver.name, solver.display_name) == ("opencourant", "OpenCourant")
    assert solver.aliases == ("openradioss",)
    assert solver.status == "experimental"
    assert solver.deck_extension == ".rad"
    assert solver.deck_filename("c01") == "c01_0000.rad"
    assert solver.supports_datagen is True


def test_only_the_exporter_is_missing() -> None:
    """OpenCourant's results are read directly."""
    solver = opencourant_solver()
    missing = [name for name in _CAPABILITIES if getattr(solver, name) is None]
    assert missing == ["exporter"]
    assert solver.template is not None
    assert solver.template.example_name == "opencourant_copper_rod"


@pytest.mark.parametrize(
    "name", ["opencourant", "OpenCourant", "openradioss", "OpenRadioss"]
)
def test_the_registry_resolves_opencourant(solver: Solver, name: str) -> None:
    assert default_registry().get(name) is solver


def test_commercial_radioss_is_not_opencourant() -> None:
    assert default_registry().get("radioss") is None


def test_the_built_in_solvers_include_every_data_generator() -> None:
    generators = {"abaqus", "calculix", "opencourant"}
    assert generators <= set(default_registry().names())
    assert generators <= set(default_registry().datagen_names())


# --- the capabilities on a real run -------------------------------------------


def test_every_reader_names_the_solver_it_is_registered_as(
    solver: Solver, tmp_path: Path
) -> None:
    assert solver.input_reader and solver.evidence_reader and solver.converter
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
    assert default_registry().get(case.metadata.provenance.solver_name) is solver


def test_the_run_is_checked_and_archived(solver: Solver, tmp_path: Path) -> None:
    assert solver.conformance and solver.archiver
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


# --- a run through the stages --------------------------------------------------

_STAND_IN = """\
import gzip, pathlib, sys
flag, deck = sys.argv[1:]
assert flag == "-i" and pathlib.Path(deck).is_file()
job = deck.removesuffix("_0000.rad")
source = pathlib.Path(%r)
for path in source.glob("tied_wedge*"):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    name = path.name.removesuffix(".gz").replace("tied_wedge", job)
    if name != deck:
        pathlib.Path(name).write_bytes(data)
print((source / "runner.log").read_text())
"""


def test_the_run_stage_runs_a_deck_that_then_converts(
    solver: Solver, tmp_path: Path
) -> None:
    pytest.importorskip("scipy")
    from structbench.datagen.run import run_sweep

    source = FIXTURES / "tied_wedge"
    script = tmp_path / "stand_in.py"
    script.write_text(_STAND_IN % str(source))
    case_dir = tmp_path / "sweep" / "T-0"
    case_dir.mkdir(parents=True)
    deck = (source / "tied_wedge_0000.rad").read_text()
    (case_dir / solver.deck_filename("T-0")).write_text(deck)
    (case_dir / "provenance.json").write_text(json.dumps({"units": UNITS}))
    (result,) = run_sweep(
        tmp_path / "sweep", solver, sys.executable, solver_args=[str(script)]
    )
    assert result.status == "completed", (case_dir / "runner.log").read_text()
    record = json.loads((case_dir / "run.json").read_text())
    assert (record["solver"], record["stand_in"]) == ("opencourant", True)
    assert record["solver_version"] is None  # OpenCourant prints only a commit

    assert solver.converter is not None
    case = solver.converter.convert_to_case(
        case_dir, source_units=UNITS, dimension=2, case_id="T-0"
    )
    assert case.metadata.case_id == "T-0"
    assert case.response is not None and case.response.time.shape == (5,)
