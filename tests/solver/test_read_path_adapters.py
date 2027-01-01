"""LS-DYNA and Abaqus readers bound as ports on capability-typed solvers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from structbench.core import (
    Case,
    ElementBlock,
    EvidenceRequestAudit,
    Metadata,
    Nodes,
    Provenance,
    Response,
)
from structbench.solver import (
    DirectReadSolver,
    ExportingSolver,
    ReadOnlySolver,
    bound_solvers,
    require_exporter,
    solver_for,
)
from structbench.solver.abaqus.input import AbaqusInputReader
from structbench.solver.lsdyna.input import LsDynaInputReader
from structbench.verification.dataset import input_facts_for

_SPEC = importlib.util.spec_from_file_location(
    "abaqus_adapter_fixture",
    Path(__file__).resolve().parents[1] / "core" / "test_abaqus_adapter.py",
)
assert _SPEC is not None and _SPEC.loader is not None
_FIXTURE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FIXTURE)

_LSDYNA_DECK = "\n".join(
    [
        "*KEYWORD",
        "*CONTROL_TERMINATION",
        "$#  endtim",
        "      0.25",
        "*END",
    ]
)
_ABAQUS_STATIC = "\n".join(["*Heading", "** Job name: Cantilever", "*Static", "1., 1."])


def test_lsdyna_is_bound_as_a_read_only_solver() -> None:
    solver = solver_for("LS-DYNA")
    assert isinstance(solver, ReadOnlySolver)
    assert solver is not None
    assert not hasattr(solver, "exporter")
    with pytest.raises(TypeError, match="no exporter"):
        require_exporter(solver)


def test_abaqus_is_bound_as_an_exporting_solver() -> None:
    solver = solver_for("Abaqus")
    exporting = require_exporter(solver)  # type: ignore[arg-type]
    assert isinstance(exporting, ExportingSolver)
    assert exporting.exporter is not None


def test_opencourant_is_bound_as_a_direct_read_solver() -> None:
    solver = solver_for("opencourant")
    assert isinstance(solver, DirectReadSolver)
    assert solver is not None
    assert not hasattr(solver, "exporter")


def test_calculix_is_not_bound() -> None:
    assert solver_for("calculix") is None
    assert {solver.name for solver in bound_solvers()} == {
        "lsdyna",
        "abaqus",
        "opencourant",
    }


def test_input_readers_stamp_the_solver_they_read() -> None:
    lsdyna = LsDynaInputReader().read_input_facts(_LSDYNA_DECK, source_units="g-mm-ms")
    abaqus = AbaqusInputReader().read_input_facts(
        _FIXTURE._ADAPTER_DECK, source_units="t-mm-s"
    )
    assert lsdyna.solver == "lsdyna"
    assert abaqus.solver == "abaqus"


def test_an_abaqus_static_deck_is_unsupported_for_the_explicit_audit() -> None:
    audit = AbaqusInputReader().audit_evidence_requests(
        _ABAQUS_STATIC, source_units="t-mm-s"
    )
    assert audit == EvidenceRequestAudit.unsupported()


def test_an_abaqus_deck_missing_time_marks_names_the_clock_request() -> None:
    from importlib import resources

    from structbench.datagen import definition, preflight

    root = resources.files("structbench.datagen") / "examples" / "abaqus_conformance"
    with resources.as_file(root) as ds:
        defn, problem = definition.load_definition(ds), definition.load_problem(ds)
    specs = preflight.preflight_cases(defn)
    decks = {s.case_id: preflight.deck_for(s, problem) for s in specs}
    first = sorted(decks)[0]
    broken = decks[first].replace(", TIME MARKS=YES", "")
    audit = AbaqusInputReader().audit_evidence_requests(broken, source_units=defn.units)
    assert audit.status == "checked"
    assert "output:time_marks" in audit.missing


def test_an_abaqus_case_directory_converts_through_the_port(tmp_path: Path) -> None:
    case_dir = tmp_path / "T-0000"
    case_dir.mkdir()
    (case_dir / "T-0000.inp").write_text(_FIXTURE._ADAPTER_DECK, encoding="utf-8")
    np.savez(case_dir / "T-0000.npz", **_FIXTURE._with(_FIXTURE._arrays(), ALLCD=0.0))
    solver = require_exporter(solver_for("abaqus"))  # type: ignore[arg-type]
    assert solver.converter.is_convertible(case_dir, "T-0000")
    case = solver.converter.convert_to_case(
        case_dir,
        source_units="t-mm-s",
        dimension=2,
        case_id="T-0000",
        dataset_id="toy",
        generation_date="2026-09-24",
    )
    assert case.metadata.case_id == "T-0000"
    evidence = solver.evidence_reader.read_run_evidence(
        case_dir, source_units="t-mm-s", include_ledger=True
    )
    assert evidence.ledger is not None


def _case(deck: str | None, solver: str | None) -> Case:
    provenance = None if solver is None else Provenance(solver, "unknown", "2026-09-24")
    return Case(
        metadata=Metadata(
            case_id="c",
            dimension=3,
            source_units="g-mm-ms",
            source_deck=deck,
            provenance=provenance,
        ),
        nodes=Nodes(coords=np.zeros((2, 3)), node_id=np.array([1, 2], dtype=np.int64)),
        elements={
            "solid": ElementBlock(
                connectivity=np.array([[0, 1]], dtype=np.int64),
                element_id=np.array([1], dtype=np.int64),
                part_id=np.array([1], dtype=np.int64),
            )
        },
        materials=[],
        response=Response(time=np.array([0.0, 1.0]), node={}),
    )


def test_input_facts_for_uses_the_bound_reader() -> None:
    facts, reason = input_facts_for(_case(_LSDYNA_DECK, "LS-DYNA"))
    assert reason is None
    assert facts is not None and facts.solver == "lsdyna"
