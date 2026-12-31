"""Capability-typed solvers cannot carry a port they do not provide."""

from __future__ import annotations

import ast
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import get_type_hints

import pytest

from structbench.core import (
    ArchivePlan,
    Case,
    ConformanceProbeResult,
    EvidenceRequestAudit,
    InputFacts,
    LaunchSpec,
    RunEvidence,
)
from structbench.solver import (
    DirectReadSolver,
    ExportingSolver,
    ReadOnlySolver,
    RunOutcome,
    document_facts,
    require_exporter,
)
from structbench.solver import ports as solver_ports
from structbench.solver.types import (
    IDENTITY_FIELDS,
    IDENTITY_PORT,
    PORT_BY_FIELD,
    PORTS_BY_TYPE,
)

_PORTS = (
    "SolverIdentity",
    "ScaffoldTemplate",
    "DeckWriter",
    "InputReader",
    "JobRunner",
    "ResultExporter",
    "CaseConverter",
    "RunEvidenceReader",
    "ConformanceChecker",
    "CaseArchiver",
)


class _Template:
    example_name = "rod"
    files = ("dataset.toml", "problem.py")


class _DeckWriter:
    def write_deck(
        self, params: Mapping[str, object], variant: str | None = None
    ) -> str:
        return "*HEADING\n"


class _InputReader:
    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        raise AssertionError("not called")

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit:
        return EvidenceRequestAudit.unsupported()


class _Runner:
    default_executable = "ccx"

    def resolve_executable(self, executable: str) -> str | None:
        return executable

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec:
        return LaunchSpec((executable, case_id), case_dir)

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]:
        return ()

    def classify_completion(self, case_dir: Path, case_id: str) -> RunOutcome:
        return "completed"

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        return False


class _Exporter:
    def is_exported(self, case_dir: Path, case_id: str | None = None) -> bool:
        return True

    def export_cases(
        self,
        sweep: Path,
        executable: str,
        *,
        cases: Sequence[str] | None = None,
        exporter_args: Sequence[str] | None = None,
    ) -> int:
        return 0


class _Converter:
    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool:
        return True

    def convert_to_case(
        self,
        case_dir: Path,
        *,
        source_units: str,
        dimension: int,
        case_id: str,
        dataset_id: str | None = None,
        generation_date: str = "unknown",
    ) -> Case:
        raise AssertionError("not called")


class _Evidence:
    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence:
        return RunEvidence()


class _Conformance:
    needs_separate_deck = False

    def prepare_conformance_deck(self, deck_text: str) -> str:
        return deck_text

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult:
        return ConformanceProbeResult("not_applicable")


class _Archiver:
    retained_artifact_label = "raw"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        return ArchivePlan()

    def redact_for_archive(self, path: Path) -> bytes | None:
        return None

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: str,
        allow_experimental: bool = False,
    ) -> str | None:
        return None


def _calculix() -> DirectReadSolver:
    return DirectReadSolver(
        name="calculix",
        display_name="CalculiX",
        status="experimental",
        deck_extension=".inp",
        template=_Template(),
        deck_writer=_DeckWriter(),
        input_reader=_InputReader(),
        runner=_Runner(),
        converter=_Converter(),
        evidence_reader=_Evidence(),
        conformance=_Conformance(),
        archiver=_Archiver(),
    )


def _abaqus() -> ExportingSolver:
    return ExportingSolver(
        name="abaqus",
        display_name="Abaqus",
        status="admitted",
        deck_extension=".inp",
        template=_Template(),
        deck_writer=_DeckWriter(),
        input_reader=_InputReader(),
        runner=_Runner(),
        converter=_Converter(),
        evidence_reader=_Evidence(),
        conformance=_Conformance(),
        archiver=_Archiver(),
        exporter=_Exporter(),
    )


def test_the_package_exposes_the_ten_workflow_ports() -> None:
    for name in _PORTS:
        assert hasattr(solver_ports, name)


def test_a_calculix_shaped_solver_type_has_no_exporter_field() -> None:
    names = {field.name for field in fields(DirectReadSolver)}
    assert "exporter" not in names
    assert "exporter" not in inspect.signature(DirectReadSolver).parameters
    solver = _calculix()
    assert not hasattr(solver, "exporter")


def test_a_calculix_shaped_solver_cannot_be_constructed_with_an_exporter() -> None:
    with pytest.raises(TypeError):
        DirectReadSolver(
            name="calculix",
            display_name="CalculiX",
            template=_Template(),
            deck_writer=_DeckWriter(),
            input_reader=_InputReader(),
            runner=_Runner(),
            converter=_Converter(),
            evidence_reader=_Evidence(),
            conformance=_Conformance(),
            archiver=_Archiver(),
            exporter=_Exporter(),  # type: ignore[call-arg]
        )


def test_an_exporting_solver_type_requires_an_exporter() -> None:
    names = {field.name for field in fields(ExportingSolver)}
    assert "exporter" in names
    with pytest.raises(TypeError):
        ExportingSolver(  # type: ignore[call-arg]
            name="abaqus",
            display_name="Abaqus",
            template=_Template(),
            deck_writer=_DeckWriter(),
            input_reader=_InputReader(),
            runner=_Runner(),
            converter=_Converter(),
            evidence_reader=_Evidence(),
            conformance=_Conformance(),
            archiver=_Archiver(),
        )
    solver = _abaqus()
    assert solver.exporter is not None


def test_export_consumers_require_a_type_that_has_an_exporter() -> None:
    exported = require_exporter(_abaqus())
    assert exported.exporter.is_exported(Path("case"), "case")
    with pytest.raises(TypeError, match="no exporter"):
        require_exporter(_calculix())
    signature = inspect.signature(require_exporter)
    assert signature.return_annotation in {ExportingSolver, "ExportingSolver"}


def test_a_read_only_solver_carries_readers_and_no_runner_or_exporter() -> None:
    names = {field.name for field in fields(ReadOnlySolver)}
    assert names >= {"input_reader", "evidence_reader", "converter"}
    assert names.isdisjoint({"runner", "exporter", "deck_writer", "archiver"})
    solver = ReadOnlySolver(
        name="lsdyna",
        display_name="LS-DYNA",
        deck_extension=".k",
        input_reader=_InputReader(),
        evidence_reader=_Evidence(),
        converter=_Converter(),
    )
    assert solver.deck_filename("c1") == "c1.k"
    assert not hasattr(solver, "exporter")


def test_document_facts_record_whether_an_export_existed() -> None:
    direct = document_facts(_calculix(), version="2.24")
    exporting = document_facts(_abaqus(), version="2025")
    assert direct.exported is False
    assert exporting.exported is True
    assert direct.name == "calculix"
    assert exporting.status == "admitted"


def test_identity_refuses_an_illegal_case_id_or_path() -> None:
    solver = _calculix()
    assert solver.validate_case_id("rod_01") is None
    assert solver.validate_case_id("../x") is not None
    assert solver.validate_work_dir(Path("runs/rod")) is None
    assert solver.validate_work_dir(Path("runs/../etc")) is not None
    assert solver.deck_filename("rod_01") == "rod_01.inp"


def test_each_capability_type_maps_to_the_ports_it_carries() -> None:
    expected_types = {ReadOnlySolver, DirectReadSolver, ExportingSolver}
    assert set(PORTS_BY_TYPE) == expected_types
    assert IDENTITY_PORT is solver_ports.SolverIdentity
    for solver_type, carried in PORTS_BY_TYPE.items():
        declared = {field.name for field in fields(solver_type)} - IDENTITY_FIELDS
        hints = get_type_hints(solver_type)
        assert set(carried) == declared
        for field_name, port in carried.items():
            assert PORT_BY_FIELD[field_name] is port
            assert hints[field_name] is port
        if solver_type is ExportingSolver:
            assert "exporter" in carried
        else:
            assert "exporter" not in carried
        assert IDENTITY_FIELDS <= {field.name for field in fields(solver_type)}


def test_the_connection_table_is_by_type_not_by_solver_name() -> None:
    assert set(PORTS_BY_TYPE) == {
        ReadOnlySolver,
        DirectReadSolver,
        ExportingSolver,
    }
    mapped_fields = {
        field_name for carried in PORTS_BY_TYPE.values() for field_name in carried
    }
    assert set(PORT_BY_FIELD) == mapped_fields


def test_the_new_package_imports_only_core() -> None:
    root = Path("src/structbench/solver")
    assert root.is_dir()
    offenders: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.startswith("structbench.") and not name.startswith(
                    "structbench.core"
                ):
                    if not name.startswith("structbench.solver"):
                        offenders.add((path.name, name))
    assert offenders == set()
