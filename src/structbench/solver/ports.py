"""Workflow-demanded solver ports, one per pipeline collaboration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

from structbench.core import (
    ArchivePlan,
    Case,
    ConformanceProbeResult,
    EvidenceRequestAudit,
    InputFacts,
    LaunchSpec,
    RunEvidence,
    SolverStatus,
)

RunOutcome = Literal["completed", "failed", "incomplete"]


class SolverIdentity(Protocol):
    """Name, admission, deck naming, and illegal case-id or path refusal."""

    @property
    def name(self) -> str: ...

    @property
    def display_name(self) -> str: ...

    @property
    def aliases(self) -> tuple[str, ...]: ...

    @property
    def status(self) -> SolverStatus: ...

    @property
    def deck_extension(self) -> str: ...

    def deck_filename(self, case_id: str) -> str: ...

    def validate_case_id(self, case_id: str) -> str | None: ...

    def validate_work_dir(self, path: Path) -> str | None: ...


class ScaffoldTemplate(Protocol):
    """Optional starter definition for ``structbench-datagen new``."""

    @property
    def example_name(self) -> str: ...

    @property
    def files(self) -> tuple[str, ...]: ...


class DeckWriter(Protocol):
    """Writes the native deck the solver will read."""

    def write_deck(
        self,
        params: Mapping[str, object],
        variant: str | None = None,
    ) -> str: ...


class InputReader(Protocol):
    """Reads stored input and audits the evidence the deck requested."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts: ...

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit: ...


class JobRunner(Protocol):
    """Resolves the executable, launches, terminates, and classifies from files."""

    @property
    def default_executable(self) -> str: ...

    def resolve_executable(self, executable: str) -> str | None: ...

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec: ...

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]: ...

    def classify_completion(self, case_dir: Path, case_id: str) -> RunOutcome: ...

    def is_stand_in_command(self, command: Sequence[str]) -> bool: ...


class ResultExporter(Protocol):
    """Writes a neutral intermediate when native results cannot be read."""

    def is_exported(self, case_dir: Path, case_id: str | None = None) -> bool: ...

    def export_cases(
        self,
        sweep: Path,
        executable: str,
        *,
        cases: Sequence[str] | None = None,
        exporter_args: Sequence[str] | None = None,
    ) -> int: ...


class CaseConverter(Protocol):
    """Converts a completed case directory into a validated SI ``Case``."""

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool: ...

    def convert_to_case(
        self,
        case_dir: Path,
        *,
        source_units: str,
        dimension: int,
        case_id: str,
        dataset_id: str | None = None,
        generation_date: str = "unknown",
    ) -> Case: ...


class RunEvidenceReader(Protocol):
    """Reads identity, termination, diagnostics, timestep, and ledger."""

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence: ...


class ConformanceChecker(Protocol):
    """Widens a conformance deck when needed and probes the run."""

    @property
    def needs_separate_deck(self) -> bool: ...

    def prepare_conformance_deck(self, deck_text: str) -> str: ...

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult: ...


class CaseArchiver(Protocol):
    """Plans archive buckets, redacts, and vouches for prune."""

    @property
    def retained_artifact_label(self) -> str: ...

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan: ...

    def redact_for_archive(self, path: Path) -> bytes | None: ...

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None: ...
