"""Abaqus ports the exporting solver carries besides the read path.

The first migration wave binds Abaqus as ``ExportingSolver``, so these ports
must exist. Callers of run, export, archive and deck writing stay on the
current datagen stages until a later wave.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

import numpy as np

from structbench.core import (
    ArchivePlan,
    ConformanceProbeResult,
    LaunchSpec,
    SolverStatus,
)
from structbench.core.io.abaqus import (
    LEDGER_CLOSED_TERMS,
    assembly_history,
    read_abaqus_export,
)
from structbench.solver.ports import RunOutcome

from .._files import read_text
from .evidence import AbaqusRunEvidenceReader

_LOG = logging.getLogger(__name__)

_JOB_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,37}")
_STANDARD_ENERGY_REQUEST = (
    "*ENERGY OUTPUT\n"
    "ALLAE, ALLCD, ALLFD, ALLIE, ALLKE, ALLPD, ALLPW, ALLSE, ALLVD, ALLWK, ETOTAL\n"
)
_ALL_ENERGY_REQUEST = "*ENERGY OUTPUT, VARIABLE=ALL\n"
_RUN_FILES = (
    "{id}.inp",
    "provenance.json",
    "run.json",
    "{id}.sta",
    "{id}.msg",
    "{id}.dat",
)
_REDACTED = frozenset({".dat", ".msg"})
_LICENCE_LINE = re.compile(
    r"licen[cs]|flexnet|\bseat\b|site id|for use by|on machine|"
    r"authori[sz]ed to run|\btokens?\b|\buntil \d",
    re.IGNORECASE,
)
_VERSION_LINE = re.compile(r"^\s*Abaqus(?:/\w+)?\s+\d{4}\b")
_BANNER = re.compile(r"^\s*\*(\s|$)")
_MARK = "   [licence header removed by archive.py]\n"
_IDENTITY_TOLERANCE = 1.0e-3


@dataclass(frozen=True)
class AbaqusScaffoldTemplate:
    """Starter definition for ``structbench-datagen new``."""

    example_name: str = "abaqus_conformance"
    files: tuple[str, ...] = (
        "dataset.toml",
        "problem.py",
        "README.md",
        "DATA_CARD.md",
    )


@dataclass(frozen=True)
class AbaqusDeckWriter:
    """Dataset ``problem.py`` writes the deck; this port is not the writer yet."""

    def write_deck(
        self,
        params: Mapping[str, object],
        variant: str | None = None,
    ) -> str:
        del params, variant
        raise NotImplementedError(
            "Abaqus decks are written by the dataset problem, not this port"
        )


@dataclass(frozen=True)
class AbaqusJobRunner:
    """Builds ``abaqus job=<id> ...`` and classifies from the run record."""

    default_executable = "abaqus"

    def resolve_executable(self, executable: str) -> str | None:
        return shutil.which(executable)

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec:
        del attempt
        return LaunchSpec(
            command=(
                executable,
                *solver_args,
                f"job={case_id}",
                f"input={case_id}.inp",
                "double=both",
                "cpus=1",
                "interactive",
            ),
            cwd=case_dir,
        )

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]:
        solver: tuple[str, ...] = (executable,)
        if launched is not None:
            try:
                cut = launched.command.index(f"job={case_id}")
            except ValueError:
                cut = 1
            solver = launched.command[:cut]
        return (
            LaunchSpec(
                command=(*solver, "terminate", f"job={case_id}"),
                cwd=case_dir,
            ),
        )

    def classify_completion(self, case_dir: Path, case_id: str) -> RunOutcome:
        del case_id
        evidence = AbaqusRunEvidenceReader().read_run_evidence(
            case_dir, source_units="t-mm-s", include_ledger=False
        )
        records = evidence.termination or ()
        if any(record.status == "error" for record in records):
            return "failed"
        if records and all(record.status == "normal" for record in records):
            return "completed"
        return "incomplete"

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        return bool(command) and Path(command[0]).name != "abaqus"

    def validate_case_id(self, case_id: str) -> str | None:
        if _JOB_NAME.fullmatch(case_id):
            return None
        return f"case id {case_id!r} is not a safe Abaqus job name"


@dataclass(frozen=True)
class AbaqusResultExporter:
    """Runs the existing ``odb_export.py`` script under Abaqus's Python."""

    def is_exported(self, case_dir: Path, case_id: str | None = None) -> bool:
        return (case_dir / f"{case_id or case_dir.name}.npz").is_file()

    def export_cases(
        self,
        sweep: Path,
        executable: str,
        *,
        cases: Sequence[str] | None = None,
        exporter_args: Sequence[str] | None = None,
    ) -> int:
        exe = shutil.which(executable)
        if exe is None:
            _LOG.error("abaqus executable %r not found", executable)
            return 3
        selection = ["--sweep", str(sweep), *(["--cases", *cases] if cases else [])]
        if exporter_args is not None:
            return subprocess.run([exe, *exporter_args, *selection]).returncode
        exporter = resources.files("structbench.datagen.abaqus") / "odb_export.py"
        with resources.as_file(exporter) as script:
            return subprocess.run([exe, "python", str(script), *selection]).returncode


@dataclass(frozen=True)
class AbaqusConformanceChecker:
    """Widens the standard energy request and probes the conformance export."""

    needs_separate_deck = True

    def prepare_conformance_deck(self, deck_text: str) -> str:
        if _STANDARD_ENERGY_REQUEST not in deck_text:
            raise ValueError(
                "no *ENERGY OUTPUT block written by standard_output in the deck"
            )
        return deck_text.replace(_STANDARD_ENERGY_REQUEST, _ALL_ENERGY_REQUEST, 1)

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult:
        path = case_dir / f"{case_dir.name}.npz"
        if not path.is_file():
            return ConformanceProbeResult(
                "not_assessable", "the conformance run has no export"
            )
        try:
            history = assembly_history(read_abaqus_export(path))
        except Exception as exc:
            why = str(exc).replace(str(path), path.name).replace(str(case_dir), "…")
            return ConformanceProbeResult(
                "not_assessable",
                f"the conformance export {path.name} could not be read: "
                f"{type(exc).__name__}: {why}",
            )
        missing = tuple(sorted(LEDGER_CLOSED_TERMS - set(history)))
        extra = tuple(
            sorted(
                term
                for term, values in history.items()
                if term not in LEDGER_CLOSED_TERMS and bool(np.any(values != 0.0))
            )
        )
        non_finite = tuple(
            sorted(
                term
                for term, values in history.items()
                if not bool(np.all(np.isfinite(values)))
            )
        )
        residual: float | None = None
        problems: list[str] = []
        if non_finite:
            problems.append("non-finite values in " + ", ".join(non_finite))
        if missing:
            problems.append("missing " + ", ".join(missing))
        elif not non_finite:
            total = history["ETOTAL"] + history["ALLWK"]
            balance = history["ALLKE"] + history["ALLIE"] + history["ALLVD"]
            if "ALLFD" in history and "ALLPW" in history:
                balance = balance + history["ALLFD"] - history["ALLPW"]
            scale = float(np.max(np.abs(total)))
            if scale > 0.0:
                residual = float(np.max(np.abs(balance - total)) / scale)
                if residual > _IDENTITY_TOLERANCE:
                    problems.append(
                        f"the ledger identity misses by {residual:.3g} "
                        f"(> {_IDENTITY_TOLERANCE:g})"
                    )
            else:
                problems.append(
                    "the solver total is zero throughout; "
                    "the identity cannot be checked"
                )
        if extra:
            problems.append("non-zero outside the identity: " + ", ".join(extra))
        status: Literal["assessed", "not_assessable"]
        if not problems:
            status = "assessed"
        elif missing or extra or non_finite or residual is not None:
            status = "assessed"
        else:
            status = "not_assessable"
        return ConformanceProbeResult(
            status,
            summary="; ".join(problems),
            terms=tuple(sorted(history)),
            missing_terms=missing,
            extra_nonzero_terms=extra,
            non_finite_terms=non_finite,
            identity_residual=residual,
            scale_zero=residual is None and not missing and not non_finite,
            detail={"units": source_units},
        )


def _redact(text: str) -> str:
    lines = text.splitlines(keepends=True)
    banner = next((i for i, ln in enumerate(lines[:200]) if _BANNER.match(ln)), 0)
    kept = [
        ln
        for i, ln in enumerate(lines)
        if not _LICENCE_LINE.search(ln)
        and (i >= banner or not ln.strip() or _VERSION_LINE.match(ln))
    ]
    return _MARK + "".join(kept)


@dataclass(frozen=True)
class AbaqusCaseArchiver:
    """Plans Abaqus archive buckets and redacts licence-bearing files."""

    retained_artifact_label = "odb"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        run_files = tuple(
            path
            for name in _RUN_FILES
            if (path := case_dir / name.format(id=case_id)).is_file()
        )
        export = case_dir / f"{case_id}.npz"
        odb = case_dir / f"{case_id}.odb"
        return ArchivePlan(
            run_files=run_files,
            export_files=(export,) if export.is_file() else (),
            retained_files=(odb,) if odb.is_file() else (),
        )

    def redact_for_archive(self, path: Path) -> bytes | None:
        if path.suffix not in _REDACTED:
            return None
        text = read_text(path)
        if text is None:
            return None
        return _redact(text).encode("utf-8")

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None:
        del sweep, artifacts
        if solver_status == "experimental" and not allow_experimental:
            return f"{case_id}: experimental solver ODBs are not pruned"
        return None
