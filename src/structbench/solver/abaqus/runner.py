"""JobRunner: builds ``abaqus job=<id> ...`` and classifies from the run record."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import LaunchSpec
from structbench.solver.ports import RunOutcome

from .evidence_reader import AbaqusRunEvidenceReader


@dataclass(frozen=True)
class AbaqusJobRunner:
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
