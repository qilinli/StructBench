"""Solver-neutral records the workflow ports exchange with core."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

#: Whether the maintainer has admitted the solver to data generation (ADR-0079).
SolverStatus = Literal["admitted", "experimental"]
ProbeStatus = Literal["assessed", "not_applicable", "not_assessable"]

_CANONICAL_ID = re.compile(r"^[a-z][a-z0-9]{0,31}$")


def is_canonical_solver_id(name: str) -> bool:
    """Whether ``name`` has the form of a solver id: lower-case letters and digits."""
    return _CANONICAL_ID.fullmatch(name) is not None


@dataclass(frozen=True)
class LaunchSpec:
    """Hashable spawn and cleanup commands for one solver run."""

    command: tuple[str, ...]
    cwd: Path
    #: Key/value overrides merged onto ``os.environ`` for native launches.
    env: tuple[tuple[str, str], ...] = ()
    #: Optional per-launch cleanup argv sequences (e.g. ``docker stop``/``rm -f``).
    cleanup_commands: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class ConformanceProbeResult:
    """Solver-neutral measurement of a preflight conformance run (ADR-0066)."""

    status: ProbeStatus
    summary: str = ""
    terms: tuple[str, ...] = ()
    missing_terms: tuple[str, ...] = ()
    extra_nonzero_terms: tuple[str, ...] = ()
    non_finite_terms: tuple[str, ...] = ()
    extra_failures: tuple[str, ...] = ()
    identity_residual: float | None = None
    scale_zero: bool = False
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "detail", MappingProxyType(dict(self.detail)))


@dataclass(frozen=True)
class ArchivePlan:
    """Solver-owned file buckets in a case directory for archiving."""

    run_files: tuple[Path, ...] = ()
    export_files: tuple[Path, ...] = ()
    retained_files: tuple[Path, ...] = ()
