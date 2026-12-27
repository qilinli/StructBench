"""Solver capability protocols, frozen facade, and immutable registry (ADR-0082).

Pure contracts only: imports no concrete solver modules, spawns no
subprocesses, and stays torch-free and scipy-free. Concrete solver
implementations live under ``structbench.solvers`` and are wired at composition
roots via ``structbench.solvers.default_registry()``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol

from .evidence import InputFacts, RunEvidence
from .schema import Case

#: Whether the maintainer has admitted the solver to data generation (ADR-0079).
SolverStatus = Literal["admitted", "experimental"]
ProbeStatus = Literal["assessed", "not_applicable", "not_assessable"]

_CANONICAL_ID = re.compile(r"^[a-z][a-z0-9]{0,31}$")
DEFAULT_SCAFFOLD_FILES: tuple[str, ...] = (
    "dataset.toml",
    "problem.py",
    "README.md",
    "DATA_CARD.md",
)


def normalise_solver_id(name: str | None) -> str:
    """Fold case and strip non-alphanumeric separators.

    ``"LS-DYNA"``, ``"ls-dyna"``, ``"  LS-Dyna  "`` -> ``"lsdyna"``.
    """
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def is_canonical_solver_id(name: str) -> bool:
    """Whether ``name`` has the form of a solver id: lower-case letters and digits."""
    return _CANONICAL_ID.fullmatch(name) is not None


# --- Pure frozen value objects ------------------------------------------------


@dataclass(frozen=True)
class LaunchSpec:
    """Pure, hashable specification for spawning and cleaning up a solver run.

    ``datagen/run.py`` owns ``subprocess.Popen`` (with ``start_new_session=True``
    on POSIX), timeouts, OS signals, parallel container cleanup, and reaping so
    solver code never manages live process handles.
    """

    command: tuple[str, ...]
    cwd: Path
    #: Key/value overrides merged onto ``os.environ`` for native launches.
    env: tuple[tuple[str, str], ...] = ()
    #: Optional per-launch cleanup argv sequences (e.g. ``docker stop``/``rm -f``).
    cleanup_commands: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class ConformanceProbeResult:
    """Solver-neutral measurement of a preflight conformance run (ADR-0066).

    Measurement only: ``preflight.step_conformance`` owns ``IDENTITY_TOLERANCE``
    and pass/fail judgment. Any non-empty ``extra_failures`` (e.g. Selective
    Mass Scaling, Selective Spring Scaling, ``.dat``-vs-``stdout`` energy
    disagreement, or abnormal termination) fails ``step_conformance`` cleanly.
    """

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
    """Solver-owned file buckets in a case directory for archiving.

    ``datagen/archive.py`` always archives ``provenance.json``, ``run.json``,
    and ``solver.deck_filename(case_id)`` alongside these buckets.
    ``run_files`` and ``export_files`` list existing files; ``retained_files``
    lists the expected heavy raw paths (unfiltered) so ``archive.py`` can
    report missing retained artifacts accurately while copying/pruning present
    files.
    """

    run_files: tuple[Path, ...] = ()  # always archived (logs/status/audit)
    export_files: tuple[Path, ...] = ()  # intermediate exports (e.g. .npz)
    retained_files: tuple[Path, ...] = ()  # expected heavy DBs retained on subset


@dataclass(frozen=True)
class ExampleScaffoldTemplate:
    """Pure ``ScaffoldTemplate`` naming a directory under ``datagen/examples/``.

    Holds plain strings only so ``structbench.solvers`` never imports or
    references ``structbench.datagen``; ``datagen/template.py`` resolves the
    package-data directory via ``importlib.resources``.
    """

    example_name: str
    files: tuple[str, ...] = DEFAULT_SCAFFOLD_FILES


# --- 8 Narrow, stateless, thread-safe capability protocols --------------------


class InputReader(Protocol):
    """E1: parses verbatim deck text into solver-neutral ``InputFacts``."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts: ...


class RunEvidenceReader(Protocol):
    """E2-E5: collects whitelisted ``RunEvidence`` from a case directory.

    Must be stateless and thread-safe (invoked under ``ThreadPoolExecutor`` in
    ``datagen/run.py``). When ``include_ledger=False``, skip heavy ledger files
    (e.g. ``.npz`` or multi-hundred-MB ``.dat``) and read only fast termination,
    identity, and diagnostic records. When ``archived=True``, tolerate
    intentionally omitted/pruned heavy outputs (e.g. missing CalculiX ``.frd``
    EOF sentinel on archived or pruned cases).
    """

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence: ...


class CaseConverter(Protocol):
    """Converts a completed case directory into a validated strict-SI ``Case``.

    Pure in-memory: performs zero filesystem writes (``datagen/convert.py``
    owns atomic ``.partial.h5 -> .h5`` persistence and conversion receipts) and
    MUST call ``validate(case)`` before returning.
    """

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


class JobRunner(Protocol):
    """Pure execution validation and command builders (stateless, thread-safe)."""

    @property
    def default_executable(self) -> str: ...

    def deck_filename(self, case_id: str) -> str: ...

    def validate_case_id(self, case_id: str) -> str | None:
        """Return ``None`` if valid, or a refusal reason if invalid."""
        ...

    def validate_work_dir(self, path: Path) -> str | None:
        """Return ``None`` if valid, or a refusal reason if invalid."""
        ...

    def resolve_executable(self, executable: str) -> str | None:
        """Resolve native executable (``shutil.which``) or virtual specifier.

        For CalculiX ``docker:<image>``, verifies the ``docker`` binary,
        daemon reachability (``docker info``), and local image presence
        (``docker image inspect``) before any worker thread spawns.
        """
        ...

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
    ) -> tuple[LaunchSpec, ...]:
        """Return graceful-shutdown commands, or ``()`` to use OS signals."""
        ...

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        """Classify whether a recorded command is a test stand-in script."""
        ...


class ResultExporter(Protocol):
    """Optional external export step (``None`` for direct-read solvers)."""

    def is_exported(self, case_dir: Path, case_id: str | None = None) -> bool: ...

    def export_cases(
        self,
        sweep: Path,
        executable: str,
        *,
        cases: Sequence[str] | None = None,
        exporter_args: Sequence[str] | None = None,
    ) -> int: ...


class ConformanceChecker(Protocol):
    """Optional preflight conformance-deck preparation and probe."""

    @property
    def needs_separate_deck(self) -> bool: ...

    def prepare_conformance_deck(self, deck_text: str) -> str: ...

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult: ...


class CaseArchiver(Protocol):
    """Raw file selection, optional redaction, and atomic prune vouching."""

    @property
    def retained_artifact_label(self) -> str: ...

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan: ...

    def redact_for_archive(self, path: Path) -> bytes | None:
        """Return redacted UTF-8 bytes when ``path`` needs redaction, else ``None``."""
        ...

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None:
        """Return ``None`` iff ALL ``artifacts`` are safe to delete atomically.

        Default-refuses ``solver_status == "experimental"`` unless
        ``allow_experimental=True`` and requires cryptographic verification
        (Abaqus ``.npz`` manifest ``odb_sha256``; CalculiX conversion receipt
        matching every raw artifact SHA-256 and verified archived ``.h5``).
        """
        ...


class ScaffoldTemplate(Protocol):
    """Shipped starter definition template for ``structbench-datagen new``."""

    @property
    def example_name(self) -> str: ...

    @property
    def files(self) -> tuple[str, ...]: ...


# --- Composed frozen 8-slot Solver facade -------------------------------------


@dataclass(frozen=True)
class Solver:
    """Stateless descriptor and 8-slot capability facade for one FEM solver.

    Unsupported capabilities are ``None`` (zero ``NotImplementedError`` stubs).
    Consumers narrow ``solver.<slot> is not None`` statically under ``mypy``.
    """

    name: str
    display_name: str
    aliases: tuple[str, ...] = ()
    status: SolverStatus = "experimental"
    deck_extension: str = ".inp"
    input_reader: InputReader | None = None
    evidence_reader: RunEvidenceReader | None = None
    converter: CaseConverter | None = None
    runner: JobRunner | None = None
    exporter: ResultExporter | None = None
    conformance: ConformanceChecker | None = None
    archiver: CaseArchiver | None = None
    template: ScaffoldTemplate | None = None

    def __post_init__(self) -> None:
        if not is_canonical_solver_id(self.name):
            raise ValueError(
                f"solver name must be lowercase alphanumeric, got {self.name!r}"
            )
        if self.status not in ("admitted", "experimental"):
            raise ValueError(f"invalid ADR-0079 admission status {self.status!r}")
        if not self.deck_extension.startswith(".") or len(self.deck_extension) < 2:
            raise ValueError(
                f"deck_extension must start with '.', got {self.deck_extension!r}"
            )

    def deck_filename(self, case_id: str) -> str:
        """Deck filename inside ``<sweep>/<case_id>/``."""
        if self.runner is not None:
            return self.runner.deck_filename(case_id)
        return f"{case_id}{self.deck_extension}"

    @property
    def supports_datagen(self) -> bool:
        """Whether this solver can run the end-to-end data-generation pipeline."""
        return (
            self.runner is not None
            and self.evidence_reader is not None
            and self.converter is not None
            and self.archiver is not None
        )


# --- Immutable injectable SolverRegistry --------------------------------------


class SolverRegistry:
    """Immutable, injectable mapping from solver IDs and aliases to ``Solver``.

    No global mutable singleton exists. Composition roots obtain the built-in
    registry from ``structbench.solvers.default_registry()`` and inject it;
    tests build isolated ``SolverRegistry([...])`` instances or derive copies
    via :meth:`with_solver`.
    """

    def __init__(self, solvers: Iterable[Solver] = ()) -> None:
        by_id: dict[str, Solver] = {}
        aliases: dict[str, str] = {}
        for solver in solvers:
            key = normalise_solver_id(solver.name)
            if key != solver.name:
                raise ValueError(
                    f"solver name {solver.name!r} is not normalised (expected {key!r})"
                )
            if key in by_id or key in aliases:
                raise ValueError(f"duplicate solver name or alias: {key!r}")
            by_id[key] = solver
            candidates = {
                normalise_solver_id(alias)
                for alias in (*solver.aliases, solver.display_name)
                if normalise_solver_id(alias) and normalise_solver_id(alias) != key
            }
            for alias in sorted(candidates):
                if alias in by_id or alias in aliases:
                    raise ValueError(
                        f"solver alias {alias!r} for {key!r} collides with "
                        "an existing entry"
                    )
                aliases[alias] = key
        self._solvers: Mapping[str, Solver] = MappingProxyType(by_id)
        self._aliases: Mapping[str, str] = MappingProxyType(aliases)

    def with_solver(self, solver: Solver, *, replace: bool = False) -> SolverRegistry:
        """Return a new registry containing ``solver`` (never mutates ``self``)."""
        existing = [
            s
            for name, s in self._solvers.items()
            if not (replace and name == solver.name)
        ]
        return SolverRegistry([*existing, solver])

    def canonical_id(self, name: str | None) -> str | None:
        """Resolve a free-text solver name or alias to its canonical ID, or ``None``."""
        norm = normalise_solver_id(name)
        if not norm:
            return None
        if norm in self._solvers:
            return norm
        return self._aliases.get(norm)

    def get(self, name: str | None) -> Solver | None:
        """Fail-closed normalised + alias lookup (for ``Provenance.solver_name``)."""
        key = self.canonical_id(name)
        return None if key is None else self._solvers[key]

    def get_exact(self, solver_id: str) -> Solver | None:
        """Strict canonical ID lookup (for ``dataset.toml``, ``sweep.json``)."""
        return self._solvers.get(solver_id)

    def require(self, solver_id: str) -> Solver:
        """Strict canonical ID lookup raising ``KeyError`` with registered IDs."""
        solver = self.get_exact(solver_id)
        if solver is None:
            known = ", ".join(self.names()) or "(none)"
            raise KeyError(f"unknown solver {solver_id!r} (registered: {known})")
        return solver

    def resolve_input_reader(self, solver_name: str | None) -> InputReader | None:
        """Fail-closed lookup of an ``InputReader`` for ``verification/dataset.py``."""
        solver = self.get(solver_name)
        return None if solver is None else solver.input_reader

    def list_solvers(self) -> tuple[Solver, ...]:
        """Every registered solver, by name."""
        return tuple(self._solvers[name] for name in self.names())

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._solvers))

    def admitted_names(self) -> tuple[str, ...]:
        return tuple(
            sorted(k for k, s in self._solvers.items() if s.status == "admitted")
        )

    def experimental_names(self) -> tuple[str, ...]:
        return tuple(
            sorted(k for k, s in self._solvers.items() if s.status == "experimental")
        )

    def datagen_names(self) -> tuple[str, ...]:
        return tuple(sorted(k for k, s in self._solvers.items() if s.supports_datagen))

    def input_readers(self) -> tuple[tuple[str, InputReader], ...]:
        return tuple(
            (k, s.input_reader)
            for k, s in sorted(self._solvers.items())
            if s.input_reader is not None
        )

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.canonical_id(name) is not None

    def __iter__(self) -> Iterator[Solver]:
        return iter(self.list_solvers())

    def __len__(self) -> int:
        return len(self._solvers)
