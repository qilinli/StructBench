"""What a CalculiX tied-wedge run's own files establish (E2, E3 and E5).

Everything comes from ``runner.log``, the solver's captured standard output.
An explicit run writes only a header to ``.sta`` and ``.cvg``, so they are not
read. ``Total CalculiX Time:`` is not required of a normal run, because the
conda-forge build of 2.24 never prints it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from structbench.core import (
    EnergyLedger,
    RunEvidence,
    SolverIdentity,
    TerminationRecord,
    unit_factors,
)

from .frd import frd_is_complete
from .input import Wedge, read_deck

LOG_NAME = "runner.log"
_VERSION = re.compile(r"CalculiX Version ([A-Za-z0-9_.+-]{1,32})")
_THREADS = re.compile(r"Using up to (\d+) cpu\(s\) for the stress calculation")
_QUANTITY = re.compile(r" ([a-z][a-z ()]*?) *= *(\S+)\s*")
_MASS_SCALING_ENERGY = "artificial energy due to selective mass scaling"


@dataclass(frozen=True)
class RunLog:
    """The parsed ``runner.log``; energies are for the wedge, in deck units.

    ``samples`` has one mapping of printed name to value per complete energy
    printout, each with its ``"actual total time"``.
    """

    version: str | None
    threads: int | None
    finished: bool
    n_errors: int
    n_warnings: int
    samples: tuple[dict[str, float], ...]


def read_log(path: Path) -> RunLog:
    """Stream a run log. A last line cut off mid-write supplies no value."""
    version = threads = None
    finished = False
    n_errors = n_warnings = 0
    samples: list[dict[str, float]] = []
    current: dict[str, float] = {}
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            n_errors += "*ERROR" in line
            n_warnings += "*WARNING" in line
            if not line.endswith("\n"):
                break
            finished = finished or line.strip() == "Job finished"
            if found := _VERSION.search(line):
                version = found[1]
            elif found := _THREADS.search(line):
                threads = int(found[1])
            elif found := _QUANTITY.fullmatch(line):
                name, value = found.groups()
                if name == "actual total time":
                    current = {}
                    samples.append(current)
                current[name] = float(value)
    complete = tuple(s for s in samples if "total energy" in s)
    return RunLog(version, threads, finished, n_errors, n_warnings, complete)


def wedge_ledger(log: RunLog, wedge: Wedge, *, source_units: str) -> EnergyLedger:
    """The energies of the full revolution [J], from the initial state on.

    CalculiX's total leaves out the work of the damping forces, so it is moved
    to the total's side. Contact energy is elastic plus lost to friction.

    Raises
    ------
    ValueError
        If the log has no energies, a value is not finite, or mass scaling
        added energy that no ledger term holds.
    """
    if not log.samples:
        raise ValueError(f"{LOG_NAME} has no complete energy printout")
    if any(s.get(_MASS_SCALING_ENERGY, 0.0) != 0.0 for s in log.samples):
        raise ValueError(f"{LOG_NAME} reports energy added by mass scaling")
    factors = unit_factors(source_units)
    scale = factors["energy"] * wedge.revolution_factor
    initial = log.samples[0]["initial energy (at start of step)"] * scale

    def series(*names: str, start: float = 0.0) -> tuple[float, ...]:
        return (start, *(sum(s[n] for n in names) * scale for s in log.samples))

    damping = tuple(-w for w in series("work performed by the damping forces"))
    total = series("total energy", start=initial)
    return EnergyLedger(
        time=(0.0, *(s["actual total time"] * factors["time"] for s in log.samples)),
        terms={
            "kinetic": series("kinetic energy", start=initial),
            "internal": series("internal energy"),
            "contact": series("elastic contact energy", "energy lost due to friction"),
            "damping": damping,
            "external_work": series("external work"),
        },
        identity={"kinetic": 1, "internal": 1, "contact": 1, "damping": 1},
        solver_total=tuple(t + d for t, d in zip(total, damping, strict=True)),
    )


@dataclass(frozen=True)
class CalculiXRunEvidenceReader:
    """Reads ``runner.log``, and ``<id>.inp`` to scale the wedge's energies.

    A run ended normally if the log says so, reports no error (CalculiX can
    exit 0 after one), and the ``.frd`` file has its end mark. An archived case
    may have dropped that file, so ``archived`` skips the last check.
    """

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence:
        if not (case_dir / LOG_NAME).is_file():
            return RunEvidence()
        log = read_log(case_dir / LOG_NAME)
        name = case_dir.name
        status: Literal["normal", "error", "none"]
        if log.n_errors:
            status = "error"
        elif log.finished and (archived or frd_is_complete(case_dir / f"{name}.frd")):
            status = "normal"
        else:
            status = "none"
        final_time = None
        if log.samples:
            factor = unit_factors(source_units)["time"]
            final_time = log.samples[-1]["actual total time"] * factor

        ledger = None
        unparsable = frozenset[str]()
        if include_ledger:
            try:
                deck_text = (case_dir / f"{name}.inp").read_text(encoding="utf-8")
                wedge = read_deck(deck_text, source_units=source_units).wedge
                if wedge is None:
                    raise ValueError("the deck is not a supported wedge")
                ledger = wedge_ledger(log, wedge, source_units=source_units)
            except (OSError, ValueError, KeyError):
                unparsable = frozenset({"energy_ledger"})
        return RunEvidence(
            identity=SolverIdentity(
                "calculix",
                version=log.version,
                parallel_layout=None if log.threads is None else f"omp:{log.threads}",
            ),
            termination=(
                TerminationRecord(
                    status,
                    final_time=final_time,
                    criterion="end_time" if status == "normal" else None,
                ),
            ),
            n_errors=log.n_errors,
            n_warnings=log.n_warnings,
            ledger=ledger,
            unparsable=unparsable,
        )
