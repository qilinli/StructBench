"""What an OpenCourant run's files establish about how it went (E2 to E5)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from structbench.core import (
    EnergyLedger,
    RunEvidence,
    SolverIdentity,
    TerminationRecord,
    unit_factors,
)

from ._files import (
    LOG_NAME,
    STARTER_SUFFIX,
    engine_out_path,
    history_path,
    job_root,
    starter_out_path,
)
from ._records import History
from .input import read_deck
from .t01 import read_history, scaled_energy_terms

_ENGINE = re.compile(r"^ *\*+ +OpenCourant Engine\b", re.MULTILINE | re.IGNORECASE)
_COMMIT = re.compile(r"\bCommitID: *([0-9a-f]{12})[0-9a-f]{0,28}\b", re.IGNORECASE)
_PRECISION = re.compile(r"\b(Double|Single) Precision\b", re.IGNORECASE)
_THREADS = re.compile(
    r"(?:NUMBER OF THREADS PER DOMAIN|STARTER RUNNING ON)[ .]+([1-9][0-9]{0,8})\b"
)
_CYCLES = re.compile(r"^ *TOTAL NUMBER OF CYCLES *: *([0-9]{1,18}) *$", re.MULTILINE)
_FINAL_TIME = re.compile(
    r"^ *FINAL TIME(?: *\.)* +([0-9]+(?:\.[0-9]*)?(?:E[+-]?[0-9]+)?) *$", re.M
)


def _log(path: Path) -> str:
    """Discard a last line cut off mid-write."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text.rpartition("\n")[0]


def _identity(text: str) -> SolverIdentity | None:
    if "OpenCourant" not in text:
        return None
    commit = _COMMIT.search(text)
    precision: Literal["double", "single"] | None = None
    if match := _PRECISION.search(text):
        precision = "double" if match[1].lower() == "double" else "single"
    threads = _THREADS.search(text)
    return SolverIdentity(
        "opencourant",
        revision=commit[1] if commit else None,
        precision=precision,
        parallel_layout=f"omp:{threads[1]}" if threads else None,
    )


def _count(kind: str, *phases: tuple[str, str]) -> int | None:
    """Each diagnostic can appear as an ID and a message in both output streams."""
    counts = []
    for phase in phases:
        totals = [
            int(n)
            for text in phase
            for n in re.findall(rf"^ *([0-9]{{1,9}}) +{kind}\(S\) *$", text, re.M)
        ]
        messages = max(
            len(re.findall(pattern, text, re.M))
            for text in phase
            for pattern in (rf"^ *{kind} ID *:", rf"^ *\*\* +{kind}\b")
        )
        if totals or messages:
            counts.append(max([messages, *totals]))
    return sum(counts) if counts else None


def _run_log(case_dir: Path, root: str, seconds: float) -> RunEvidence:
    # The starter may finish normally even if the engine never runs.
    log = _log(case_dir / LOG_NAME)
    banner = _ENGINE.search(log)
    at = banner.start() if banner else len(log)
    starter = (_log(starter_out_path(case_dir, root)), log[:at])
    engine = (_log(engine_out_path(case_dir, root)), log[at:])
    text = "\n".join((*engine, *starter))
    if not text.strip():
        return RunEvidence()

    errors = _count("ERROR", starter, engine)
    status: Literal["normal", "error", "none"] = "none"
    final_time = None
    engine_text = "\n".join(engine)
    if errors or re.search(r"^ *ERROR TERMINATION *$", text, re.M):
        status = "error"
    elif re.search(r"^ *NORMAL TERMINATION *$", engine_text, re.M):
        status = "normal"
        if match := _FINAL_TIME.search(engine_text):
            end = float(match[1]) * seconds
            if math.isfinite(end):
                final_time = end
    cycles = _CYCLES.search(engine_text)
    end_record = TerminationRecord(
        status,
        final_time=final_time,
        n_steps=int(cycles[1]) if cycles else None,
        criterion="end_time" if status == "normal" else None,
    )
    return RunEvidence(
        identity=_identity(text),
        termination=(end_record,),
        n_errors=errors,
        n_warnings=_count("WARNING", starter, engine),
    )


def _ledger(
    history: History, time: tuple[float, ...], revolution: float, joules: float
) -> EnergyLedger:
    energy = scaled_energy_terms(history, factor=revolution)
    # Plastic work is already in internal energy. T01 has no rigid-wall energy.
    terms = {
        "internal": energy["internal"],
        "kinetic": energy["kinetic"] + energy["kinetic_rotation"],
        "discrete_element": energy["spring"],
        "contact": energy["contact"],
        "zero_energy_mode": energy["hourglass"],
        "external_work": energy["external_work"],
    }
    return EnergyLedger(
        time=time,
        terms={name: tuple((v * joules).tolist()) for name, v in terms.items()},
        identity={name: 1 for name in terms if name != "external_work"},
        solver_total=tuple((energy["solver_total"] * joules).tolist()),
    )


@dataclass(frozen=True)
class OpenCourantRunEvidenceReader:
    """Read the listings, ``runner.log`` and the deck-scaled ``T01`` history.

    Archives keep these files. Neither mode needs paths or animation files.
    ``include_ledger=False`` skips both history series without opening ``T01``.
    """

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence:
        factors = unit_factors(source_units)
        root = job_root(case_dir) or case_dir.name
        run = _run_log(case_dir, root, factors["time"])
        if not include_ledger:
            return run

        path = history_path(case_dir, root)
        if run.termination is None and not path.is_file():
            return run
        timestep = ledger = None
        gaps = frozenset[str]()
        try:
            history = read_history(path)
            time = tuple((history.time * factors["time"]).tolist())
            step = tuple((history.globals["time_step"] * factors["time"]).tolist())
            timestep = (time, step)
            text = (case_dir / f"{root}{STARTER_SUFFIX}").read_text(encoding="utf-8")
            wedge = read_deck(text, source_units=source_units).wedge
            revolution = wedge.revolution_factor if wedge is not None else 1.0
            ledger = _ledger(history, time, revolution, factors["energy"])
        except (OSError, ValueError, KeyError, ArithmeticError):
            gaps = frozenset({"energy_ledger"})
        return replace(run, timestep=timestep, ledger=ledger, unparsable=gaps)
