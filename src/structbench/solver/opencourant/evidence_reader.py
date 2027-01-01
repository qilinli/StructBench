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
)
from structbench.core.io import unit_factors

from ._files import (
    LOG_NAME,
    STARTER_SUFFIX,
    engine_out_path,
    history_path,
    job_root,
    starter_out_path,
)
from ._records import Deck, History
from .input import read_deck
from .t01 import read_history, scaled_energy_terms

_ENGINE = re.compile(r"^ *\*\* +OpenCourant Engine +\*\* *$", re.M | re.I)
_COMMIT = re.compile(r"\bCommitID: *([0-9a-f]{12})[0-9a-f]{0,28}\b", re.IGNORECASE)
_PRECISION = re.compile(r"\b(Double|Single) Precision\b", re.IGNORECASE)
_DOMAINS = re.compile(r"NUMBER OF SPMD DOMAINS[ .:]+([1-9][0-9]{0,8})\b")
_THREADS = re.compile(
    r"(?:NUMBER OF THREADS PER DOMAIN|STARTER RUNNING ON)[ .:]+([1-9][0-9]{0,8})\b"
)
# A cut-off last line can report an abort, but cannot establish a completed run.
_CYCLES = r"^ *TOTAL NUMBER OF CYCLES *: *([0-9]{1,18}) *\n"
_NORMAL_END = re.compile(r"^ *NORMAL TERMINATION *\n(?: *\n)*" + _CYCLES, re.M)
_REAL = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?"
# ecrit.F prints a cycle table in the listing and NC=, T=, DT= on stdout.
_CYCLE_TIME = re.compile(
    rf"^ *(?:NC= *)?([0-9]{{1,18}}) +(?:T= *)?({_REAL}) +(?:DT=|{_REAL} +[A-Z])",
    re.M,
)


def _log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _identity(text: str) -> SolverIdentity | None:
    if "OpenCourant" not in text:
        return None
    commit = _COMMIT.search(text)
    precision: Literal["double", "single"] | None = None
    if match := _PRECISION.search(text):
        precision = "double" if match[1].lower() == "double" else "single"
    threads = _THREADS.search(text)
    layout = f"omp:{threads[1]}" if threads else None
    domains = max(map(int, _DOMAINS.findall(text)), default=1)
    if domains > 1:
        layout = f"spmd:{domains}"
    return SolverIdentity(
        "opencourant",
        revision=commit[1] if commit else None,
        precision=precision,
        parallel_layout=layout,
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
            for pattern in (rf"^ *{kind} ID *:", rf"^ *\*\* *{kind}\b")
        )
        if totals or messages:
            counts.append(max([messages, *totals]))
    return sum(counts) if counts else None


def _last_cycle_time(engine: tuple[str, str], seconds: float) -> float | None:
    """Use the latest cycle, preferring stdout's extra digit on a tie."""
    latest = -1
    observed = None
    for stream in engine:
        for match in _CYCLE_TIME.finditer(stream):
            cycle = int(match[1])
            time = float(match[2].upper().replace("D", "E")) * seconds
            if cycle >= latest and math.isfinite(time):
                latest, observed = cycle, time
    return observed


def _run_log(case_dir: Path, root: str, seconds: float | None = None) -> RunEvidence:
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
    if errors or "ERROR TERMINATION" in text or "USER BREAK" in text:
        status = "error"
    elif any(engine) and all(_NORMAL_END.search(s) for s in engine if s):
        status = "normal"
    cycles = re.search(_CYCLES, engine[0] or engine[1], re.M)
    end_record = TerminationRecord(
        status,
        final_time=_last_cycle_time(engine, seconds) if seconds is not None else None,
        n_steps=int(cycles[1]) if cycles else None,
        criterion="end_time" if status == "normal" else None,
    )
    return RunEvidence(
        identity=_identity(text),
        termination=(end_record,),
        n_errors=errors,
        n_warnings=_count("WARNING", starter, engine),
    )


def engine_ended_normally(case_dir: Path, root: str) -> tuple[bool, str]:
    """Return the log verdict and the solver's 12-character revision or 'unknown'."""
    run = _run_log(case_dir, root)
    normal = bool(run.termination and run.termination[0].status == "normal")
    revision = run.identity.revision if run.identity else None
    return normal, revision or "unknown"


def _ledger(
    history: History, time: tuple[float, ...], deck: Deck, factors: dict[str, float]
) -> EnergyLedger:
    if deck.wedge is None or deck.facts.unparsable:
        raise ValueError("Cannot scale T01 without a supported wedge deck")
    if deck.history_interval is not None and deck.facts.end_time is not None:
        interval = deck.history_interval * factors["time"]
        # /RUN can stop between samples. T01 stores scheduled times as float32.
        periods = deck.facts.end_time / interval
        expected = 1 + math.floor(periods + 2 * math.ulp(periods))
        if len(time) != expected or not all(
            math.isclose(t, i * interval, rel_tol=1e-7) for i, t in enumerate(time)
        ):
            raise ValueError("T01 does not cover /RUN at the /TFILE interval")

    energy = scaled_energy_terms(history, factor=deck.wedge.revolution_factor)
    joules = factors["energy"]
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
        # hist2.F reports spring energy but does not add it to the total.
        identity={"internal": 1, "kinetic": 1, "contact": 1, "zero_energy_mode": 1},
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
            deck = read_deck(text, source_units=source_units)
            ledger = _ledger(history, time, deck, factors)
        except (OSError, ValueError, KeyError, ArithmeticError):
            gaps = frozenset({"energy_ledger"})
        termination = run.termination
        if ledger and termination:
            end = termination[0]
            if end.final_time is None or ledger.time[-1] > end.final_time:
                termination = (replace(end, final_time=ledger.time[-1]),)
        return replace(
            run,
            termination=termination,
            timestep=timestep,
            ledger=ledger,
            unparsable=gaps,
        )