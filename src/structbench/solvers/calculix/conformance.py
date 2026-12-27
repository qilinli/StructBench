"""Whether a finished CalculiX run can be trusted as the solver's normal behaviour."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from structbench.core import ConformanceProbeResult, EnergyLedger, unit_factors

from .convert import CalculiXCaseConverter
from .dat import read_energy_totals
from .evidence import LOG_NAME, CalculiXRunEvidenceReader
from .input import read_deck

#: What a clean run never prints. CalculiX scales mass, or the contact stiffness,
#: by itself when the increment is too long for it, and skips a card it cannot
#: read with no more than a warning.
_DIAGNOSTICS = {
    "error": re.compile(r"\*ERROR"),
    "warning": re.compile(r"\*WARNING"),
    "mass scaling": re.compile(r"mass scaling|\bSMS\b", re.IGNORECASE),
    "spring scaling": re.compile(r"spring scaling", re.IGNORECASE),
}
_REQUIRED_TERMS = frozenset({"kinetic", "internal", "contact"})
#: Bounds on the total energy's change, over its initial value. A tied rod gains
#: under 1e-4. It loses 1.1 % at first contact on a 4x32 mesh, less on a finer one.
_MAX_GAIN, _MAX_LOSS = 1e-3, 2e-2
_END_TIME_RTOL = 1e-3
#: Between energies the log and the print file each give to seven digits, over the
#: initial total.
_ENERGY_RTOL = 1e-5


def _diagnostics(log: Path) -> list[str]:
    """One sentence for each kind of line in the log that a clean run lacks."""
    found: dict[str, list[str]] = {}
    with log.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            for kind, pattern in _DIAGNOSTICS.items():
                if pattern.search(line):
                    found.setdefault(kind, []).append(line.strip())
    return [
        f"{LOG_NAME} reports {kind} ({len(lines)} lines, the first {lines[0]!r})"
        for kind, lines in found.items()
    ]


def _balance(ledger: EnergyLedger) -> tuple[float, dict[str, float]]:
    """The identity's largest miss, and the changes of a total that is not zero."""
    total = np.array(ledger.solver_total)
    summed = sum(s * np.array(ledger.terms[k]) for k, s in ledger.identity.items())
    change = total / total[0] - 1.0
    return float(np.abs(summed - total).max() / np.abs(total).max()), {
        "energy_gain_max": max(0.0, float(change.max())),
        "energy_loss_max": max(0.0, float(-change.min())),
        "total_energy_change_final": float(change[-1]),
    }


def _case_failures(case_dir: Path, source_units: str) -> list[str]:
    """What is wrong with the case the run's files convert to."""
    name = case_dir.name
    try:
        case = CalculiXCaseConverter().convert_to_case(
            case_dir, source_units=source_units, dimension=2, case_id=name
        )
        deck = read_deck(case.metadata.source_deck or "", source_units=source_units)
        printed = read_energy_totals(case_dir / f"{name}.dat")
    except Exception as exc:  # a run that cannot be read is a finding about it
        why = str(exc).replace(str(case_dir), "…")
        return [f"the run does not convert: {type(exc).__name__}: {why}"]
    response, wedge, asked = case.response, deck.wedge, deck.facts.end_time
    assert response is not None and wedge is not None and asked is not None

    failures = []
    end = float(response.time[-1])
    if not math.isclose(end, asked, rel_tol=_END_TIME_RTOL):
        failures.append(f"the case ends at {end:.6g} s, not at the deck's {asked:.6g}")
    if not response.node["acceleration"][1:].any(axis=(1, 2)).all():
        failures.append("the acceleration is zero throughout a frame")
    scale = unit_factors(source_units)["energy"] * wedge.revolution_factor
    allowed = _ENERGY_RTOL * abs(float(response.globals_["total_energy"][0]))
    for term in ("kinetic", "internal"):
        stored = response.globals_[f"{term}_energy"][1:]
        energy = printed.get(term, np.empty(0))[: len(stored)] * scale
        if len(energy) != len(stored):
            failures.append(f"{name}.dat does not print the {term} energy")
        elif not np.abs(stored - energy).max() <= allowed:
            failures.append(f"{name}.dat and {LOG_NAME} disagree on the {term} energy")
    return failures


@dataclass(frozen=True)
class CalculiXConformanceChecker:
    """Checks an ordinary run: every deck already asks for the energies.

    The run must end normally with nothing in its log that a clean one lacks,
    keep its energy, and convert to a case that reaches the deck's end time.
    Whatever is wrong is in ``extra_failures``.
    """

    needs_separate_deck = False

    def prepare_conformance_deck(self, deck_text: str) -> str:
        return deck_text

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult:
        log = case_dir / LOG_NAME
        if not log.is_file():
            why = f"the conformance run has no {LOG_NAME}"
            return ConformanceProbeResult("not_assessable", why, extra_failures=(why,))
        failures = _diagnostics(log)
        run = CalculiXRunEvidenceReader().read_run_evidence(
            case_dir, source_units=source_units
        )
        if run.termination and all(end.status == "normal" for end in run.termination):
            failures += _case_failures(case_dir, source_units)
        else:
            failures.append("the run did not end normally")
        ledger = run.ledger
        if ledger is None or not ledger.solver_total:
            failures.append(f"{LOG_NAME} holds no energy ledger that can be read")
            return ConformanceProbeResult(
                "not_assessable", failures[-1], extra_failures=tuple(failures)
            )

        live = {term for term, values in ledger.terms.items() if any(values)}
        scale_zero = ledger.solver_total[0] == 0.0
        residual: float | None = None
        changes: dict[str, float] = {}
        if not scale_zero:
            residual, changes = _balance(ledger)
            for name, bound in (
                ("energy_gain_max", _MAX_GAIN),
                ("energy_loss_max", _MAX_LOSS),
            ):
                if not changes[name] <= bound:
                    failures.append(f"{name} is {changes[name]:.3g} (> {bound:g})")
        return ConformanceProbeResult(
            "assessed",
            terms=tuple(sorted(ledger.terms)),
            missing_terms=tuple(sorted(_REQUIRED_TERMS - live)),
            extra_nonzero_terms=tuple(sorted(live - set(ledger.identity))),
            extra_failures=tuple(failures),
            identity_residual=residual,
            scale_zero=scale_zero,
            detail={
                **changes,
                "end_time": ledger.time[-1],
                "solver_version": run.identity.version if run.identity else None,
            },
        )
