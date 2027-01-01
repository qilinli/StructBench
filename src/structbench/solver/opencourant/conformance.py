"""Whether a finished OpenCourant run can be trusted as its normal behaviour."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from structbench.core import (
    ConformanceProbeResult,
    EnergyLedger,
    RunEvidence,
)
from structbench.core.io import unit_factors

from ._files import LOG_NAME, engine_out_path, history_path, job_root
from ._records import Floats, History
from .converter import OpenCourantCaseConverter
from .evidence_reader import OpenCourantRunEvidenceReader
from .t01 import read_history

#: An engine that stops early prints this under ``NORMAL TERMINATION``.
_USER_BREAK = re.compile(r"^ *USER BREAK *$", re.MULTILINE)
_REQUIRED_TERMS = frozenset({"kinetic", "internal"})
#: Bound on the change of the stores less the external work, over the initial total.
#: A 12x96 rod stays under 1e-3. A formulation that was rejected reached 1.3e-2.
_MAX_DRIFT = 1e-2
#: Added mass that is only round-off, over the mass. An unscaled rod reports 7e-16.
_ADDED_MASS_RTOL = 1e-10


def _end_failures(run: RunEvidence, case_dir: Path, root: str) -> list[str]:
    """How the run's end differs from a normal one."""
    failures = []
    if not run.termination or any(end.status != "normal" for end in run.termination):
        errors = f": {run.n_errors} errors" if run.n_errors else ""
        failures.append(f"the run did not end normally{errors}")
    for path in (case_dir / LOG_NAME, engine_out_path(case_dir, root)):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if _USER_BREAK.search(text):
            failures.append(f"{path.name} reports USER BREAK: the engine stopped early")
    return failures


def _case_failures(case_dir: Path, source_units: str) -> list[str]:
    """Why the run's files do not convert to a valid case."""
    try:
        OpenCourantCaseConverter().convert_to_case(
            case_dir, source_units=source_units, dimension=2, case_id=case_dir.name
        )
    except Exception as exc:  # a run that cannot be read is a finding about it
        why = str(exc).replace(str(case_dir), "…")
        return [f"the run does not convert: {type(exc).__name__}: {why}"]
    return []


def _balance(ledger: EnergyLedger, total: Floats) -> tuple[float, float]:
    """The identity's largest miss, and the net energy's largest change."""
    stores = sum(s * np.array(ledger.terms[k]) for k, s in ledger.identity.items())
    net = total - np.array(ledger.terms["external_work"])
    return (
        float(np.abs(stores - total).max() / np.abs(total).max()),
        float(np.abs(net - net[0]).max() / abs(total[0])),
    )


def _added_mass(history: History, kilograms: float) -> tuple[bool, dict[str, float]]:
    """Whether the solver added mass, and the most it reports for the wedge."""
    added = np.abs(history.globals["added_mass"])
    percent = np.abs(history.globals["added_mass_percent"])
    scaled = (added > _ADDED_MASS_RTOL * history.globals["mass"]).any() or (
        percent > 100 * _ADDED_MASS_RTOL
    ).any()
    return bool(scaled), {
        "added_mass_max": float(added.max()) * kilograms,
        "added_mass_percent_max": float(percent.max()),
    }


@dataclass(frozen=True)
class OpenCourantConformanceChecker:
    """Checks an ordinary run: every deck already asks for the energies.

    The run must end normally, add no mass, keep its energy, and convert to a valid
    case. Whatever is wrong is in ``extra_failures``. How far the energy identity is
    from closing is in ``identity_residual``, for the preflight to judge.
    """

    needs_separate_deck = False

    def prepare_conformance_deck(self, deck_text: str) -> str:
        return deck_text

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult:
        root = job_root(case_dir) or case_dir.name
        run = OpenCourantRunEvidenceReader().read_run_evidence(
            case_dir, source_units=source_units
        )
        failures = _end_failures(run, case_dir, root)
        failures += _case_failures(case_dir, source_units)
        path, ledger = history_path(case_dir, root), run.ledger
        if ledger is None or ledger.solver_total is None:
            failures.append(f"{path.name} holds no energy ledger that can be read")
            return ConformanceProbeResult(
                "not_assessable", failures[-1], extra_failures=tuple(failures)
            )

        scaled, detail = _added_mass(
            read_history(path), unit_factors(source_units)["mass"]
        )
        if scaled:
            failures.append(
                f"the solver added mass: {detail['added_mass_max']:.3g} kg, "
                f"{detail['added_mass_percent_max']:.3g} %"
            )
        total = np.array(ledger.solver_total)
        scale_zero = bool(total[0] == 0.0)
        residual: float | None = None
        if not scale_zero:
            residual, drift = _balance(ledger, total)
            detail["net_energy_drift_max"] = drift
            if not drift <= _MAX_DRIFT:
                failures.append(
                    f"net_energy_drift_max is {drift:.3g} (> {_MAX_DRIFT:g})"
                )
        live = {term for term, values in ledger.terms.items() if any(values)}
        return ConformanceProbeResult(
            "assessed",
            terms=tuple(sorted(ledger.terms)),
            missing_terms=tuple(sorted(_REQUIRED_TERMS - live)),
            extra_failures=tuple(failures),
            identity_residual=residual,
            scale_zero=scale_zero,
            detail={
                **detail,
                "end_time": ledger.time[-1],
                "solver_revision": run.identity.revision if run.identity else None,
            },
        )