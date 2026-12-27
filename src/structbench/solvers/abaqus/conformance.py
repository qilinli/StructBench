"""The conformance run's deck, and what its export says of the energy ledger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from structbench.core import ConformanceProbeResult

from ._adapter import (
    LEDGER_CLOSED_TERMS,
    assembly_history,
    read_abaqus_export,
)
from ._run import CONTACT_OUTPUTS, LEDGER_REQUIRED_OUTPUTS
from .deck import with_all_energy


@dataclass(frozen=True)
class AbaqusConformanceChecker:
    """Measures the ledger identity on a run that wrote every energy term."""

    needs_separate_deck = True

    def prepare_conformance_deck(self, deck_text: str) -> str:
        """The deck with its standard energy request widened to every term.

        Raises
        ------
        ValueError
            If the deck does not hold the standard request.
        """
        return with_all_energy(deck_text)

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult:
        """How far ``ETOTAL + ALLWK`` is from the sum of the closed terms.

        ``identity_residual`` is the largest miss over the largest total, so
        ``source_units`` does not enter it. It is ``None`` when a required term
        is missing, a value is not finite, or the total is zero throughout.
        ``summary`` says why a run is not assessable.
        """
        path = case_dir / f"{case_dir.name}.npz"
        if not path.is_file():
            return ConformanceProbeResult(
                "not_assessable", "the conformance run has no export"
            )
        try:
            history = assembly_history(read_abaqus_export(path))
        except Exception as exc:  # an unreadable export is a finding about it
            why = str(exc).replace(str(path), path.name).replace(str(case_dir), "…")
            return ConformanceProbeResult(
                "not_assessable",
                f"the conformance export {path.name} could not be read: "
                f"{type(exc).__name__}: {why}",
            )
        missing = LEDGER_REQUIRED_OUTPUTS - set(history)
        non_finite = [t for t, v in history.items() if not np.all(np.isfinite(v))]
        residual: float | None = None
        scale_zero = False
        if not missing and not non_finite:
            total = history["ETOTAL"] + history["ALLWK"]
            balance = history["ALLKE"] + history["ALLIE"] + history["ALLVD"]
            if CONTACT_OUTPUTS <= set(history):
                balance = balance + history["ALLFD"] - history["ALLPW"]
            scale = float(np.max(np.abs(total)))
            scale_zero = scale == 0.0
            if not scale_zero:
                residual = float(np.max(np.abs(balance - total)) / scale)
        return ConformanceProbeResult(
            "assessed",
            terms=tuple(sorted(history)),
            missing_terms=tuple(sorted(missing)),
            extra_nonzero_terms=tuple(
                sorted(
                    term
                    for term, values in history.items()
                    if term not in LEDGER_CLOSED_TERMS and np.any(values != 0.0)
                )
            ),
            non_finite_terms=tuple(sorted(non_finite)),
            identity_residual=residual,
            scale_zero=scale_zero,
        )
