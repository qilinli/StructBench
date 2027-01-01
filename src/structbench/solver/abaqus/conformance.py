"""ConformanceChecker: widens the energy request and probes the conformance export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from structbench.core import ConformanceProbeResult
from structbench.core.io.abaqus import (
    LEDGER_CLOSED_TERMS,
    assembly_history,
    read_abaqus_export,
)

_STANDARD_ENERGY_REQUEST = (
    "*ENERGY OUTPUT\n"
    "ALLAE, ALLCD, ALLFD, ALLIE, ALLKE, ALLPD, ALLPW, ALLSE, ALLVD, ALLWK, ETOTAL\n"
)
_ALL_ENERGY_REQUEST = "*ENERGY OUTPUT, VARIABLE=ALL\n"
_IDENTITY_TOLERANCE = 1.0e-3


@dataclass(frozen=True)
class AbaqusConformanceChecker:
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
