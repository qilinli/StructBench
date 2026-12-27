"""What an Abaqus input establishes about a run (E1)."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import InputFacts
from structbench.core.io.abaqus_run import read_abaqus_input_facts


@dataclass(frozen=True)
class AbaqusInputReader:
    """Reads an ``.inp`` with ``read_abaqus_input_facts``."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_abaqus_input_facts(deck_text, source_units=source_units)
