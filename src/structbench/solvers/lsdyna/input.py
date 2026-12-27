"""What an LS-DYNA keyword input establishes about a run (E1)."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import InputFacts

from ._run import read_input_facts


@dataclass(frozen=True)
class LsDynaInputReader:
    """Reads a ``.k`` deck with ``read_input_facts``."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_input_facts(deck_text, source_units=source_units)
