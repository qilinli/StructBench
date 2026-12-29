"""What an OpenCourant wedge deck establishes about a run (E1)."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import InputFacts

from ._records import Deck


def read_deck(text: str, *, source_units: str) -> Deck:
    """Read a joined deck once for the facts, the wedge and the output clocks.

    Never raises on deck content: a construct the reader cannot resolve is a
    token in ``facts.unparsable``, and an unsupported shape has no ``wedge``.
    """
    raise NotImplementedError


@dataclass(frozen=True)
class OpenCourantInputReader:
    """Reads a joined starter and engine deck."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        raise NotImplementedError
