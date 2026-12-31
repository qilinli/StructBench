"""DeckWriter: ``problem.py`` writes the deck; this port is not the writer yet."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class AbaqusDeckWriter:
    def write_deck(
        self,
        params: Mapping[str, object],
        variant: str | None = None,
    ) -> str:
        del params, variant
        raise NotImplementedError(
            "Abaqus decks are written by the dataset problem, not this port"
        )
