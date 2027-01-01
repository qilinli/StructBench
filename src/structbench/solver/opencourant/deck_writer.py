"""DeckWriter: parameterised rod-impact decks for OpenCourant."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._rod_deck import RodImpact


@dataclass(frozen=True)
class OpenCourantDeckWriter:
    def write_deck(
        self,
        params: Mapping[str, object],
        variant: str | None = None,
    ) -> str:
        del variant
        return RodImpact(**params).input_deck()