"""Writes the OpenCourant deck of a rod that strikes a rigid wall end on.

The rod is the thin wedge that ``input.py`` reads: its axis on ``z``, one element
thick, centred on ``+x``, falling onto the plane ``z = 0``. A dataset's
``problem.py`` imports this module by name (ADR-0082).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class RodImpact:
    """A rod, its material, its mesh and its clock, in g, mm and ms.

    Parameters
    ----------
    n_r, n_z : int
        Elements across the radius and along the length.
    yield_stress, hardening : float
        The flow stress is ``yield_stress + hardening * p`` at plastic strain ``p``.
    v0 : float
        Speed towards the wall.
    end_time, output_interval : float
        The last output instant, a whole number of output intervals.
    time_step : float
        The fixed step. It must stay below the stable one for the whole run.
        OpenCourant writes on a uniform clock only when it and ``output_interval``
        are exact binary fractions and the interval is a whole number of steps.
    """

    radius: float
    length: float
    n_r: int
    n_z: int
    youngs: float
    poisson: float
    density: float
    yield_stress: float
    hardening: float
    v0: float
    end_time: float
    output_interval: float
    time_step: float
    wedge_angle_deg: float = 2.0

    def input_deck(self) -> str:
        """The starter and engine decks as one text, the same for the same values."""
        raise NotImplementedError
