"""Consistent unit systems -> strict SI factors (ADR-0012)."""

from __future__ import annotations

#: Base-unit -> SI factors, keyed by the lowercased unit token.
_MASS = {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "t": 1e3, "tonne": 1e3}
_LENGTH = {"m": 1.0, "dm": 1e-1, "cm": 1e-2, "mm": 1e-3, "um": 1e-6}
_TIME = {"s": 1.0, "ms": 1e-3, "us": 1e-6}


def unit_factors(source_units: str) -> dict[str, float]:
    """Return per-quantity multipliers converting ``source_units`` to SI.

    The source convention is given as a ``"mass-length-time"`` token string,
    e.g. ``"g-mm-ms"`` for the LS-DYNA gram/millimetre/millisecond system.
    Every physical quantity the adapter writes is derived from the three base
    factors, so the same helper serves any consistent unit system.

    Parameters
    ----------
    source_units:
        ``"<mass>-<length>-<time>"``; tokens drawn from kg/g/mg/t, m/dm/cm/mm/um,
        and s/ms/us (case-insensitive).

    Returns
    -------
    dict[str, float]
        Multipliers keyed by quantity (``length``, ``velocity``,
        ``acceleration``, ``mass``, ``density``, ``force``, ``stress``,
        ``pressure``, ``energy``, ``time``) plus ``strain`` (always ``1.0``,
        dimensionless). Multiply a source-unit value by the factor to get SI.

    Raises
    ------
    ValueError
        If the string is not three ``-``-separated tokens, or a token is not a
        recognised unit.
    """
    parts = source_units.lower().split("-")
    if len(parts) != 3:
        raise ValueError(
            f"source_units must be 'mass-length-time', got {source_units!r}"
        )
    m_tok, l_tok, t_tok = parts
    try:
        m, length, t = _MASS[m_tok], _LENGTH[l_tok], _TIME[t_tok]
    except KeyError as exc:
        raise ValueError(
            f"unrecognised unit token {exc.args[0]!r} in {source_units!r}"
        ) from exc
    return {
        "length": length,
        "velocity": length / t,
        "acceleration": length / t**2,
        "mass": m,
        "density": m / length**3,
        "force": m * length / t**2,
        "stress": m / (length * t**2),
        "pressure": m / (length * t**2),
        "energy": m * length**2 / t**2,
        "time": t,
        "strain": 1.0,
        "strain_rate": 1.0 / t,
        "count": 1.0,
    }
