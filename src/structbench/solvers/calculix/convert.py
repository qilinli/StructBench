"""A completed CalculiX tied-wedge run -> a 2D axisymmetric canonical case."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from structbench.core import (
    Case,
    ElementBlock,
    Material,
    MaterialInput,
    Metadata,
    Nodes,
    Provenance,
    Response,
    unit_factors,
    validate,
)
from structbench.core.io._common import trim_off_interval_end_frame

from .dat import read_dat
from .evidence import LOG_NAME, read_log, wedge_ledger
from .frd import read_frd
from .input import Wedge, read_deck

#: Largest departure from axisymmetry, relative to a field's peak in the frame.
#: A tied 8x64 rod reaches 9.8e-6, in acceleration.
_AXISYMMETRY_RTOL = 1e-4
#: Largest shear out of the ``(r, z)`` plane [Pa].
_MAX_OUT_OF_PLANE_SHEAR = 1e3
#: The ``.frd`` file prints times with six significant digits, ``.dat`` eight.
_TIME_RTOL = 2e-5


def _project(field: NDArray[np.float64], wedge: Wedge) -> NDArray[np.float64]:
    """``(r, z)`` components on the front face, from front then back nodes.

    Raises
    ------
    ValueError
        If the faces disagree or a node moves around the axis.
    """
    x, y, axial = np.moveaxis(field, -1, 0)
    n = len(wedge.front)
    cos, sin = math.cos(wedge.half_angle), math.sin(wedge.half_angle)
    side = np.where(np.arange(2 * n) < n, -1.0, 1.0)
    radial = x * cos + side * y * sin
    hoop = y * cos - side * x * sin
    limit = _AXISYMMETRY_RTOL * np.abs(field).max(axis=(1, 2))
    for error in (hoop, radial[:, :n] - radial[:, n:], axial[:, :n] - axial[:, n:]):
        if (np.abs(error).max(axis=1) > limit).any():
            raise ValueError("the wedge faces do not move as one axisymmetric body")
    return np.stack([radial[:, :n], axial[:, :n]], axis=-1)


def _with_initial(
    values: NDArray[np.float64],
    factor: float,
    initial: NDArray[np.float64] | None = None,
) -> NDArray[np.float32]:
    """``values`` in SI after an initial frame, which is zero unless given in SI."""
    first = np.zeros_like(values[:1]) if initial is None else initial[None]
    return np.concatenate([first, values * factor]).astype(np.float32)


def _material(material: MaterialInput) -> Material:
    params: dict[str, Any] = {
        "density": material.density,
        "youngs_modulus": material.youngs_modulus,
        "poisson_ratio": material.poisson_ratio,
    }
    if material.yield_table is not None:
        params["yield_table"] = [list(column) for column in material.yield_table]
    return Material(material.material_id, "CALCULIX", params, material.canonical_model)


@dataclass(frozen=True)
class CalculiXCaseConverter:
    """Converts ``<id>.inp``, ``.frd``, ``.dat`` and ``runner.log``.

    The case is the wedge's front face in ``(r, z)``. Energies and the wall
    force are for the full revolution. The solver writes no initial frame, so
    one is made from the initial conditions the deck states.
    """

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool:
        name = case_id or case_dir.name
        files = (f"{name}.inp", f"{name}.frd", f"{name}.dat", LOG_NAME)
        return all((case_dir / file).is_file() for file in files)

    def convert_to_case(
        self,
        case_dir: Path,
        *,
        source_units: str,
        dimension: int,
        case_id: str,
        dataset_id: str | None = None,
        generation_date: str = "unknown",
    ) -> Case:
        """Read a run that ended normally into a validated case.

        Raises
        ------
        ValueError
            If the deck is not a supported wedge, the run did not end normally,
            its files disagree on time, or its response is not axisymmetric.
        """
        if dimension != 2:
            raise ValueError(f"a CalculiX wedge is a 2D case, not {dimension}D")
        deck_text = (case_dir / f"{case_id}.inp").read_text(encoding="utf-8")
        deck = read_deck(deck_text, source_units=source_units)
        facts, wedge, state = deck.facts, deck.wedge, deck.facts.initial_state
        if wedge is None or facts.unparsable or state is None or not state.velocity:
            raise ValueError(
                f"{case_id}.inp is not a supported impact wedge: "
                f"{sorted(facts.unparsable) or 'no initial velocity'}"
            )
        if deck.reaction is None:
            raise ValueError(f"{case_id}.inp does not request the wall force")
        log = read_log(case_dir / LOG_NAME)
        if log.n_errors or not log.finished:
            raise ValueError(f"{case_id}: {LOG_NAME} does not record a normal end")
        ledger = wedge_ledger(log, wedge, source_units=source_units)
        printed = read_dat(
            case_dir / f"{case_id}.dat", wedge.element_id, wedge.points, deck.reaction
        )
        frd_time, fields = read_frd(
            case_dir / f"{case_id}.frd", np.concatenate([wedge.front, wedge.back])
        )

        to_si = unit_factors(source_units)
        for source, times in ((".frd", frd_time), (".dat", printed.time)):
            seconds = (times * to_si["time"]).tolist()
            if len(seconds) != len(ledger.time) - 1 or not all(
                math.isclose(a, b, rel_tol=_TIME_RTOL, abs_tol=1e-12)
                for a, b in zip(seconds, ledger.time[1:], strict=True)
            ):
                raise ValueError(f"{case_id}: {source} and {LOG_NAME} times disagree")

        xx, yy, zz, xy, yz, zx = np.moveaxis(printed.stress, -1, 0)
        if max(np.abs(xy).max(), np.abs(yz).max()) * to_si["stress"] > (
            _MAX_OUT_OF_PLANE_SHEAR
        ):
            raise ValueError(f"{case_id}: shear out of the (r, z) plane")
        zero = np.zeros_like(xx)
        stress = np.stack([xx, zz, yy, zx, zero, zero], axis=-1)

        velocity = np.zeros_like(wedge.coords)
        for nodes, dof, value in state.velocity:
            velocity[np.isin(wedge.front, list(nodes)), dof - 1] = value
        response = Response(
            time=np.array(ledger.time),
            node={
                "displacement": _with_initial(
                    _project(fields["displacement"], wedge), to_si["length"]
                ),
                "velocity": _with_initial(
                    _project(fields["velocity"], wedge), to_si["velocity"], velocity
                ),
                "acceleration": _with_initial(
                    _project(fields["acceleration"], wedge), to_si["acceleration"]
                ),
            },
            element={
                "solid": {
                    "stress": _with_initial(stress, to_si["stress"]),
                    "effective_plastic_strain": _with_initial(
                        printed.plastic_strain, 1.0
                    ),
                }
            },
            globals_={
                **{
                    f"{term}_energy": np.array(ledger.terms[term], dtype=np.float32)
                    for term in ("kinetic", "internal", "contact")
                },
                "total_energy": np.array(ledger.solver_total, dtype=np.float32),
                "reaction_force_2_wall": _with_initial(
                    printed.reaction[:, 2], to_si["force"] * wedge.revolution_factor
                ),
            },
        )
        keep = trim_off_interval_end_frame(response.time, case_id)
        response.time = response.time[:keep]
        for series in (response.node, response.element["solid"], response.globals_):
            for name, values in series.items():
                series[name] = values[:keep]

        part = facts.parts[0]
        case = Case(
            metadata=Metadata(
                case_id=case_id,
                dimension=2,
                provenance=Provenance(
                    "CalculiX", log.version or "unknown", generation_date
                ),
                source_units=source_units,
                source_deck=deck_text,
                dataset_id=dataset_id,
            ),
            nodes=Nodes(coords=wedge.coords * to_si["length"], node_id=wedge.front),
            elements={
                "solid": ElementBlock(
                    connectivity=wedge.quads,
                    element_id=wedge.element_id,
                    part_id=np.full(len(wedge.element_id), part.part_id, np.int64),
                )
            },
            materials=[_material(material) for material in facts.materials],
            response=response,
        )
        validate(case)
        return case
