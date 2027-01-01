"""The OpenCourant example problem: a rod striking a frictionless rigid wall.

The four hooks the pipeline calls are ``input_deck``, ``mesh``, ``qoi`` and
(optionally) ``feasible``. The rod is axisymmetric. OpenCourant runs it as a wedge
two degrees wide, which ``structbench.solver.opencourant._rod_deck`` writes, and
``convert`` stores the wedge's front face as a 2D case. ``mesh`` is that face: r
along 1, z along 2; the impact face is z = 0 and the rod moves in -z.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from structbench.core import Case
from structbench.datagen.abaqus import deck
from structbench.solver.opencourant._rod_deck import RodImpact

ACROSS_RADIUS = 4  # elements across the radius at level 1
PRODUCTION = "2"  # the level of a case that names none; levels.production


def _rod(params: dict[str, Any]) -> RodImpact:
    """Square elements of edge R / (4 * refine); level k nests level 1 exactly.

    The stable step shrinks with the elements, so the fixed step does too. A
    refinement that is a power of two keeps it an exact binary fraction.
    """
    length, radius = float(params["L"]), float(params["D"]) / 2.0
    refine = int(params.get("refine", PRODUCTION))
    interval = float(params["frame_interval"])
    return RodImpact(
        radius=radius,
        length=length,
        n_r=ACROSS_RADIUS * refine,
        n_z=refine * round(ACROSS_RADIUS * length / radius),
        youngs=float(params["E"]),
        poisson=float(params["nu"]),
        density=float(params["rho"]),
        yield_stress=float(params["sigma0"]),
        hardening=float(params["H"]),
        v0=float(params["v0"]),
        end_time=interval * int(params["n_intervals"]),
        output_interval=interval,
        time_step=float(params["time_step"]) / refine,
        wedge_angle_deg=float(params["wedge_angle_deg"]),
        initial_gap=float(params["initial_gap"]),
    )


def mesh(params: dict[str, Any]) -> deck.QuadMesh:
    """The deck's nodes and cells. The deck numbers the cells on the axis first."""
    rod = _rod(params)
    return deck.structured_quad_mesh(
        rod.n_r, rod.n_z, 0.0, rod.radius, 0.0, rod.length
    )


def feasible(params: dict[str, Any]) -> bool:
    """No limit in the example; a dataset states its own here (see the design)."""
    return True


def input_deck(params: dict[str, Any], variant: str | None) -> str:
    return _rod(params).input_deck()


def qoi(case: Case) -> dict[str, float]:
    """Final length and impact-face radius at the last frame, in the case's units."""
    assert case.response is not None
    x0 = case.nodes.coords
    used = np.unique(case.elements["solid"].connectivity)
    x = x0[used] + case.response.node["displacement"][-1][used]
    face = np.isclose(x0[used, 1], x0[used, 1].min())
    return {
        "final_length": float(np.ptp(x[:, 1])),
        "face_radius": float(x[face, 0].max()),
    }
