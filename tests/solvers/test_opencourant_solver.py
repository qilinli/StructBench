"""OpenCourant as the registry ships it."""

from __future__ import annotations

from structbench.solvers import default_registry
from structbench.solvers.opencourant import opencourant_solver
from structbench.solvers.opencourant.deck import RodImpact
from structbench.solvers.opencourant.input import OpenCourantInputReader

_CAPABILITIES = (
    *("input_reader", "evidence_reader", "converter", "runner"),
    *("exporter", "conformance", "archiver", "template"),
)

_ROD = RodImpact(
    radius=5.0,
    length=40.0,
    n_r=2,
    n_z=8,
    youngs=124000.0,
    poisson=0.34,
    density=0.00896,
    yield_stress=200.0,
    hardening=500.0,
    v0=150.0,
    end_time=2.0**-8,
    output_interval=2.0**-10,
    time_step=2.0**-20,
)


def test_opencourant_is_an_experimental_solver_that_generates_data() -> None:
    solver = opencourant_solver()
    assert (solver.name, solver.display_name) == ("opencourant", "OpenCourant")
    assert solver.aliases == ("openradioss",)
    assert solver.status == "experimental"
    assert solver.deck_extension == ".rad"
    assert solver.deck_filename("c01") == "c01_0000.rad"
    assert solver.supports_datagen is True


def test_only_the_exporter_is_missing() -> None:
    solver = opencourant_solver()
    missing = [name for name in _CAPABILITIES if getattr(solver, name) is None]
    assert missing == ["exporter"]
    assert solver.template is not None
    assert solver.template.example_name == "opencourant_rod"


def test_the_registry_resolves_opencourant() -> None:
    solver = default_registry().require("opencourant")
    assert default_registry().get("OpenCourant") is solver
    assert default_registry().get("openradioss") is solver
    assert default_registry().get("radioss") is None


def test_the_shipped_deck_is_read_as_opencourant() -> None:
    facts = OpenCourantInputReader().read_input_facts(
        _ROD.input_deck(), source_units="g-mm-ms"
    )
    assert facts.solver == "opencourant"
    assert facts.unparsable == frozenset()
    assert facts.dimension == 2
