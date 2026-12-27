"""``structbench.datagen`` imports ``core``, ``datasets``, ``verification`` and
``validation`` only (ADR-0071, plan 2a) -- never ``cli``, ``benchmarks``, ``eval``
or ``models``. The resolver is the verification boundary test's, so relative
imports count.

``structbench.solvers`` is reached from ``_wiring.py``, and a solver's ``deck``
module from an example's ``problem.py`` and the ``abaqus/deck.py`` shim
(ADR-0082). Which import each of them may make is the solver boundary test's
rule, applied here to ``datagen`` alone.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from test_solver_import_boundary import _allowed, _imports, _under
from test_verification_import_boundary import _first_party_targets

_SRC = pathlib.Path("src")
_ALLOWED = {"core", "datasets", "verification", "validation", "datagen"}


def _forbidden(path: pathlib.Path, src: pathlib.Path) -> set[str]:
    where = path.relative_to(src / "structbench").as_posix()
    package = list(path.relative_to(src).parts[:-1])
    tree = ast.parse(path.read_text(encoding="utf-8"))
    solvers = {
        target
        for node in ast.walk(tree)
        for target in _imports(node, package, src)
        if _under(target, "structbench.solvers") and not _allowed(where, target)
    }
    return (_first_party_targets(path, src) - _ALLOWED - {"solvers"}) | solvers


def test_datagen_imports_only_its_lower_layers() -> None:
    modules = sorted((_SRC / "structbench" / "datagen").rglob("*.py"))
    assert modules, "datagen package not found - run pytest from the repo root"
    offenders = {
        str(path): sorted(_forbidden(path, _SRC))
        for path in modules
        if _forbidden(path, _SRC)
    }
    assert not offenders, f"forbidden first-party imports: {offenders}"


_REGISTRY = "from structbench.solvers import default_registry"
_DECK = "from structbench.solvers.abaqus.deck import heading"
_PARSER = "import structbench.solvers.abaqus._adapter"


@pytest.mark.parametrize(
    ("where", "code", "forbidden"),
    [
        ("_wiring.py", _REGISTRY, set()),
        ("run.py", _REGISTRY, {"structbench.solvers"}),
        ("abaqus/deck.py", _DECK, set()),
        ("examples/rod/problem.py", _DECK, set()),
        ("_wiring.py", _DECK, {"structbench.solvers.abaqus.deck"}),
        ("generate.py", _DECK, {"structbench.solvers.abaqus.deck"}),
        ("convert.py", _PARSER, {"structbench.solvers.abaqus._adapter"}),
        ("examples/rod/problem.py", _PARSER, {"structbench.solvers.abaqus._adapter"}),
        ("examples/rod/problem.py", _REGISTRY, {"structbench.solvers"}),
        ("_wiring.py", "from ..cli import datacheck", {"cli"}),
    ],
)
def test_only_the_wiring_and_the_deck_writers_reach_a_solver(
    tmp_path: pathlib.Path, where: str, code: str, forbidden: set[str]
) -> None:
    path = tmp_path / "structbench" / "datagen" / where
    path.parent.mkdir(parents=True)
    path.write_text(code, encoding="utf-8")
    assert _forbidden(path, tmp_path) == forbidden
