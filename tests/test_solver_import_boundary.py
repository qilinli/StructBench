"""Who may import a solver, and what a solver may import (ADR-0082).

``structbench.solvers`` imports only ``core``. Outside it, two composition roots
import the package itself, and only deck writers for a dataset's ``problem.py``
are reached by name. Nothing outside ``datagen`` imports ``datagen``.

No solver's parser lives in ``core.io``, where ``core`` would re-export it, and no
solver finds ``datagen`` by its name in a string, as ``importlib.resources`` would.

The package-level guards beside this file see ``structbench.<package>`` only;
these rules need the full dotted name, so the module has its own resolver.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

_SRC = pathlib.Path("src")
_COMPOSITION_ROOTS = {"cli/datacheck.py", "datagen/_wiring.py"}
_DECK_SHIM = "datagen/abaqus/deck.py"
_PROBLEM = re.compile(r"datagen/examples/[^/]+/problem\.py")
_DECK = re.compile(r"structbench\.solvers\.[a-z0-9]+\.deck")
_NEVER_IN_SOLVERS = {"torch", "torch_geometric", "scipy"}
#: Where the parsers were before ``solvers/`` (ADR-0082).
_OLD_PARSERS = {
    f"structbench.core.io.{name}"
    for name in ("abaqus", "abaqus_run", "lsdyna", "lsdyna_run")
}


def _is_module(name: str, src: pathlib.Path) -> bool:
    path = src.joinpath(*name.split("."))
    return path.is_dir() or path.with_suffix(".py").is_file()


def _imports(node: ast.AST, package: list[str], src: pathlib.Path) -> set[str]:
    """Full dotted names of the modules one statement imports.

    ``from a import b`` names ``a.b`` when that is a module on disk, else ``a``.
    """
    if isinstance(node, ast.Import):
        return {alias.name for alias in node.names}
    if not isinstance(node, ast.ImportFrom):
        return set()
    base = package[: len(package) - (node.level - 1)] if node.level else []
    module = ".".join([*base, *([node.module] if node.module else [])])
    names = {f"{module}.{alias.name}" for alias in node.names}
    return {name if _is_module(name, src) else module for name in names}


def _under(name: str, package: str) -> bool:
    return name == package or name.startswith(f"{package}.")


def _allowed(where: str, target: str) -> bool:
    """Whether ``where``, a path under ``structbench/``, may import ``target``."""
    if any(_under(target, old) for old in _OLD_PARSERS):
        return False
    if where.startswith("solvers/"):
        if _under(target, "structbench"):
            return _under(target, "structbench.core") or _under(
                target, "structbench.solvers"
            )
        return target.split(".")[0] not in _NEVER_IN_SOLVERS
    if _under(target, "structbench.datagen"):
        return where.startswith("datagen/")
    if target == "structbench.solvers":
        return where in _COMPOSITION_ROOTS
    if _under(target, "structbench.solvers"):
        if where == _DECK_SHIM:
            return target == "structbench.solvers.abaqus.deck"
        return bool(_PROBLEM.fullmatch(where) and _DECK.fullmatch(target))
    return True


def _offenders(src: pathlib.Path) -> set[tuple[str, str]]:
    root = src / "structbench"
    found = set()
    for path in sorted(root.rglob("*.py")):
        where = path.relative_to(root).as_posix()
        package = list(path.relative_to(src).parts[:-1])
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            for target in _imports(node, package, src):
                if not _allowed(where, target):
                    found.add((where, target))
        # The ODB exporter runs under Abaqus's own Python and may import its
        # module inside a function; at module level nothing here could load it.
        if where.startswith("solvers/"):
            for node in tree.body:
                if "odbAccess" in _imports(node, package, src):
                    found.add((where, "odbAccess"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and "structbench.datagen" in str(
                    node.value
                ):
                    found.add((where, "structbench.datagen"))
    return found


def test_the_package_keeps_the_solver_boundary() -> None:
    assert (_SRC / "structbench" / "solvers").is_dir(), "run pytest from the repo root"
    assert _offenders(_SRC) == set()


def test_no_solvers_parser_is_left_in_core() -> None:
    io = _SRC / "structbench" / "core" / "io"
    assert (io / "hdf5.py").is_file(), "run pytest from the repo root"
    left = {name for name in _OLD_PARSERS if _is_module(name, _SRC)}
    assert left == set()
    import structbench.core as core

    named = {
        name
        for name in core.__all__
        if "structbench.solvers" in str(getattr(getattr(core, name), "__module__", ""))
    }
    assert named == set()


@pytest.fixture
def tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """A source tree with one solver, whose deck writer and reader exist."""
    src = tmp_path / "src"
    for name in ("core/solver", "solvers/abaqus/deck", "solvers/abaqus/input"):
        path = src / "structbench" / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (src / "structbench" / "datagen").mkdir()
    return src


def _write(src: pathlib.Path, where: str, code: str) -> None:
    path = src / "structbench" / where
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")


@pytest.mark.parametrize(
    ("where", "code"),
    [
        ("solvers/abaqus/runner.py", "from ...core.solver import LaunchSpec"),
        ("solvers/abaqus/runner.py", "from . import deck"),
        ("solvers/abaqus/exporter.py", "def f():\n    import odbAccess"),
        ("cli/datacheck.py", "from ..solvers import default_registry"),
        ("datagen/_wiring.py", "from structbench.solvers import default_registry"),
        ("datagen/abaqus/deck.py", "from structbench.solvers.abaqus.deck import num"),
        (
            "datagen/examples/rod/problem.py",
            "from structbench.solvers.abaqus import deck",
        ),
        ("datagen/run.py", "from structbench.datagen import generate"),
    ],
)
def test_an_allowed_import_passes(tree: pathlib.Path, where: str, code: str) -> None:
    _write(tree, where, code)
    assert _offenders(tree) == set()


@pytest.mark.parametrize(
    ("where", "code", "target"),
    [
        ("solvers/abaqus/runner.py", "import torch", "torch"),
        ("solvers/abaqus/runner.py", "from scipy.stats import qmc", "scipy.stats"),
        ("solvers/abaqus/runner.py", "import odbAccess", "odbAccess"),
        ("solvers/abaqus/runner.py", "from ... import datagen", "structbench.datagen"),
        (
            "solvers/abaqus/exporter.py",
            "from importlib import resources\n"
            "HERE = resources.files('structbench.datagen.abaqus')",
            "structbench.datagen",
        ),
        (
            "core/io/evidence.py",
            "import structbench.core.io.lsdyna_run",
            "structbench.core.io.lsdyna_run",
        ),
        (
            "solvers/abaqus/runner.py",
            "from structbench.verification import measures",
            "structbench.verification",
        ),
        (
            "core/registry.py",
            "from ..solvers import default_registry",
            "structbench.solvers",
        ),
        ("datagen/run.py", "from structbench import solvers", "structbench.solvers"),
        (
            "cli/datacheck.py",
            "from ..solvers import abaqus",
            "structbench.solvers.abaqus",
        ),
        (
            "datagen/_wiring.py",
            "import structbench.solvers.abaqus.deck",
            "structbench.solvers.abaqus.deck",
        ),
        (
            "datagen/examples/rod/problem.py",
            "from structbench.solvers.abaqus import input",
            "structbench.solvers.abaqus.input",
        ),
        (
            "datagen/abaqus/deck.py",
            "from structbench.solvers.abaqus.input import x",
            "structbench.solvers.abaqus.input",
        ),
        ("eval/force.py", "from ..datagen import mesh", "structbench.datagen"),
    ],
)
def test_a_forbidden_import_is_named(
    tree: pathlib.Path, where: str, code: str, target: str
) -> None:
    _write(tree, where, code)
    assert _offenders(tree) == {(where, target)}
