"""``structbench.verification`` imports only ``core`` and ``datasets`` (ADR-0066),
and no solver's own code: it is handed a ``SolverRegistry`` (ADR-0082).

Unlike ``test_torch_free_core.py`` this resolves *relative* imports, because a
``from ..benchmarks import x`` is exactly the edge the rule forbids.
"""

from __future__ import annotations

import ast
import importlib
import pathlib
import re

import pytest

from test_solver_import_boundary import _imports

_SRC = pathlib.Path("src")
_ALLOWED = {"core", "datasets", "verification"}
#: Code that knows one solver or one source: a solver's package, or the
#: MeshGraphNets reader in ``core.io``.
_SOLVER_CODE = re.compile(r"structbench\.(solvers|core\.io\.meshgraphnets)(\..+)?")


def _first_party_targets(path: pathlib.Path, src: pathlib.Path) -> set[str]:
    """Top-level ``structbench`` subpackages one module imports.

    ``path`` is a module under ``src/structbench``; relative imports are
    resolved against its own package.
    """
    package = list(path.relative_to(src).parts[:-1])  # e.g. [structbench, verification]
    targets: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                if node.module:
                    names = [".".join([*base, node.module])]
                else:  # "from .. import core"
                    names = [".".join([*base, alias.name]) for alias in node.names]
            else:
                names = [node.module or ""]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[0] == "structbench" and len(parts) > 1:
                targets.add(parts[1])
    return targets


def test_the_resolver_sees_relative_and_absolute_imports(
    tmp_path: pathlib.Path,
) -> None:
    module = tmp_path / "src" / "structbench" / "verification" / "measures" / "m.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        "from ...benchmarks import get_benchmark\n"
        "from ..results import Verdict\n"
        "from ... import eval\n"
        "import structbench.models.cgn\n"
        "import numpy as np\n",
        encoding="utf-8",
    )
    assert _first_party_targets(module, tmp_path / "src") == {
        "benchmarks",
        "verification",
        "eval",
        "models",
    }


def test_verification_imports_only_core_and_datasets() -> None:
    modules = sorted((_SRC / "structbench" / "verification").rglob("*.py"))
    assert modules, "verification package not found - run pytest from the repo root"
    offenders = {
        str(path): sorted(_first_party_targets(path, _SRC) - _ALLOWED)
        for path in modules
        if _first_party_targets(path, _SRC) - _ALLOWED
    }
    assert not offenders, f"forbidden first-party imports: {offenders}"


def _solver_imports(path: pathlib.Path, src: pathlib.Path) -> set[str]:
    """The solver modules one module imports, by full dotted name.

    ``core.io`` re-exports a reader, so a name taken from a package counts as an
    import of the module that defines it.
    """
    package = list(path.relative_to(src).parts[:-1])
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        modules = _imports(node, package, src)
        found |= modules
        if isinstance(node, ast.ImportFrom):
            for module in modules:
                if module.split(".")[0] == "structbench":
                    loaded = importlib.import_module(module)
                    values = [getattr(loaded, a.name, None) for a in node.names]
                    found |= {str(getattr(v, "__module__", "")) for v in values}
    return {name for name in found if _SOLVER_CODE.fullmatch(name)}


@pytest.mark.parametrize(
    ("code", "target"),
    [
        ("from ...solvers.abaqus._run import CONTACT_OUTPUTS", "solvers.abaqus._run"),
        ("from ...solvers import lsdyna", "solvers.lsdyna"),
        ("import structbench.core.io.meshgraphnets", "core.io.meshgraphnets"),
        ("from structbench import solvers", "solvers"),
        ("def f():\n    from ...solvers import default_registry", "solvers"),
        ("import structbench.solvers.abaqus.input", "solvers.abaqus.input"),
        # Neither statement names the module that defines what it takes.
        ("from ...core.io import parse_meta", "core.io.meshgraphnets"),
        ("from ...solvers.lsdyna import read_input_facts", "solvers.lsdyna._run"),
    ],
)
def test_a_solver_import_is_named(
    tmp_path: pathlib.Path, code: str, target: str
) -> None:
    src = tmp_path / "src"
    solvers = ("solvers/__init__", "solvers/abaqus/_run", "solvers/lsdyna/__init__")
    for name in (*solvers, "verification/measures/m"):
        path = src / "structbench" / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    path.write_text(code, encoding="utf-8")
    named = _solver_imports(path, src)
    assert f"structbench.{target}" in named


@pytest.mark.parametrize(
    "code",
    [
        "from ...core import InputFacts, SolverRegistry, read_case",
        "from ...core.io import load_run_evidence",
        "from ...core.io._common import mint_ids",
    ],
)
def test_the_neutral_core_is_not_solver_code(tmp_path: pathlib.Path, code: str) -> None:
    path = tmp_path / "structbench" / "verification" / "measures" / "m.py"
    path.parent.mkdir(parents=True)
    path.write_text(code, encoding="utf-8")
    assert _solver_imports(path, tmp_path) == set()


def test_verification_imports_no_solver() -> None:
    modules = sorted((_SRC / "structbench" / "verification").rglob("*.py"))
    assert modules, "verification package not found - run pytest from the repo root"
    offenders = {
        str(path): sorted(_solver_imports(path, _SRC))
        for path in modules
        if _solver_imports(path, _SRC)
    }
    assert not offenders, f"solver code imported: {offenders}"
