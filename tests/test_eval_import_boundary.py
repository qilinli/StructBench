"""``structbench.eval`` does not import ``benchmarks`` (ADR-0032, note of 2026-12-28).

``benchmarks`` imports ``eval``; this is the side that keeps the two from
forming a cycle. The resolver is the verification boundary test's, so
relative imports count.
"""

from __future__ import annotations

import pathlib

from test_verification_import_boundary import _first_party_targets

_SRC = pathlib.Path("src")
_ALLOWED = {"core", "datasets", "verification", "eval"}


def test_eval_imports_only_what_sits_below_it() -> None:
    modules = sorted((_SRC / "structbench" / "eval").rglob("*.py"))
    assert modules, "eval package not found - run pytest from the repo root"
    offenders = {
        str(path): sorted(_first_party_targets(path, _SRC) - _ALLOWED)
        for path in modules
        if _first_party_targets(path, _SRC) - _ALLOWED
    }
    assert not offenders, f"forbidden first-party imports: {offenders}"
