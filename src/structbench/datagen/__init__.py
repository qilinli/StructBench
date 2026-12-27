"""Data generation: from a dataset definition to verified canonical cases.

Solver-agnostic stages live here (sampling, generate, run, convert, verify,
archive, the definition contract and its scaffold); what knows one solver lives
in ``structbench.solvers`` and reaches a stage as a ``Solver`` (ADR-0082).
Nothing here is imported by the rest of the package: ``datagen`` sits beside
``eval`` and ``benchmarks`` in the layering (ADR-0071).
"""
