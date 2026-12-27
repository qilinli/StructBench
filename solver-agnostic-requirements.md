# Solver-Agnostic Requirements (Temporary Spec)

## Goal

Make StructBench's data-generation pipeline, core I/O, and verification solver-agnostic. The internship brief ("Summer internship project - a second solver for StructBench") is a starting idea, not a hard scope ceiling. The final vision is a fully solver-agnostic system; we have freedom to shape the approach.

## Blast Radius

Three areas have Abaqus leakage:

- `datagen/` (`src/structbench/datagen/`): five stages (`run`, `convert`, `collect`, `verify`, `preflight`) import `core.io.abaqus` and `core.io.abaqus_run` directly; shell out to the `abaqus` binary; read `.sta`/`.msg`/`.dat` files; assume Abaqus folder layout and `.odb`/`.npz` artifacts.
- `core/io/`: contains Abaqus-specific modules (`abaqus.py`, `abaqus_run.py`) that `datagen` depends on.
- `verification/measures/integrity.py`: imports Abaqus output constants from `core.io.abaqus_run`, hardcodes solver checks for `lsdyna` and `abaqus`, contains an `_abaqus_requests` helper with Abaqus variable names like `ALLAE`.

Note: `datagen` is a clean leaf package (enforced by `tests/test_datagen_import_boundary.py`); nothing in production `src/` imports from it. The leakage is internal to `datagen` and downward into `core`/`verification`.

## Design Approach

- Define a solver capability/interface package that declares all solvers StructBench supports. This is the single place solver-specific code lives.
- `datagen`, `core`, and `verification` must not depend on any concrete solver; they consume only the interface.
- The interface is shaped by what the consumers (`datagen`, `core`, `verification`) actually need, NOT by unioning everything Abaqus exposes. Designing from Abaqus's surface risks baking its shape into the abstraction.
- Mechanism: dependency injection or adapter/facade pattern — to be researched; not decided yet.
- Initial experiment: support exactly two solvers — Abaqus (existing) and CalculiX (new second solver). Two solvers keeps the abstraction honest.
- The CalculiX copper rod run exists as a manual experiment (`scratch/solver-eval/calculix/2026-12-22/RESULTS.md`); the pipeline path from problem definition to CalculiX deck to `.h5` reader must become repeatable in code.
- Input: `dataset.toml` + `problem.py` (`problem.py` interface may change). Output: the standard `.h5` case file. The solver in between is injected.

## Deliverables

- Solver interface package with Abaqus and CalculiX adapters.
- Refactored `datagen`/`core`/`verification` consuming the interface.
- CalculiX reader producing the standard `.h5` case file, with tests.
- Seam map documenting what changed (from the brief, adjusted).
- An ADR in a later pass to formalize the interface decision.

## Out of Scope (for now)

Training ML models, reproducing the full dataset, setting pass/fail scoring rules.
