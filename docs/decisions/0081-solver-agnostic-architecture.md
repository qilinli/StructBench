# 0081 — Solver-Agnostic Architecture

**Status**: Accepted (2026-12-28)
**Type**: Durable
**Date**: 2026-12-28
**Amends**: 0068 (clause 2's no-abstraction answer is superseded by a Solver protocol), 0079 (clause 6's no-abstraction answer and clause 7's open stage question)

**Your call**:
1. StructBench adopts a `Solver` protocol with a runtime registry and dependency injection across `datagen`, `core`, and `verification`. Reversing means returning to solver-specific imports in pipeline stages and verification.
2. The protocol and registry live at `core` or a new lower shared layer, never inside `datagen`. Reversing breaks the existing import-boundary rules between `verification` and `datagen`.
3. The interface is shaped by consumer needs across the shipped solvers (Abaqus, LS-DYNA, and OpenCourant), with concrete method signatures deferred to a follow-up ADR.

## Context

StructBench's data-generation pipeline (`datagen/`), `core/io/`, and `verification/` currently have Abaqus hardcoded throughout. The goal is a solver-agnostic system.

`datagen` is a clean leaf package with no reverse imports from production `src/` (enforced by `tests/test_datagen_import_boundary.py`). `verification` sits below `datagen` (enforced by `tests/test_verification_import_boundary.py`) and imports Abaqus modules directly. Any shared solver abstraction must therefore live at `core` or a new lower layer that `core`, `verification`, and `datagen` can all import.

## Decision

1. **Factory with dependency injection.** A `Solver` protocol defines the contract between consumers and solvers. A registry maps solver names to concrete implementations at runtime.
2. **No concrete solver imports in consumers.** `datagen`, `core`, and `verification` receive the solver via injection and never import concrete solver modules directly.
3. **Layer placement.** The `Solver` protocol and registry live at `core` or a new shared lower layer — not inside `datagen`.
4. **Consumer-driven shape.** The interface is shaped by what consumers (`datagen`, `core`, `verification`) need, not by mirroring any single solver's workflow.
5. **Initial solvers.** Abaqus, LS-DYNA, and OpenCourant are the initial supported solvers.
6. **Interface deferred.** A follow-up ADR will define the concrete `Solver` interface and method signatures.

## Consequences

- Consumers become swappable across solvers and mockable in unit tests.
- Existing Abaqus-specific tests (and import-boundary tests if a new layer is added) need rewriting.
- The CLI and sweep provenance recording must become solver-generic so stages can resolve the active solver without assuming Abaqus.
- Stage functions gain injected solver dependencies.
- Solver implementations must be stateless so parallel runs in `datagen/run.py` are thread-safe.
