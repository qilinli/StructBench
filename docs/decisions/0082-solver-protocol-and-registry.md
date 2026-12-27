# 0082 — Solver capability protocols, package layering, and runtime registry

**Status**: Accepted (2026-12-28)
**Type**: Durable
**Date**: 2026-12-28
**Amends**: 0010 (importable `solvers/` package), 0066 (clause 3 input-reader dispatch), 0068 (clause 5 exporter placement), 0069 (solver-generic sweep provenance), 0071 (solver-generic `dataset.toml` and CLI flags), 0079 (clauses 1, 5, and 7: `Solver.status`, `solvers/` placement, experimental datagen execution), 0081 (clause 6 concrete interface)

**Your call**:
1. Pure contracts and immutable `SolverRegistry` live in `core/solver.py`; concrete solver packages live in importable `src/structbench/solvers/` (amending 0010), wired only at `cli/datacheck.py` and `datagen/_wiring.py`. Reversing moves solver packages and rewrites import-boundary tests.
2. `Solver` composes eight optional capability protocols, deck audits move behind `InputReader` as neutral `InputFacts` records, and `v0.6.0` removes concrete solver exports from `core`, `core.io`, `verification.dataset`, and `datagen.cli` while requiring `*, registry` on `input_facts_for` and `measure_cases`. Reversing reintroduces solver imports in `verification` and requires another breaking API migration.
3. `dataset.toml`, sweep schemas (`structbench-provenance/4`, `sweep.json`, `convert_receipt.json`), and CLIs become solver-generic (`[dataset].dimension`, `[retention]`, `--solver-exe`, `--prune-raw`), lifting 0079 clause 7 so experimental solvers can run datagen stages while persisting `solver_status` and default-refusing raw pruning on experimental runs. Reversing strands new sweeps and breaks backward-compatible provenance parsing.

## Context

ADR-0081 adopted a `Solver` protocol, a runtime registry and dependency injection, and left the interface to this record.

Three facts shape the contract. First, the solvers have unequal capabilities: Abaqus requires a Python 3.10 `odbAccess` export and FlexNet redaction; CalculiX reads `.frd`/`.dat`/`runner.log` directly in Python 3.12 with no export step and enters as experimental (ADR-0079); LS-DYNA supplies verification and ingestion readers without a runner; and COMSOL/MeshGraphNets has no deck reader. Second, `verification/measures/integrity.py` imports Abaqus constants and branches on solver names because `InputFacts` exposes raw solver tokens and overloads `None` for initial conditions. Third, sweep-only `datagen` stages never read `dataset.toml`, while `abaqus-provenance/3` omits `solver`, `solver_status`, and `dimension`.

## Decision

1. **Two-tier placement and shared extractions.** Pure contracts (`Solver`, capability `Protocol`s, frozen value objects, `normalise_solver_id`, immutable `SolverRegistry`) live in `src/structbench/core/solver.py` and re-export from `structbench.core`. Concrete solver packages (`abaqus/`, `lsdyna/`, `calculix/`, holding parsers, converters, runners, conformance checks, archivers, deck writers and Abaqus's Python 3.10 `odb_export.py`) and `@cache def default_registry()` live in `src/structbench/solvers/`. Shared helpers extract to `core/units.py`, `core/io/_common.py`, `core/io/hdf5.py`, and `datagen/mesh.py`.
2. **AST-enforced import boundaries.** `solvers/` imports only `core/` and `solvers/`, staying `torch`-free, `scipy`-free, and free of `structbench.datagen`. `core/`, `verification/`, and `validation/` never import `solvers/`. Only `cli/datacheck.py` and `datagen/_wiring.py` may import top-level `structbench.solvers`. Deck-helper imports (`structbench.solvers.<name>.deck`) are permitted only in `datagen/examples/*/problem.py` and the acyclic `datagen/abaqus/deck.py` compatibility shim; no other module outside `solvers/` imports concrete solver submodules. No module outside `datagen/` imports `structbench.datagen`.
3. **Frozen eight-slot `Solver` facade.** `Solver` is `@dataclass(frozen=True)` with `name`, `display_name`, `aliases`, ADR-0079 `status: Literal["admitted", "experimental"]`, `deck_extension`, and eight optional stateless capability slots: `input_reader`, `evidence_reader` (supporting `include_ledger` and `archived`), `converter` (pure, calling `validate(case)`), `runner` (returning pure `LaunchSpec` with `env` and `cleanup_commands`, plus `resolve_executable` and `build_terminate_command`), `exporter` (`None` for direct-read solvers), `conformance` (`needs_separate_deck`, pure `ConformanceProbeResult` with `extra_failures`), `archiver` (`ArchivePlan`, redaction, atomic `vouch_for_prune`), and `template` (`ExampleScaffoldTemplate`). A capability a solver lacks is `None`, never a stub that raises; `datagen/run.py` owns subprocess handles and signals.
4. **Immutable registry and fail-closed dispatch.** `SolverRegistry` (backed by `MappingProxyType`, deriving copies via `with_solver`) separates strict `get_exact`/`require` from normalised alias `get`/`resolve_input_reader`, resolves an unknown solver to `None`, reported as `AbsenceReason.UNSUPPORTED` (ADR-0068 clause 3), and replaces `definition.py`'s solver tuples. `default_registry()` holds `abaqus` and `lsdyna`, both `admitted`, and `calculix` (alias `ccx`), `experimental`.
5. **Solver-neutral verification records.** `InputFacts` replaces raw output-token and flat initial-condition fields with `EvidenceRequestAudit` (lowercase detail tokens) and `InitialStateFacts`. `verification/measures/integrity.py` drops all solver imports and name branches; `measure_case()` stays pure.
6. **Solver-generic schemas, CLI, and retention safety.** `dataset.toml` adds `[dataset].dimension`, `symmetry = "3d"`, and `[retention]` (`fraction`, `seed`, `cases`, keeping `odb_*` aliases). Sweeps write `sweep.json`, `structbench-provenance/4` (`solver`, `solver_status`, `dimension`, `deck_sha256`), `run.json` (`solver`, `solver_version`, `stand_in` via `is_stand_in_command`), and `convert_receipt.json` (raw-to-`.h5` SHA-256 receipt). Sweep-only stages resolve the solver fail-closed, inferring `"abaqus"` only for legacy `abaqus-provenance/1..3` or `--abaqus`. CLIs add `--solver-exe` and `--prune-raw` (retaining `--abaqus` and `--prune-odb`); archives write to `raw/<name>/<solver>/<case_id>/`; `vouch_for_prune` default-refuses `experimental` solvers, and `archive` checks the receipt before it deletes a direct-read case's files. CalculiX refuses pruning outright, whatever the flag.

## Alternatives considered

- **Single monolithic `Solver` protocol.** Forces read-only (`lsdyna`) and direct-read (`calculix`) solvers into `NotImplementedError` stubs invisible to `mypy`.
- **Standalone `@runtime_checkable` role protocols.** `isinstance` ignores signatures, fragments registry lookup, and complicates multi-role stages like `preflight`.
- **Concrete solvers inside `core/`, or contracts inside `solvers/`.** Pollutes `core/` with subprocess/redaction code, or breaks `verification`'s package boundary and `docs/ARCHITECTURE.md`'s `__init__.py` rule.

## Consequences

- Durable commitments cover layer placement, AST boundaries, fail-closed registry dispatch, and persistent sweep/archive schemas; additive capability methods may evolve by dated note without superseding this record.
- Adding a solver adds one `src/structbench/solvers/<name>/` subpackage and one `default_registry()` entry, with zero edits to `core/`, `verification/`, or `datagen/` stage logic.
- `v0.6.0` removes concrete solver exports from `core` and `core.io`, because `solvers` imports `core`; `datagen/abaqus/deck.py` stays as a compatibility shim so external `problem.py` files keep working and their decks stay byte-identical.
