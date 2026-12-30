# ARCHITECTURE.md

*The technical spine of StructBench: package layout, module responsibilities, and the case schema. Decisions in this document are durable unless explicitly marked otherwise.*

---

## Purpose

This document describes how StructBench is structured at the code level: what modules exist, what each is responsible for, how they relate to each other, and what data structures they share. Architectural changes are recorded by editing this document and creating a corresponding ADR.

For coding conventions (style, testing, documentation expectations), see PRINCIPLES.md. For the philosophy behind these structural choices, see HARNESS.md.

---

## Package layout

```
src/structbench/
├── core/          # case schema, validation, HDF5 I/O + LS-DYNA adapter
├── benchmarks/    # benchmark problem definitions (split + protocol + card)
├── models/        # reference ML models (cgn/, mgn/, transolver/, geoflare/) + shared base (common/)
├── datasets/      # canonical loaders, windowing, normalization
├── verification/  # reference-data verification: measure, judge, report (ADR-0066)
├── validation/    # validation against experiments: reference sets, measures, deviation record (ADR-0072)
├── datagen/       # data-generation pipeline, structbench-datagen; per-solver subpackages (ADR-0071)
├── eval/          # metrics and evaluation protocols
├── viz/           # FEM-style visualization of physics fields
├── cli/           # command-line interfaces (structbench-train, datacheck)
└── config.py      # grouped run configuration: typed sections, strict loading (ADR-0032)
```

The `src/`-layout is used (rather than placing the package directly at repo root) to avoid common Python packaging pitfalls and to make the distinction between source code and other repo content explicit.

No namespace is reserved ahead of its implementation: a package is added when its first real content lands. The long-run direction beyond verification and validation — the surrogate placed inside structural-engineering workflows — is recorded in the README Roadmap under *Later*, and each piece of it becomes an ADR when picked up.

---

## Module responsibilities

### `core/`

Holds the foundational data structures and primitives that other modules depend on. The case schema lives here, along with schema validation, file I/O for the canonical HDF5 format, the neutral evidence records, the solver contract (`core/solver.py`: the frozen `Solver`, its capability protocols and the immutable `SolverRegistry`, ADR-0082), custom exceptions, and any logic that is genuinely cross-cutting. (Graph construction is *not* here — the native `radius_graph` lives with the model that uses it, `models/cgn/graph_ops.py`, ADR-0020.)

This module has no upstream dependencies within the package. Every other module may depend on `core/`; `core/` may not depend on any of them.

`core/` also stays free of the ML stack: it imports neither `torch` nor `torch_geometric`. Those are hard runtime dependencies of the package (ADR-0018) but are used only in the ML-facing layers (`datasets/`, `models/`, `eval/`). Keeping the substrate a pure `numpy`/`h5py` layer preserves the option to re-split the ML stack out later without touching `core/`.

### `benchmarks/`

Contains the definitions of benchmark problems. Each benchmark is a self-contained submodule that specifies: the problem statement, the parametric space, the data generation protocol, the train/val/test split, and references to its associated dataset. Benchmarks are resolved by name through a registry (`get_benchmark`, ADR-0024); each module ships a typed `BenchmarkCard` (ADR-0027) from which `docs/benchmarks.md` and per-archive metadata are generated. A benchmark may also be a *definition outside the package* — a directory holding `benchmark.py` that exports the same `SPEC`, named by path in the run config and loaded with the importer dataset definitions use (`core/definition_module.py`; ADR-0032 note, 2026-11-06). Such a benchmark is unadmitted: no registry row, no landing page, no results registry; the spec records the directory and its file hashes (`BenchmarkSpec.source`) and every run's record carries them, so a dataset can be trained on before it is admitted without any of its names entering the repository.

A benchmark module describes *what* the problem is. It does not include the data itself (that lives outside the repo: each benchmark's canonical archive is a self-contained `canonical/<benchmark>/` folder of `<case_id>.h5` files plus generated `README.md`, `card.json`, and license, per ADR-0031) or the models that solve it (those live in `models/`).

### `models/`

Reference ML models that establish baselines on the benchmarks. This is where the data-driven approaches live — GNN surrogates, transformer operators, and any other learned surrogate shipped as part of the platform. Each model is a self-contained submodule of tensor→tensor building blocks; its hyperparameter defaults live in the top-level `config.py` (ADR-0032), its training loop in `cli/training/`, and a blessed run's checkpoint is archived in the gitignored `models/` directory, its path recorded in the benchmark's results registry (ADR-0037). From v0.3 the module hosts both a message-passing GNN family and a transformer-operator family, because DeformingPlate's headline is cross-method comparison rather than a single baseline (ADR-0041).

The shipped submodules:

- `models/cgn` — **CGN** (Concrete Graph Network, Li et al. 2023, *Computers & Structures* 289, 107188, ADR-0034), the incumbent / reference GNN baseline for the SPH benchmarks (Taylor, wave-1D, notch-beam), built on the encode-process-decode GNS of Sanchez-Gonzalez et al. 2020. Its native `radius_graph` lives here (`models/cgn/graph_ops.py`, ADR-0020). CGN sits out the DeformingPlate comparison (a particle/radius-graph GNN would run off-native on a mesh task, ADR-0041).
- `models/mgn` — **MGN** (MeshGraphNet, Pfaff et al. 2021), the *blessed* DeformingPlate baseline, validated against published numbers by the ADR-0043 §8 gate; its mesh-edge construction lives in `models/mgn/mesh_ops.py`.
- `models/transolver` — a **native Transolver** (Physics-Attention transformer, Wu et al. 2024), a *provisional* DeformingPlate baseline (ADR-0041 step ②, ADR-0044): fidelity-vs-published is deferred because no published rollout number exists, and the family is flagged provisional in the results registry.
- `models/geoflare` — a **native GeoFLARE** (GeoTransolver with GALE_FA attention: GALE geometry-aware context cross-attention + FLARE low-rank self-attention, Adams et al. 2025 / Puri et al. 2025), the second *provisional* DeformingPlate baseline (ADR-0041 step ③, ADR-0045): a pure-torch port of NVIDIA PhysicsNeMo's shipped GeoFlare configuration, likewise provisional (no published rollout number to reproduce). Its deterministic ball query and per-example coordinate standardization live here (`models/geoflare/geo_ops.py`, ADR-0020 precedent).
- `models/common` — method-agnostic shared machinery. `CaseBoundSimulator` (`simulator_base.py`, ADR-0044) holds the per-case state contract — bind-per-case, reset-before-each-eval-pass, the ground-truth tripwire, scripted-velocity helpers, and checkpoint save/load — and is subclassed by `MeshSimulator`, `TransolverSimulator`, and `GeoFlareSimulator`.

Models in this module are reference implementations. They are not the only models that can be evaluated on a benchmark — external contributions are evaluated through the same protocols without being added here.

ML touch points outside this module: data preparation (turning canonical-format data into model-ready tensors) lives in `datasets/`; evaluation logic lives in `eval/`. Models consume tensors and produce predictions; they do not know how to load files or compute metrics.

### `datasets/`

Data loading and dataset management. Provides the abstractions that turn a canonical HDF5 file into objects models can consume, and caches normalization statistics. (Remote dataset references, version pinning, and integrity checks are part of the intended scope but are not yet implemented.)

The schema for what's *inside* the data files lives in `core/`. The mechanics of loading and serving that data live here.

**ML data flow.** A canonical case (strict SI, HDF5) is loaded and converted to a `CaseTrajectory` — positions in mm plus one auxiliary target field selected by name (`aux_field`, e.g. von Mises stress for Taylor), per the owning benchmark's spec (ADR-0019, ADR-0027) — so that ported CGN hyperparameters transfer without rescaling. On a mesh case an auxiliary name is a node field, or a registered field computed from the element block and projected onto the nodes by an area-weighted mean of the adjacent elements (2026-11-06): a smoothed proxy of the integration-point state that keeps its admissibility, monotonicity and tracelessness. A benchmark that declares an element site (`BenchmarkSpec.state_site = "element"`, ADR-0075) also has the loader read its `state_channels` per element, unprojected, into `CaseTrajectory.state` `(T, E, S)`; the nodal `aux` is then that block's projection, the cheap baseline view. The two-site mechanics every family shares, the projection in torch, the quad strain and rotation increments, the J2 radial return with the case's own law (`benchmarks/constitutive.py`), the corner-mean head and the two admissible forms of 2026-11-08 (a head read in admissible coordinates; a trial state the radial return projects), live in `models/common/two_site.py`; the Transolver flow map carries the element state across its anchors with `two_site_decoder` (plan 3a, 2026-11-07), scores it against the stored block and reports the projected view beside it. The trajectory is then split into overlapping windows (`WindowDataset`) and normalised via velocity/acceleration statistics (`compute_stats`). The windowed, normalised samples feed the CGN simulator (`models/cgn`), whose predictions are compared to ground truth by `eval.rollout` — a full autoregressive rollout returning a `RolloutResult` with per-step and cumulative RMSE plus the benchmark's QoI values and errors, and a teacher-forced `one_step_position_rmse` that isolates single-step accuracy (ADR-0019 §5). The benchmark module is responsible for supplying the train/val/test split and for encoding the boundary-condition feature that conditions each particle's neighbourhood message.

### `verification/`

Reference-data verification (ADR-0066): whether a simulation run can be trusted as reference data. Two verbs are kept strictly apart. **measure** turns a canonical case, the facts its solver input establishes (`core.InputFacts`, read fail-closed by the solver's input reader, which the caller's `SolverRegistry` supplies), and the benchmark's declarations and — where a dataset's glue under `tools/ingest/` has written one — the whitelisted run-evidence record (`core.RunEvidence`: solver identity, termination, diagnostics, time step, energy ledger; read from *text*, never a run directory, and holding no free text) into threshold-free `Measurement` records — a value, a typed absence, or not-applicable — one per row of the quantity catalogue (`quantities.py`, rows as data). **judge** turns those records and the platform criteria (`criteria.py`) into one of five verdicts and never touches data, so the committed record is the measurements JSON (`report.py`) and the reader-facing Markdown report is regenerated from it (`markdown.py`): a bottom line, findings in plain words, results by category, the numbers nobody has judged kept apart from the checks nobody could make.

What varies has one home each: solver vocabulary stays in `solvers/<name>/`; material-class semantics (what the state variable means, which yield law is assessable) in `materials.py`; run traits that scope reference levels in `traits.py`; array-level kernels, written on plain arrays so the model-side checks of ADR-0065 can reuse them, in `kernels.py`. Benchmarks declare facts; they cannot loosen a criterion.

Solution verification has two modules of its own, both threshold-free and on `Case` objects. `convergence.py` works across nested mesh levels (ADR-0071 clause 4): Richardson extrapolation with the observed order and its statuses (`monotone`, `oscillatory`, `diverging`, `flat`), nested-node matching, restriction of element fields onto the coarser mesh with axisymmetric or planar volume weights, and the pooled relative L2 of each stored field of a coarser solution against the finest. `temporal.py` works in time: when a response settles, when contact ends, how fast a global rises, and whether the stored frame interval resolves the response. The pipeline's `converge` and `preflight` stages do the pairing and the reading and apply the dataset's tolerances. The headline metric `relative_l2_pooled` (ADR-0055) lives in `kernels.py` and `eval.metrics` re-exports it, so `verification` never imports `eval`. `dataset.py` holds `declared_from_toml`, `measure_cases` and `input_facts_for`, the dataset-level entry that the `datacheck` CLI and `structbench-datagen verify` share.

`verification/` depends on `core/` and `datasets/` only, and sits below `eval/` and `benchmarks/` so both can import its result types and kernels without a cycle. It is distinct from `core/validation.py`, which checks that a case is a *valid schema instance*; this module asks whether the run behind it is *trustworthy*. The entry point is `python -m structbench.cli.datacheck measure|judge`.

### `validation/`

Validation against experiments (ADR-0072): whether a benchmark's reference *setup* reproduces what was measured in a physical test — the other half of ADR-0065's V&V identity, kept apart from `verification/`, which asks whether a run is internally sound. It holds reference-experiment sets as package data (`references/`: sources with DOIs and whether each was consulted directly, the licence the curves travel under, the extraction tool and its checks, the tests' conditions and measured outlines, caveats); measure families that apply the same function to a measured outline and to a canonical case's deformed boundary (`measures/taylor.py`: final length, largest radius, lateral radii at the source's fractions); `compare`, which takes pairs of (test, canonical case) per variant and reports each deviation and their spread, naming `aborted`, `missing` and `unmeasurable` pairs rather than skipping them; and `report`, a byte-stable `validation-record/1` JSON with a Markdown rendering. The command is `structbench-validate`. It reports and never judges: no acceptance level is ratified, for the reason ADR-0066 gives for reference levels. A dataset's record stays with the dataset until admission.

`validation/` depends on `core/` only (a test holds that boundary, like `verification/`'s), so a surrogate's predicted case goes through the same comparison as a reference case.

### `eval/`

Metrics and evaluation protocols. Each benchmark declares its own evaluation metrics; this module implements them in a model-agnostic way. Scoring and verifying an external submission (ADR-0074) are scripts outside the package, `tools/score_submission.py` and `tools/verify_submission.py`; cross-benchmark evaluation utilities are planned here (see the Roadmap section of README.md) but do not exist yet. `eval/sensitivity.py` is the gradient task family (ADR-0076): reference sensitivities of the quantities of interest by differences across a benchmark's sweep, with their declared errors and the judged/reported rule; the free-flight seed construction and the finite-difference measurement of a surrogate's own sensitivity; the committed reference record under `docs/gradients/`. A benchmark declares its instance as `BenchmarkSpec.gradient_family`; `structbench-train --mode gradient` evaluates a run against it. `eval/properties.py` is the properties block (ADR-0075 clause 6; plan 3c, 2026-11-09): one kernel per property over the rollout record (closure, error growth, the yield-violation and plastic-strain-decrease rates at the element site through the verification kernels, state sufficiency of a declared matched pair), each reporting `nan` where undefined and never gating. `evaluate` writes the `prop_*` keys the benchmark defines (`BenchmarkSpec.defined_properties`, with `property_tolerances` and `matched_initial_state_pairs` as its inputs) beside the accuracy metrics, and the results registries render them first. `eval/restart.py` is the restart task family (ADR-0075 clause 5; plan 3b, 2026-11-09): a restart is the existing rollout on a window of the trajectory from the anchor's history to the end of the horizon, re-bound to the simulator, so a two-site flow map restarts from the stored element state and every other scheme from the kinematic anchor (`restart_kind`); the module holds the window, the `restart_*` and `compose_*` keys and the semigroup error, `flow_map_rollout` takes a `frame_offset` for its anchor time, and `structbench-train --mode restart` runs the family over the anchors and horizons a definition declares (`BenchmarkSpec.restart_anchors`, `restart_horizons`, `restart_compositions`). A row's displacement is read from the case's frame 0 and not from the window's first frame, a composition row names its anchor (`compose_a{a}_T{T}_k{k}_<metric>`), the auxiliary block and the element state are also reported per channel, and `--save-restarts` saves every predicted window under `<out-dir>/restarts/` (2026-11-24). No shipped benchmark declares restarts. `eval/force.py` reads force from the state (2026-11-27): `internal_force` integrates an element stress field against the shape-function gradients on the deformed mesh, one implementation per element formulation a benchmark can declare (four-node quadrilaterals with one point, axisymmetric and plane strain), with the lumped nodal mass beside it. A quantity of interest is given, beside the positions and the case id, the element stress, the connectivity and the definition's named node sets (`QoiInputs.element_stress`, `cells`, `node_sets`; `BenchmarkSpec.node_sets`); the reference side is always the stored element stress, a two-site run's is its own element state and a nodal run's is its nodal stress averaged to the elements, which the metrics record as `qoi_stress_site`. The module's factories give the reaction at a node set, the force a declared rigid plane applies through the nodes on it and the force through a section as series (`BenchmarkSpec.qoi_series`), saved with each rollout as `series_<name>` and `series_true_<name>`, and their peak, mean and impulse as scalar quantities. Two properties are reported from the same module where a definition declares them: the normalised out-of-balance force at the free nodes of a `quasi_static` benchmark (`prop_force_balance_residual`) and the largest depth by which a node passes a declared rigid plane (`prop_plane_penetration`). No shipped benchmark declares either, and none is scored on a force.

`eval/` depends on `core/` (for the case schema) and `datasets/` (for ground truth access). It does not depend on `models/` — evaluation is a property of the benchmark, not the model.

### `viz/`

FEM-postprocessor-style visualization of particle physics fields (ADR-0022). Any figure that shows a physics quantity — von Mises stress, plastic strain, pressure — renders through this module, following the conventions structural engineers know from LS-PrePost and Abaqus/CAE: the jet rainbow color code (blue = low, red = high), a fringe bar with evenly spaced labelled levels, physical units in the working frame. A field registry (`FIELDS`) carries each quantity's label, unit, and tick format so figures stay consistent across runs and documents.

The `viz/` plotting core (`fringe.py`) depends on `core/` (reading canonical cases) and `datasets/` (working-frame conversions) only — it plots arrays, not models. Its `__main__` CLI entry and `compare.py` (several runs beside the reference on one case, and the choice of the cases to look at) additionally read `benchmarks/` and the top-level `config.py` to resolve a run's benchmark spec (the ADR-0032-era run-record resolver) and the rigid bodies the benchmark declares (`BenchmarkSpec.rigid_planes`), so the "does not depend on benchmarks/eval" rule holds for the plotting core but not for those two (see the dependency-graph note below). Its matplotlib dependency is the optional `viz` extra, never a hard runtime dependency: importing `structbench.viz` without matplotlib succeeds, and plotting calls raise with the install instruction.

### `solvers/`

What StructBench knows of each FEM solver (ADR-0081, ADR-0082). One package per solver, `abaqus/`, `lsdyna/` and `opencourant/`, exports a stateless `Solver`: a name, a status (`admitted` or `experimental`, ADR-0079) and eight capability slots, each filled or `None` — input reader, run-evidence reader, converter, runner, exporter, conformance checker, archiver, template. A solver with a runner, an evidence reader, a converter and an archiver can generate data; LS-DYNA has readers and a converter only. OpenCourant is experimental and reads its own files, so it has no exporter. The parsers are `_adapter.py` (raw results to `Case`) and `_run.py` (deck and printed files to `InputFacts` and `RunEvidence`), and `abaqus/` also holds the deck writers (`deck.py`) and the ODB exporter. `odb_export.py` is package data as much as code: Python 3.10, no imports from `structbench`, handed to `abaqus python` by the exporter.

`solvers/` imports only `core/`, and neither `torch` nor `scipy`. `default_registry()` holds the shipped solvers, and two composition roots call it, `cli/datacheck.py` and `datagen/_wiring.py`; everything else is handed a `Solver` or a `SolverRegistry`. The one import by name is a deck writer in a dataset's `problem.py`, or in the `datagen/abaqus/deck.py` shim that keeps older ones working. `tests/test_solver_import_boundary.py` enforces all of it.

### `datagen/`

The data-generation pipeline, `structbench-datagen` (ADR-0071). Solver-agnostic stages (`sampling`, `preflight`, `generate`, `run`, `follow`, `export`, `convert`, `verify`, `converge`, `archive`, `card`, `definition`, `provenance`, `template`, `cli`), each handed the `Solver` it works with: a stage's `main` takes the registry from `_wiring.py`, looks up the solver the definition or the sweep's records name, and hands it on. Abaqus is named in the stages only for its older flags and record keys, which are still read and written. `mesh.py` holds the mesh a `problem.py` returns, and `abaqus/deck.py` re-exports it with Abaqus's deck writers for definitions written before `solvers/`. `verify` runs the ADR-0066 instrument over a sweep. `preflight` is the preparation stage: it plans a case set from the pilot points, drives the other stages over it in a sub-sweep of its own, turns their records into verdicts with pure functions, and writes a stamp bound to both definition files' hashes; `generate` opens splits that are not probes only against a passing stamp, and `run` reads the same stamp for its free-space margin and its estimate. No stage imports `datagen/cli.py`; `preflight` and `follow` call the solver's exporter directly, and skip it when there is none. Its allowed dependencies are in the dependency graph below.

### `cli/`

Command-line entry points. Thin wrappers around functionality in the other modules. The CLI exposes `structbench-train` with `train`/`valid`/`rollout`/`gradient`/`restart` modes — training a baseline on a benchmark, evaluating it on the benchmark's splits, and the gradient (ADR-0076) and restart (ADR-0075) task families — and `structbench-datacheck measure|judge` (also `python -m structbench.cli.datacheck`) for the verification instrument. (Dataset/model listing operations are part of the intended scope but are not yet implemented.)

`structbench-train` is three parts (2026-11-23; a move of whole functions out of one file, no behaviour changed). `cli/train.py` is the command: the argument parser, `main`, and the public names re-exported (`train`, `evaluate`, the simulator builders, the config classes). `cli/training/` holds the training loops, one module per family and scheme (`cgn.py`, which also dispatches to the others; `mgn.py`; `transolver.py`, `transolver_tc.py`, `transolver_fm.py`; `geoflare.py`), the simulator builders (`builders.py`) and what the loops share (`common.py`: noise, schedules, divergence checks, the training-pool record, the time references). `cli/evaluation/` holds the evaluation of a trained run, one module per mode (`rollout.py` for `valid` and `rollout`, `gradient.py`, `restart.py`) over `run.py`, which finds the checkpoint, rebuilds the simulator from the run record and predicts one case. Evaluation imports from training and not the reverse. These drivers stay in `cli/` and not in `eval/` because they rebuild a model, which `eval/` may not depend on.

`cli/` depends on most other modules but is depended on by none. It is the outermost layer. `datagen/cli.py` and `validation/cli.py` are entry points of the same kind inside their own modules (`structbench-datagen`, `structbench-validate`). (`viz/` additionally carries its own `__main__` so `python -m structbench.viz` can regenerate a run's standard figures without a console-script entry.)

### `config.py`

A single top-level module (not a package) holding the grouped run configuration: the typed `[run]`/`[model]`/`[train]`/`[protocol]` sections, strict TOML loading and validation, the model-family registry, and run-record read/write (ADR-0032). Validating a config reads `benchmarks/` (the run's benchmark and its constitutive law) and `datasets/` (the auxiliary-field vocabulary), through imports inside the functions that need them; neither imports `config.py`. It is imported by `cli/` (to load a run config) and `viz/__main__` (to read a run record). It sits below `cli/` and `viz/` in the dependency graph, above `benchmarks/` and `datasets/`.

---

## Interface discipline

Cross-module imports follow a moderate-coupling rule: one module imports another's public names and none of its private ones.

- A public name is one without a leading `_`, in the module's `__init__.py` or in one of its files. Importing it from the file that defines it (`from ..eval.coverage import coverage`) is as good as importing it from the package (reworded 2026-12-28: about half of the cross-module imports already did, and the rule had said `__init__.py` only).
- A module's `__init__.py` re-exports the names most callers need, and is where its responsibility is stated.
- Symbols whose names start with `_` are private and cannot be imported across module boundaries, even if Python permits it.
- Within a module, internal files may import from each other freely; the discipline applies only at module boundaries.

This is enforceable by convention, not by tooling. Violations are caught during review or, later, by linting rules that flag forbidden imports.

The rule's purpose is to make refactoring tractable: a change to a private helper inside one module should never break another module. If a refactor requires touching multiple modules' internals, the design has leaked something it shouldn't have, and the public API should be reconsidered before the refactor proceeds.

---

## Dependency graph

Allowed import directions between modules:

```
                    cli/                               datagen/
                     │                                    │
       ┌─────────────┼─────────────┬─────────────┐        ├──────────────┐
       ▼             ▼             ▼             ▼        │              ▼
  benchmarks/      eval/        models/        viz/       │         validation/
       │             │             │             │        │              │
       └──────┬──────┘             │             │        │              │
              ▼                    │             │        │              │
        verification/ ◄────────────┼─────────────┼────────┘              │
              │                    │             │                       │
              └─────────────┬──────┴─────────────┘                       │
                            ▼                                            │
                        datasets/                                        │
                            │                                            │
                            ▼                                            │
                         core/ ◄─────────────────────────────────────────┘
```

Rules:

- `core/` has no upstream dependencies within the package.
- `datasets/` depends only on `core/`.
- `models/` and `viz/`'s plotting core may depend on `core/` and `datasets/` only — a model is not coupled to a specific benchmark, and visualization plots arrays rather than models.
- `verification/` depends only on `core/` and `datasets/` (ADR-0066); `benchmarks/` and `eval/` may depend on it (they also reach `datasets/` directly), `models/` and `viz/` do not. An import-boundary test enforces its side.
- `solvers/` depends only on `core/` (ADR-0082). Besides `datagen/`, only `cli/datacheck.py` imports it. An import-boundary test enforces both.
- `validation/` depends only on `core/` (ADR-0072), so a predicted case and a reference case go through the same comparison. An import-boundary test enforces it.
- `datagen/` may depend on `core/`, `datasets/`, `verification/` and `validation/` (ADR-0071), and on `solvers/` through `datagen/_wiring.py`, which hands the stages their solver registry (ADR-0082), and for deck writers alone in `datagen/abaqus/deck.py` and the examples' `problem.py`; nothing depends on it. An import-boundary test enforces it.
- `eval/` may depend on `core/` and `datasets/`; it does not depend on `models/` (evaluation is a property of the benchmark, not the model).
- `benchmarks/` may depend on `eval/` (ADR-0032, note of 2026-12-28): a benchmark declares its quantities of interest, its coverage, its gradient family and its restart kinds with the types and functions `eval/` implements. `eval/` does not import `benchmarks/`, so the two form no cycle; it takes what a benchmark declares as arguments. An import-boundary test enforces that side.
- `config.py` (top-level module) may depend on `benchmarks/` and `datasets/`, which do not depend on it, and sits below `cli/` and `viz/`.
- `cli/` may depend on any other module. It is the assembly point. `viz/`'s `__main__` entry likewise reaches up into `benchmarks/` and `config.py` for run-record resolution, so as an entry point it behaves like `cli/` rather than like the `viz/` plotting core.

Cycles are not permitted. If a proposed dependency would create a cycle, the design is wrong and must be reconsidered.

---

## Position of the FEM solver

StructBench treats the FEM solver as an external data source rather than as a package component. The package consumes data in a canonical format (the case schema, persisted as HDF5); how that data was originally produced — by which solver, with what input deck, on what compute resource — is upstream of the package's concerns.

Solver-related code is split across four locations:

- **`datagen/`** inside the package holds the data-generation pipeline (ADR-0069, ADR-0071): sampling, deck generation with provenance, the job runner, conversion, verification, archive, and the dataset-definition contract with its scaffold and check. A dataset is a definition (`dataset.toml`, `problem.py`) that the pipeline consumes; definitions may live outside the repository. The package still depends on no solver: `datagen` shells out to one.
- **`solvers/<name>/`** inside the package holds everything that knows one solver: the parsers of its decks and results, the converter to the canonical case, its command lines, its deck writers and, for Abaqus, the ODB exporter, which runs under the solver's own Python.
- **`tools/ingest/`** keeps only glue that is not importable: the per-dataset converters and collectors of the datasets that predate `datagen` (the three LS-DYNA sweeps and MeshGraphNets `deforming_plate`). It ingests existing solver output; a dataset `datagen` produces never gains a folder there. The solvers' standard input blocks are `docs/datagen/{lsdyna,abaqus}-conformance.md`.
- **`core/io/`** inside the package holds the readers and writers for the canonical HDF5 format, and the MeshGraphNets reader, which converts an existing dataset rather than a solver's output.

This separation enforces the solver-agnostic posture committed to in ADR-0004. The package depends on no solver. A further solver is one more package under `solvers/` and one more entry in `default_registry()`; no stage or measure changes for it.

Cluster job scripts for training runs live under **`tools/hpc/`** (job scripts and environment setup, one subfolder per cluster), beside the other scripts that are run but not shipped; they are launched by path from the repo root and record the commit they ran. None is tracked at present: the one cluster's scripts (`tools/hpc/dug/`) were removed on 2026-12-27 with its account and remain in git history. Nothing is named `deploy/`: deploying a surrogate into an engineering workflow (README Roadmap, *Later*) is a different concern from launching training jobs, and the name stays free for it.

---

## Case schema

The case schema is the central data structure that all modules read or write — it represents one record (a specimen under a scenario, with the resulting response) in a form that is common to data generation, surrogate training, and evaluation. The vocabulary used here is fixed in ADR-0011.

Designing the schema well is one of the highest-stakes architectural decisions in the project. A well-designed schema enables modules to compose cleanly and accommodates the scope the README Roadmap anticipates under *Later* (cases observed on a physical structure beside simulated ones). A poorly-designed schema forces every downstream component to work around its limitations.

The schema's design is treated as its own focused exercise, separate from the rest of this document. The conceptual model and field-level structure below are settled (ADR-0011 and ADR-0012), as is the HDF5 persistence layout — group spelling, dtypes, attribute conventions (ADR-0013).

### Conceptual model

A **case** is one record — one file, one ML data example. Conceptually it has three parts:

- **Specimen** — the structure being studied: geometry, topology, materials, boundary conditions, sensor placements where present.
- **Scenario** — the loading or event applied: impact, blast, observed earthquake/wind, and so on.
- **Response** — the resulting temporal evolution: per-node, per-element, and global state under that scenario, plus any sensor readings.

`case = specimen + scenario + response` is **vocabulary, not layout**. The schema's actual groups follow the data's natural structure, not the conceptual split — solver inputs interleave specimen and scenario, and forcing them apart in storage would be an artificial cut. The vocabulary exists to keep documentation and discussion consistent.

Inside `response`, the temporal axis uses two further terms:

- **Frame** — a single time slice of the response (one image in the "video" of state evolution).
- **Transition** — a pair of consecutive frames `(frame_t, frame_{t+1})`, the natural unit for auto-regressive ML training.

The word **asset** is reserved for the physical-structure / deployment meaning (ADR-0011). A case that came from real-world observation may carry an `asset_id` field linking it to the physical structure it was observed on; many such cases on the same asset link via that field.

### Field-level structure

A case file contains the following kinds of data. The specimen / scenario / response triple is documentation only; the file does not separate them structurally. ADR-0012 carries the full rationale and validity rules.

**Geometry and topology**
- `nodes` — `coords` and `node_id`; plus optional per-node static fields
  `node_type` (`(n_nodes,)` int) and `reference_coords` (`(n_nodes, dim)`,
  material/reference configuration) added in schema 0.2.0 (ADR-0042).
- `elements/<type>` — for each element type present (`sph`, `solid`, `beam`, `shell`, `discrete`, …): `connectivity` (0-indexed into `nodes`), `element_id`, `part_id`.
- `parts` — links elements to a section and a material.
- `sections` — cross-section, shell-thickness, or SPH parameters.

**Materials**
- `materials` — hybrid representation: `canonical_model` from a small enum (populated when a clean mapping exists) plus `source_model` and `source_params` verbatim from the solver.

**Constraints, loading, IC**
- `boundary_conditions` — constraints.
- `loading` — applied loads, body forces, contacts, rigid walls.
- `initial_conditions` — optional; preserved IC spec from the source. The actual t=0 state is at `response/` frame 0.
- `time_curves` — named `(t, value)` curves.
- `sets` — named node / element sets.

**Response**
- `response/time/t` — single time array, one global time axis.
- `response/node` — `displacement`, `velocity`, `acceleration` of shape `(n_frames, n_nodes, dim)`. Since schema 0.2.0 (ADR-0042) a per-node field may carry any trailing width `(n_frames, n_nodes, k)`, `k ≥ 1` (e.g. per-node scalar `von_mises_stress` `(…, 1)`); `displacement` stays required and `dim`-wide.
- `response/element/<type>` — `stress`, `strain`, `damage`, …; tensor fields in Voigt-symmetric components.
- `response/global` — per-frame scalars (energies, contact force, reactions).
- `response/sensor` — slot reserved (SHM scope).

**Sensors**
- `sensors` — slot reserved (SHM scope).

**Metadata**
- `case_id`, `schema_version`, `units_convention` (= `"SI"`), `dimension` (`2` or `3`).
- `provenance` — solver name / version / generation date when solver-generated.
- `source_units` — original convention when not natively SI.
- `source_deck` — verbatim source blob, optional.
- `asset_id`, `dataset_id` — workflow-level identifiers, optional.

**Cross-cutting conventions**

- *Units*: strict SI canonical; adapters convert on write.
- *Identity*: 0-indexed sequential connectivity; original solver IDs preserved in `*_id` columns.
- *Time*: single `response/time/t` array; one global axis.
- *t=0 state*: frame 0 of `response/`, not duplicated in a separate group.
- *Tensors*: Voigt-symmetric. Solver-native ingestion keeps the full 6-component layout `(xx, yy, zz, xy, yz, zx)` verbatim regardless of case dimension (extract-everything, ADR-0016 §4), so all shipped 2D data stores 6 components. The abstract schema permits a 4-component 2D form, but the LS-DYNA adapter does not use it and no consumer should assume it (see the corresponding note in ADR-0012).

**Validity tiers**

| Tier | Required content |
|---|---|
| Always required | `nodes`, at least one `elements/<type>`, `materials`, `metadata` (`case_id`, `schema_version`, `units_convention`, `dimension`); `provenance` when solver-generated |
| Required when applicable | `parts`, `sections`, `boundary_conditions`, `loading`, `time_curves`, `sets`, `initial_conditions`; `response` (with `time/t` and `node/displacement`) when the case has been simulated |
| Always optional | `sensors`, `response/sensor`, `response/global`, `response/element/*`, `metadata/source_deck`, `metadata/asset_id`, `metadata/dataset_id` |

A case file with no `response` group is a valid "stub" — specimen + scenario specified, simulation not yet run.

**Implementation status (schema 0.2.0).** The shipped reader/writer and validator model five groups: `metadata`, `nodes`, `elements`, `materials`, `response`. The 0.2.0 additive per-node fields (`nodes.node_type`, `nodes.reference_coords`, and the relaxed `response.node` trailing-dim rule admitting per-node scalar/tensor fields such as `von_mises_stress`) are implemented in `core/schema.py`/`core/io` (reader, writer, validator) per ADR-0042; 0.1.0 archives remain readable unchanged. The remaining groups above (`parts`, `sections`, `boundary_conditions`, `loading`, `initial_conditions`, `time_curves`, `sets`, `sensors`) are part of the settled design but are not yet implemented in `core/schema.py`/`core/io`. For solver-ingested cases their content is preserved verbatim in `metadata/source_deck` and can be backfilled later without a schema-version bump; the deferral is a known gap, not a design change.

### HDF5 layout

The field set above is persisted as a single HDF5 file per case (ADR-0013), read and written through `h5py`. Salient points:

- **Paths** are lowercase `snake_case` matching the field names: `/metadata`, `/nodes`, `/elements/<type>`, `/parts`, `/sections`, `/materials`, `/boundary_conditions`, `/loading`, `/initial_conditions`, `/time_curves`, `/sets/{node,element}/<id>`, `/response/{time,node,element,global,sensor}`, `/sensors`.
- **Attributes vs datasets**: small scalars (the `/metadata` fields, `provenance`) are HDF5 attributes; arrays and anything possibly large (notably `/metadata/source_deck`) are datasets.
- **Dtypes**: float64 for geometry and the time axis, float32 for bulk response fields, int64 for ids and connectivity, variable-length UTF-8 for strings.
- **Compression**: response arrays are gzip-compressed (level 4) and chunked along the frame axis, so transitions can be streamed without loading whole arrays. The `metadata/source_deck` blob is stored *uncompressed* — HDF5's gzip filter does not compress the variable-length UTF-8 string heap (a deviation from ADR-0013's wording, tracked in `core/io`).
- **Heterogeneous solver-native data**: `materials`/`sections` `source_params` and `metadata/source_deck` are stored as JSON strings; solver sub-models (EOS, hourglass) nest inside the owning material's `source_params`.
- **Version**: the initial `schema_version` was `"0.1.0"` (ADR-0013); additive changes bump the minor version, structural changes the major version (with a superseding ADR). The current schema version is `"0.2.0"` (ADR-0042 added the per-node fields described above).

ADR-0013 carries the full layout, dtype, and convention rationale.
