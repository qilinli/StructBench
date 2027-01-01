# StructBench

**Verification and validation benchmarks for learned surrogates of
structural response.** Can a data-driven simulator be trusted? Reference
data with declared uncertainty, a fixed task and split, evaluation protocols
that test physical consistency alongside accuracy in physical units, and
reference baselines you can rerun — for structural response across loading
regimes, from quasi-static contact to impact and fracture.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/qilinli/StructBench)](https://github.com/qilinli/StructBench/releases)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24214777-blue.svg)](https://doi.org/10.5281/zenodo.24214777)

> **Status: four benchmarks, four model families; cross-method comparison
> tables on Taylor, notch-impact, and DeformingPlate (wave-1D stays
> CGN-only). Reporting verification properties — constraint satisfaction,
> state sufficiency, closure, error growth with horizon — alongside accuracy
> is the next protocol step (ADR-0065).** What exists is real and tested;
> what doesn't is on the [roadmap](#roadmap).

![Taylor bar rollout: ground truth vs CGN prediction, copper bar mushrooming against a rigid wall, colored by von Mises stress](assets/taylor_rollout.gif)

*A 2D copper bar striking a rigid wall at 150 m/s — LS-DYNA SPH ground truth
(left) vs the CGN baseline's prediction (right), colored by von Mises stress.
See the [Taylor2D-Impact benchmark page](docs/benchmarks/taylor_impact_2d.md)
for the full problem, data, and registered results.*

## Benchmarks

| Benchmark | Problem | Cases | Data |
|---|---|---|---|
| Wave1D-Propagation | elastic wave in a bar (entry tier) | 16 | [Hugging Face](https://huggingface.co/datasets/StructBench/wave-propagation-1d) |
| Taylor2D-Impact | copper bar impact (SPH, plasticity) | 33 | [Hugging Face](https://huggingface.co/datasets/StructBench/taylor-impact-2d) |
| NotchBeam2D-Impact | notched concrete beam, drop-weight impact | 110 | [Hugging Face](https://huggingface.co/datasets/StructBench/notch-beam-2d-impact) |
| DeformingPlate | hyperelastic 3D plate + rigid actuator (MeshGraphNets, quasi-static) | 1200 | [public source](tools/ingest/meshgraphnets/deforming_plate/) |

Ordered by constitutive regime: linear elastic → elastoplastic → concrete
fracture → 3D hyperelastic contact.
Full cards (solver, materials, splits, QoIs): [docs/benchmarks.md](docs/benchmarks.md).
Every benchmark fixes its task, split, and evaluation protocol in an ADR —
changing any of them is a new benchmark version. The headline metric is a
pooled space+time **relative L2** — the convention the neural-operator
literature reports, so StructBench numbers read directly against published
tables — with physical-unit RMSE (mm, MPa) and engineering quantities of
interest retained alongside it (ADR-0055).

## Reference models

Four model families, implemented natively in `src/structbench/models/` (no
compiled graph extensions, no PhysicsNeMo runtime dependency), spanning the
two dominant simulator paradigms — all trained and scored under one pipeline
and one protocol:

| Family | Paradigm | Status |
|---|---|---|
| CGN — Concrete Graph Network (Li et al. 2023 lineage) | autoregressive graph network | **blessed** baseline: wave-1D, Taylor, notch-impact |
| MeshGraphNets (Pfaff et al., 2021) | autoregressive graph network | **blessed**: DeformingPlate — reproduces the published error band; provisional: Taylor, notch-impact |
| Transolver (Wu et al., 2024; + Transolver++ variant, off by default) | attention operator, time-conditioned (ADR-0054) | provisional: Taylor, notch-impact, DeformingPlate |
| GeoFLARE (NVIDIA, 2025) | attention operator, time-conditioned | provisional: DeformingPlate |

*Blessed* means the result passed its benchmark's acceptance bar and anchors
the results registry (ADR-0033/0046; the DeformingPlate
published-band gate: ADR-0043); *provisional* marks best-effort native ports
with no published number to reproduce (ADR-0046). Per-benchmark
method-comparison tables live on the generated benchmark pages
([docs/benchmarks/](docs/benchmarks/)).

## Why

Learned surrogates of structural simulation have become cheap to build and
remain expensive to trust. A model can reproduce a simulation to a few
percent and still emit stresses that are physically impossible, sensitivities
that point the wrong way, or rollouts that collapse outside the training
cases — and the reference data it learned from carries discretisation and
constitutive uncertainty of its own. Finite element analysis has verification
and validation standards for exactly this; learned models have none, and
benchmarks borrowed from machine learning measure accuracy alone.

The everyday symptoms are familiar to anyone who has trained on solver
output:

- **Every paper ships its own post-processing** — one-off scripts that pull
  just the fields that paper needed out of solver binaries, in whatever units
  the deck happened to use. The next project starts from zero.
- **Evaluations don't reproduce** — undocumented splits, normalized-unit
  metrics, and a different meaning of "rollout error" in every codebase.
- **The install is the first experiment that fails** — most GNS-style
  codebases need compiled graph extensions matched to your exact
  torch + CUDA + OS combination.

Speed is why surrogates are wanted — explicit solvers cost minutes to days
per run, and design sweeps, probabilistic assessment, and inverse problems
want thousands — but trust is what decides whether they get used. StructBench
exists so that *can this surrogate be trusted?* has a standard answer:
reproducible data with quantified uncertainty, evaluation protocols that
report physical consistency alongside accuracy, and reference baselines you
can rerun.

## Quickstart

```bash
git clone https://github.com/qilinli/StructBench
cd StructBench
pip install -e .
```

Installs from wheels on Linux, macOS, and Windows, CPU or CUDA. **No compiled
graph dependencies**: a native pure-torch `radius_graph` replaces
`torch-cluster`/`pyg-lib` (`torch_geometric` is used for `MessagePassing`
only) — no C++ build step, no CUDA-version matching dance. If you have fought
GNS codebases on a cluster or on Windows, you know why this matters.

```bash
# Train the CGN baseline (Concrete Graph Network, Li et al. 2023)
structbench-train --mode train --config configs/taylor_impact_2d/cgn.toml \
    --data-root /path/to/StructBench/canonical/taylor_impact_2d --out runs/taylor-cgn

# Validate, then roll out on the test splits (architecture is rebuilt from
# the run directory's own record — no --config needed, or accepted)
structbench-train --mode valid   --data-root /path/to/StructBench/canonical/taylor_impact_2d --out runs/taylor-cgn
structbench-train --mode rollout --data-root /path/to/StructBench/canonical/taylor_impact_2d --out runs/taylor-cgn
```

### Reproduce a registered result from its public checkpoint

The blessed checkpoints are public on Hugging Face, one model repository per
benchmark with one bundle per registered row (the checkpoint, its run record,
normalisation statistics and checksums). Two downloads and one command
reproduce a row; the smallest is wave-1D (a 6 MB bundle, 0.23 GB of data, a
few minutes on a CPU):

```bash
hf download StructBench/wave-propagation-1d --revision v0.4.0 --local-dir bundles
hf download StructBench/wave-propagation-1d --repo-type dataset --local-dir data/wave_propagation_1d
(cd bundles/cgn-48046ea && sha256sum -c SHA256SUMS)
structbench-train --mode rollout --out bundles/cgn-48046ea --data-root data/wave_propagation_1d
```

The command rebuilds the model from the bundle's own record, rolls out every
scored case and prints the row's metrics. Checked on 2026-11-11 from the
public files alone, on a CPU: displacement relative L2 0.3506 against the
registered 0.3507, axial stress 0.9004 against 0.9025. How closely a
re-evaluation should agree is stated in each landing page's results registry.

Where a benchmark declares a scored span (ADR-0078), training draws from that
span by default (`[train] training_span = "scored"`; `"full"` uses the whole
stored record) and a rollout stops at the span's end; add `--tail` to
`valid`/`rollout` to roll on to the last stored frame and report the frames
beyond the span under `unscored_tail`. Add `--deterministic` to any
evaluation mode to run it with torch's deterministic kernels; the report
records it.

Configs are grouped per benchmark (ADR-0032): swap
`configs/taylor_impact_2d/cgn.toml` for `configs/wave_propagation_1d/cgn.toml`
or `configs/notch_beam_2d_impact/cgn.toml` to train against a different
benchmark — or swap the model family within a benchmark, e.g.
`configs/deforming_plate/{mgn,transolver,geoflare}.toml` for the 3D
DeformingPlate benchmark (ADR-0041; operator adaptations ADR-0044/0045).

## Repository layout

```
src/structbench/
  core/            # case schema, schema validation, HDF5 I/O
  solver/          # bound solvers: LS-DYNA ReadOnlySolver, Abaqus ExportingSolver
  datasets/        # canonical readers, windowing, normalization
  verification/    # reference-data verification: quantity catalogue, measures,
                   #   criteria, generated report (ADR-0066)
  validation/      # validation against experiments: reference sets, shared
                   #   measures, the deviation record; structbench-validate (ADR-0072)
  datagen/         # data generation from a dataset definition; structbench-datagen
                   #   (ADR-0071; the abaqus/ subpackage holds the deck writers and exporter)
  benchmarks/      # one module per benchmark: split + protocol + QoIs
  models/          # model families: cgn, mgn, transolver, geoflare (+ shared common/)
  eval/            # rollout driver, metrics
  viz/             # physics-quantity figures, FEM-postprocessor style (ADR-0022)
  cli/             # structbench-train, datacheck
configs/           # grouped TOML run configs, configs/<benchmark>/<family>.toml (ADR-0032)
tools/             # doc generation, the pooled-RMSE blessing aggregator, dev scripts;
                   #   ingest/ (converters for the datasets that predate datagen)
docs/              # benchmark cards, architecture, harness, corrections;
                   #   decisions/ (architecture decision records, ADRs),
                   #   datachecks/ (published verification records),
                   #   timelines/ (ground-truth evidence behind protocol values),
                   #   plans/ (designs, the verification source dossier, implementation plans)
tests/             # deterministic CPU-only test suite
assets/            # figures embedded in the docs + landing pages
```

## Roadmap

<!-- Living todo list (the single planning home; ROADMAP.md is retired).
     Conventions: done = [x] + strikethrough + (date); ad-hoc additions land
     in Inbox and get triaged into a milestone; when a milestone ships, its
     crossed-out block may be compressed to one line. Reasoning lives in
     docs/decisions/, not here. Platform work only: the maintainer's research
     plans stay outside the repository (ADR-0065). -->

*Last revised: 2026-12-27.*

### Shipped

- [x] ~~**v0.1** (2026-07-09, `v0.1.0`) — substrate proof: canonical schema +
      HDF5 I/O, LS-DYNA adapter, Taylor2D-Impact + blessed CGN baseline
      (ADRs 0019/0021/0033/0034).~~
- [x] ~~**v0.2** (2026-08-06, `v0.2.0`) — Wave1D-Propagation + the notch-beam
      pair (notch-bend since descoped, ADR-0056), with cards, grouped configs,
      and results registries (ADRs 0024–0039); CGN blessed on wave-1d and
      notch-impact; hosting = OneDrive-on-request (ADR-0040).~~
- [x] ~~**v0.3** (2026-08-27, `v0.3.0`) — `DeformingPlate` multi-method
      benchmark on public data (ADR-0041: cross-method comparison is the
      headline): blessed MGN reproducing the published result, Transolver +
      GeoFLARE (+ off-by-default Transolver++) provisional, ranked
      cross-method leaderboards, the prediction-scheme axis, relative-L2
      headline metric (ADRs 0041–0057).~~
- [x] ~~**v0.4** (2026-11-10, `v0.4.0`) — trust before accuracy (ADR-0065):
      a registered result reports its properties before its accuracy (the
      properties block, ADR-0075; 21 of the 24 rows carry numbers), the
      restart family as a declaration surface, the gradient family with its
      first rows (ADR-0076), open evaluation (ADR-0074: coverage on every
      scored case, unranked results registries in two tiers,
      `CONTRIBUTING.md`), the card's V&V fields and compliance table,
      reference-data verification (ADR-0066), the data-generation platform
      (ADRs 0068–0071), validation against experiments (ADR-0072), and the
      blessed checkpoints public on Hugging Face (ADRs 0058–0076).~~

- [x] ~~**v0.5** (2026-11-14, `v0.5.0`) — the citable platform: nothing
      new, what v0.4 claims made true and stable. `docs/VISION.md`, the
      citation and the dataset cards carry the ADR-0065 identity; every
      registered row reports its properties or states why not; the
      repeatability of an evaluation is declared on every landing page; the
      gradient family has a second model family; the headline by coverage
      bin on 16 of 18 rows; a registered row reproduced from its public
      checkpoint by the documented command alone; the first release
      archived with a DOI
      ([10.5281/zenodo.24214777](https://doi.org/10.5281/zenodo.24214777)).~~

### Next release

*Not picked up yet. The arc from here to v1.0, with each release's closing
criteria, is
[`docs/plans/2026-11-11-release-outline-to-v1.md`](docs/plans/2026-11-11-release-outline-to-v1.md);
a release's criteria become its checklist here when it is picked up. v0.6
waits on the release of its dataset, and work that needs no new dataset
ships as v0.5.x until then (the outline's note of 2026-11-23).*

*No v0.5.x is cut yet. On `main` since `v0.5.0`, unreleased:*

- *Data generation:* combined hardening, a rigid body's point mass, the
  preflight's unequal ladder, the `card` stage, the guide in full and how a
  further solver is admitted (ADR-0079); each is an item under *In
  progress*, below.
- *Evaluation:* force read from the predicted state (ADR-0080, 2026-11-27):
  the stress integrated on the predicted mesh, quantities of interest that
  read it over a definition's named node sets, and two properties reported
  where a definition declares them, the out-of-balance force of a
  quasi-static benchmark and the penetration of a declared rigid plane. A
  quantity of interest is given the id of its case (2026-11-27).
  `--deterministic` on the evaluation modes (2026-11-22). The restart rows
  corrected (2026-11-24, in the Inbox item on ADR-0075).
- *Definitions:* a benchmark may name several case scalars, and a
  Transolver or GeoFLARE model with `impact_velocity_feature` takes one
  input channel for each (2026-11-30); rigid planes, fixed or moving with a
  node, drawn by the visualiser (2026-11-27).
- *Visualiser:* several runs beside the reference on one case, by element
  (2026-11-27).
- *Command line:* `structbench-train` split into the command,
  `cli/training` and `cli/evaluation`, with no change to its interface
  (2026-11-23).

*No shipped benchmark declares a force, a node set, a rigid plane or more
than one case scalar yet, so no registered number has moved.*

### In progress

- **Reference-data verification** (ADR-0066) — `structbench.verification`
  measures a run against a catalogue of numerical-health, conservation,
  constitutive, units and integrity quantities, and judges the measurements
  against platform criteria. Published records:
  [Taylor](docs/datachecks/taylor_impact_2d.md),
  [notch-impact](docs/datachecks/notch_beam_2d_impact.md).
  - [ ] One conformance run with the standard LS-DYNA input block
        ([`docs/datagen/lsdyna-conformance.md`](docs/datagen/lsdyna-conformance.md)),
        and the two-grid difference on the convergence case.
  - [ ] The kinetic-energy closure's tolerance and the remaining
        sampling-clock rows; E6, E7 and the remaining E9 rows, which wait on
        a run that writes their files.
- **Data generation platform** (ADR-0068/0069/0071/0079, Accepted) —
  `structbench-datagen`: the Abaqus pipeline as a package capability, with a
  preflight gate before production. Guide:
  [`docs/DATA_GENERATION.md`](docs/DATA_GENERATION.md). Every stage
  ADR-0071 names is built; nothing is open here.
  - [x] ~~Combined hardening from the deck to the canonical file: an
        initial backstress, the backstress as a state channel, a
        combined-hardening law per case and the yield property read about
        the backstress, with a cyclic one-element example.~~ (2026-11-15)
  - [x] ~~A rigid body's point mass, single-surface contact and friction
        in the deck, with a drop-mass example; an export with a point mass
        converts, and the mass is read from the case's stored input.~~
        (2026-11-16)
  - [x] ~~The preflight's space step judges a three-level ladder whose two
        ratios differ, and field errors are read between levels that nest
        by index whatever the quads' shape; a dataset may accept an
        increment change with a stated reason.~~ (2026-11-17)
  - [x] ~~How a further solver is admitted (ADR-0079): it enters as
        experimental and is admitted on a conformance run the maintainer
        reads; what the instrument requires of any solver is
        [`docs/datagen/solver-requirements.md`](docs/datagen/solver-requirements.md).~~
        (2026-11-18)
  - [x] ~~The card generator: `structbench-datagen card` renders the
        generated parts of `DATA_CARD.md` from records, with a survivor log;
        the three examples' cards are its renders (the energy-gain indicator
        stays unratified by decision, ADR-0073 D9).~~ (2026-11-18)
  - [x] ~~The guide in full: the definition, every stage with what it reads
        and writes, the exit codes, and a walkthrough that needs no
        solver.~~ (2026-11-18)
  - [x] ~~Minors deferred from part one's whole-branch review: re-checked
        and fixed (`check`'s nesting, QoI names, `fine_cases`,
        `accepted_gaps` and `[declaration]`; `new .`; LF records; the scipy
        hint; a missing solver exits 3); the stale module path and the old
        collect command were already gone; the item about a dataset's own
        `problem.py` lies outside this repository.~~ (2026-11-18)
  - [x] ~~How Abaqus/Explicit turns the backstress when an element rotates,
        measured on one-element runs and written into
        [`docs/datagen/abaqus-conformance.md`](docs/datagen/abaqus-conformance.md):
        the two-dimensional Explicit elements do not turn it as a tensor,
        and the record names what does.~~ (2026-12-13)
- **Validation against experiments** (ADR-0072, Accepted 2026-10-01) — built
  2026-09-27: `structbench.validation`, `structbench-validate`, and the first
  reference set, `taylor_copper`. Reports deviations, never a verdict.
  - [ ] A `BenchmarkCard` field and landing-page link, with the first public
        record.
  - [ ] An LS-DYNA Taylor record, which needs runs at the experiments'
        conditions (maintainer's call).
  - [ ] A figure in the reference companion.
  - [ ] A `/2` record format for time-resolved measurements.
- **Open evaluation** (ADR-0074, Accepted 2026-11-08) — two scored sets, `test`
  (public outputs) and `blind` (outputs withheld by the platform), each case read
  by coverage computed from its parameters (within the declared box or beyond
  it, distance to the nearest training point); external results in two tiers,
  self-reported and verified, in a results registry without a rank.
  - [ ] The first blind set and the first external result — with the first
        contract dataset admitted (maintainer, 2026-11-09).
- **The decision log** (ADR-0073, 2026-10-01) — the maintainer's review of
  all 71 records; its decisions are applied.
  - [ ] Still from the review: stale text in the older records (the
        maintainer's triage register names them).

### Inbox — untriaged, add freely

<!-- Completed inbox items are removed at each release; their record lives in
     git history and the ADRs they cite. -->

- [ ] ADR-0075, the two-site state — owed: the AR scheme under the
      two-site decoder, and a chain deeper than two hops (the two-hop chain
      is built for `corner_mean`, `admissible_coords` and `projected_trial`,
      ADR-0075 note 2026-11-11; `return_map` has none); the final form of the
      admissible arm (`admissible_coords` or `projected_trial`, chosen by
      their results; the `return_map` decoder does not train on a metal, ADR-0075
      note 2026-11-08); the first restart declaration, with the first
      admitted contract dataset. The restart rows were corrected on
      2026-11-24, before any is registered: displacement is measured from
      the case's frame 0, a composition's key names its anchor, every row
      carries its per-channel values, and `--save-restarts` saves the
      predicted windows.
- [ ] One registered row reports no properties: the DeformingPlate
      GeoFLARE time-conditioned run was not found, so that row is marked
      unverified (2026-11-10). Looked for again on 2026-12-28 in the run
      archive and the cluster's wrap-up archive, and not there; the cluster
      account has expired, so the row gets its properties only from a
      re-training. The Taylor MGN and notch-impact MGN rows,
      which had not reproduced their registered relative L2 within 2%,
      carry their properties since 2026-12-27, from a `--deterministic`
      re-evaluation of the registered checkpoints (ADR-0033, note of
      2026-12-27; the next item has the measurement).
- [ ] GPU rollouts of the graph-network families (CGN, MGN) are not bitwise
      repeatable under torch's default kernels (CUDA scatter-add). Since
      2026-11-22 an evaluation takes `--deterministic` (torch's
      deterministic kernels). Measured 2026-12-27 on three registered
      checkpoints (Taylor CGN, Taylor MGN, notch-impact MGN), on a machine
      with two GPUs of one model:
      - With the option, every repeat is identical, metrics and saved
        rollouts bit for bit, on either card (two repeats of Taylor CGN and
        of notch-impact MGN, three of Taylor MGN).
      - Without it, the pooled displacement relative L2 of one checkpoint
        moves by 0.4% between two evaluations of Taylor CGN on
        `test_interp`; over eight evaluations of Taylor MGN it spans 2.3%
        on `test_interp` (0.2176 to 0.2226) and 0.3% on `test_extrap`, and
        the von Mises relative L2 spans 6.5% and 0.7%; on notch-impact MGN
        two evaluations differ by 0.03% on the twelve cases of
        `test_interp` and by 6.6% on the two cases of `probe`. One case
        moves by up to 8%.
      - The Taylor MGN value under the option (0.2124 on `test_interp`)
        lies below all eight default evaluations and below the registered
        0.2157: the deterministic kernels give one fixed result, not the
        middle of the default scatter.

      The landing pages' repeatability statement carries these figures
      since 2026-12-27, and a graph-network row is verified by its
      checkpoint's checksum and a `--deterministic` re-evaluation in place
      of the 2% check (ADR-0033, note of 2026-12-27). A CPU does not give
      the GPU's result under the option (Taylor CGN, 2026-12-27, the first
      three cases of `test_interp`: rollout position RMSE 1.126, 0.660 and
      0.922 mm on the CPU against 1.187, 0.722 and 0.995 mm on the GPU, 5
      to 9% apart), and on the CPU the evaluation is the same with the
      option and without it: the fixed result belongs to the kind of
      device, which is why a re-scored row names its hardware (the whole
      evaluation: pooled displacement relative L2 0.1153 and 0.5307 on the
      CPU against 0.1308 and 0.5546 on the GPU). Owed:
      whether a different GPU model gives the same result under the option.
- [x] ~~Two rows carried no per-case values, notch-impact CGN and
      GeoFLARE. Both carry them since 2026-12-27, from a `--deterministic`
      re-evaluation of the registered checkpoint (ADR-0033, note of
      2026-12-27). GeoFLARE on a particle benchmark was added to that note
      the same day: on one GPU its evaluation is identical with the option
      and without it (0.05249 on `test_interp`), and it differs between
      machines, 0.15% from the registered 0.05257 (another GPU model, an
      older code) and 1.3% from a CPU.~~ (2026-12-27)
- [x] ~~The gradient family's rows for models that take the loading
      scalar. A time-conditioned model reads its loading scalar and no
      seed, so its sensitivity was exactly zero while the protocol
      perturbed only the seed frames; since 2026-11-22 a family may declare
      its parameter as the benchmark's loading scalar (Taylor declares it).
      The two registered time-conditioned Taylor rows, Transolver and
      Transolver++, carry their gradient rows; Taylor has no registered
      flow-map row.~~ (2026-12-27)
- [x] ~~Time-conditioned evaluation took its time reference from each
      case's own length and training from the shortest training trajectory,
      which differ on trajectories of unequal length. Since ADR-0078 a run
      records its reference and evaluation reads it back. A record from
      before that is evaluated by the old rule, and no registered row is
      affected: the nine time-conditioned rows sit on the four shipped
      benchmarks, each of which declares one frame count for every case
      (notch-impact also a fixed scored bound).~~ (2026-11-23)
- [ ] Registry upkeep: the five-decimal table format on property values
      of very different magnitude; the `models/` bundles of the notch-impact
      CGN and DeformingPlate MGN (ADR-0037), not assembled: the DeformingPlate
      one holds its checkpoint and checksum only, the notch-impact one does
      not exist. Both full runs are in the run archive, and their manifests
      carry the registered checkpoints' checksums (checked 2026-12-28), so
      nothing is lost; assembling copies them a second time. The
      `run_commit` of the Taylor Transolver and GeoFLARE autoregressive rows
      now reads `6d65193`, the commit their run records carry (registered
      as `7ef3bf2`, its parent; the two differ in two decision records
      only).

### Later (each becomes an ADR/spec when picked up)

- **Benchmarks to add** — four, each becoming its own ADR when picked up:
  - *A component-tier benchmark* — the first above specimen scale (every
    shipped card reads `structural scale: specimen`). ADR-0065 follow-up 4
    named it as metal and for v0.4; the maintainer parked it on 2026-11-08:
    the case for it — why a component, why metal, why before the gradient
    benchmark has shown what the properties block can say — is not made, and
    it enters a release only once it is. If picked up, it would be generated
    through `structbench-datagen` so it meets the data standard at admission
    (ADR-0073 D14) with a blind set from the start (ADR-0074)
  - *RC beam bending test* — flexural loading, not the impact regime the
    parked RC beam item assumed (erosion was that one's gate, ADR-0024/0041);
    a bending test may not need erosion at all, which is the first thing to
    settle
  - *Crash — an assembly-tier question* (ADR-0065 follow-up 4, 2026-11-08;
    was "v0.4 candidate") — the question is not whether public crash data
    exists but whether the platform can say anything trustworthy about an
    assembly: the properties block reporting on the shipped benchmarks comes
    first, and the scale infrastructure (cell-list `radius_graph`, TB-scale
    hosting) and the data (CarCrashNet's release, or open-licence LS-DYNA
    data generated through the pipeline) remain its gates; its methods
    already ship (ADR-0041)
  - *Segmented beam* — parked since ADR-0015
- **An agent driving data generation** — `structbench-datagen` (In
  progress, above) is the pipeline; what remains is an agent that runs it end
  to end for a dataset definition — preflight, production, verification,
  convergence, archive — and reports what the records say, so that a
  contributor can repeat a dataset without the maintainer's hands on it
- **Surrogates inside engineering workflows (long run)** — once a
  surrogate's trust can be established, placing it in the workflows that
  need it: protective-structure design and optimisation, and structural
  health monitoring, where real-time sensor data calibrates the surrogate
  against the structure it stands for. The case schema's `asset_id` already
  links a case to a physical structure (ADR-0011); nothing else is reserved
  for this in the package, and each piece becomes an ADR when picked up
- Training: resume support · part-id→embedding remap · ADR-0028 Phase-2
  ablations
- **Surrogate V&V as a reported axis** — a prediction is judged on three
  independent questions, not one ranking: accuracy against the reference,
  physics-consistency (does it violate laws it cannot legitimately violate,
  however close it is), and fitness for a downstream use (design
  optimisation, digital twin). ADR-0075 decided the first piece, the
  properties block, and its part 3c (the block in the registries and landing
  pages) and part 3b (the restart family, with the semigroup row) are built
  (2026-11-09), with numbers on 21 of the 24 shipped rows (2026-11-10)
  and on 23 since 2026-12-27.
  ADR-0080 (2026-11-27) added force as a quantity read from the predicted
  state, with the force balance and the penetration of a declared rigid
  plane as properties; the first benchmark to declare one is owed. See
  ADR-0065's 2026-09-23 note for why the three do not collapse
- Eval: submission validator for the results registry · per-region probe metrics ·
  convergence check · cross-benchmark utilities
- Data & scale: second aux target (plastic
  strain) · cell-list `radius_graph` when any
  ≥10⁶-node dataset lands · other solvers (Kratos, OpenSees, OpenRadioss; each admitted as ADR-0079
  says) ·
  SHM expansion · deployment tools · packaging extras · PhysicsNeMo interop

Rationale for every item lives in [`docs/decisions/`](docs/decisions/).

## Citation

If you use StructBench, please cite it
([CITATION.cff](CITATION.cff)). The DOI below covers all versions and
resolves to the latest; version 0.5.0 alone is
[10.5281/zenodo.24214778](https://doi.org/10.5281/zenodo.24214778).

```bibtex
@software{li_structbench_2026,
  author  = {Li, Qilin},
  title   = {{StructBench}: Verification and validation benchmarks for
             learned surrogates of structural response},
  year    = {2026},
  version = {0.5.0},
  doi     = {10.5281/zenodo.24214777},
  license = {Apache-2.0},
  url     = {https://github.com/qilinli/StructBench}
}
```

## License

[Apache 2.0](LICENSE). The Transolver family's network module derives
from two MIT-licensed reference implementations (Transolver and Transolver++,
THUML @ Tsinghua University) and carries their copyright and permission
notices in its header (ADR-0073 D4).
