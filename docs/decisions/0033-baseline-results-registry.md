# 0033 — Official baseline results live in per-benchmark results registries

**Status**: Accepted
**Type**: Durable
**Date**: 2026-07-05

## Context

The per-benchmark archive README (ADR-0027's generated view, enriched with
task and evaluation-criteria sections in this change) needs a place for
official baseline numbers once the DUG training runs land. Two existing
homes were considered and rejected: the benchmark card is pure task
definition under ADR-0032 (protocol changes bump the benchmark version —
a better baseline must not), and hand-editing generated files breaks the
no-drift guarantee generated views exist for. Results also need provenance:
a number without its run's commit is unverifiable against the
run-directory contract.

## Decision

Each benchmark module records blessed baselines as
`RESULTS: tuple[BaselineResult, ...]` (in `benchmarks/results.py`), wired
into its `SPEC`. A `BaselineResult` carries `family` (model-family key,
ADR-0032), `label`, `run_commit`, `run_date`, `metrics`
(split → metric → value, physical units), optional `checkpoint` pointer,
and `notes`. Validation: required text fields non-empty; at least one
split with at least one metric; split names must exist in the benchmark's
splits (checked at spec construction).

Results render **only** through the generated views: a "Numbers to beat"
table per result in the archive README, and a compact one-line summary in
`docs/benchmarks.md`. An empty registry renders an explicit
"no official baseline yet" placeholder, so shipped archives are honest
rather than silent.

Blessing a run = one small commit (transcribe the run's `metrics-*.json`
into a `BaselineResult`, traceable via the run's `config.json` and
recorded commit) plus regeneration. Adding or revising results never bumps
the benchmark version; only protocol changes do (ADR-0032 §4). Runs with
`protocol.standard = false` are ineligible (ADR-0032).

## Alternatives considered

- **Results as card fields**: one object, but muddies the card's
  task-definition role and its version semantics.
- **Hand-maintained README sections**: generated views could silently
  disagree with the repo; rejected on the no-drift principle.
- **A separate leaderboard file outside the package**: loses the typed
  validation against split names and the single import path the renderers
  already use.

## Consequences

- The v0.1 release step "baseline metrics recorded" becomes mechanical:
  registry entry + `tools/gen_benchmark_docs.py` regeneration.
- Community submissions have an obvious shape to grow into (a result entry
  with provenance), though third-party entries remain out of scope until
  the leaderboard validator (roadmap) exists.
- `render_archive_readme` now takes the registry name (for the
  grouped-config usage snippet); `BenchmarkSpec` gains a `results` field.
- The archive README carries task, evaluation criteria (protocol +
  rationale per ADR-0032, metrics, QoIs), results, and usage — the
  "per-benchmark README" the roadmap called for; dataset info was already
  there.

---

**Extended by ADR-0046 (2026-08-09):** the per-benchmark registry extends to
per-(benchmark × method) — `BaselineResult` gains a `provisional` flag,
`BenchmarkSpec.blessed_results` becomes the canonical blessed predicate, and the
generated views render a method-comparison table distinguishing blessed from
provisional. "Blessed" is no longer synonymous with mere presence in `results`.

**Note (2026-12-27; accepted by the maintainer in session, 2026-12-27) —
a graph-network row is verified by its checkpoint's checksum and
re-evaluated with deterministic kernels (amends "Blessing a run" above and
the reproduction check of the v0.5 repeatability statement; serves ADR-0075
clause 6).**

*Your call:* (1) for the families whose GPU evaluation is not bitwise
repeatable, a tolerance on the registered figure is replaced by the
checkpoint's SHA-256 and a `--deterministic` re-evaluation; (2) registered
figures stand, and a row may then carry properties from an evaluation other
than the one its headline came from, with both figures stated; (3) new rows
of these families are registered from a deterministic evaluation.

1. **Which rows.** The families whose GPU evaluation is not bitwise
   repeatable under torch's default kernels: CGN and MGN today. Every other
   family keeps the four-significant-figure check.
2. **Verification.** When properties or per-case values are computed for
   such a row after its registration, the checkpoint is identified by the
   SHA-256 the registry or the run's manifest records, and the evaluation
   is run with `--deterministic`. The check at 2% of the registered
   relative L2 is withdrawn for these families: the scatter of a default
   evaluation is wider than it (the landing pages' repeatability statement
   carries the measured figures).
3. **Registered figures stand.** The row's metrics are not replaced. Its
   note states the deterministic evaluation's headline beside the
   registered one, and the GPU model and torch version it ran on, because
   bitwise agreement is established only on one hardware and software.
4. **New rows.** From this note on, a row of these families is registered
   from a `--deterministic` evaluation, so its metrics, properties and
   per-case values come from one evaluation.

Reversing restores the 2% sentence and removes the properties of the rows
re-scored under this note; no registered figure is touched either way. Not
decided here: whether the deterministic result is the same on a different
GPU model or on a CPU, which is not measured.

*Extended (2026-12-27; the maintainer in session):* GeoFLARE on a particle
benchmark joins the rows of clause 1. Its GPU evaluation repeats bit for
bit with the option and without it, but differs between machines: measured
on the notch-impact row, 0.15% in displacement relative L2 between two GPU
models and 1.3% between a GPU and a CPU, both outside four significant
figures. Such a row is verified by its checkpoint's SHA-256 (clause 2), and
its note states the re-evaluation's headline and hardware (clause 3).
GeoFLARE on a mesh benchmark keeps the four-figure check. Measured the same
day for clause 1's families: a CPU does not give the GPU's deterministic
result.
