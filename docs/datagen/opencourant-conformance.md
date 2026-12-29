# The OpenCourant wedge deck and what it establishes

*How an OpenCourant job supplies the run evidence E1–E10 of ADR-0066, so that the
reference-data verification instrument can measure it. It follows the template
of [`solver-requirements.md`](solver-requirements.md), which states the
requirement for any solver. Its siblings are
[`abaqus-conformance.md`](abaqus-conformance.md),
[`calculix-conformance.md`](calculix-conformance.md) and
[`lsdyna-conformance.md`](lsdyna-conformance.md).*

**Status: draft. OpenCourant is experimental (ADR-0079).** Data generated with it is
not a benchmark's reference data until the maintainer has read one conformance
run and ratified this page. The page covers one kind of model: a solid of
revolution that strikes a flat rigid wall end on, run as a thin 3D wedge. The
reader refuses any other deck.

Every run used the container image `ghcr.io/opencourant/opencourant:latest`, digest
`sha256:31f53aab37da92e77831e6d276280cac34dfa9b415d3e3f7d495c3b07b2b8093`. It
prints `CommitID: cb760c206e34...` and is the double precision build for Linux on
arm64. The page rests on three groups of runs, all of 2026-12-29:

- **The gap run.** One copper rod, 40 mm long and 10 mm across, 12x96 elements,
  150 m/s, 411 frames to 0.400391 ms, four threads. The shipped deck writer wrote
  it, and the shipped readers and converter read it.
- **The evaluation runs.** The same rod at 100, 150 and 200 m/s, and an elastic
  bar of 16x64 elements at 10 m/s with ν = 0.3 and ν = 0, two threads each. They
  have the same wedge and property card as the shipped deck, but another start gap
  and clock. The shipped reader refuses their decks, so the evaluation's own
  scripts scored them.
- **The fixture.** A five-frame 4x32 run of the shipped deck on one thread, in
  `tests/fixtures/opencourant/tied_wedge/`.

"The earlier study" below means runs of 2026-12-22 and 2026-12-28 with the same
solver commit, whose formulations were rejected. Only the fixture is in the
repository. What the runs do not establish is under
[Before admission](#before-admission) and [Open points](#open-points).

---

## The model

The deck writer is `solvers/opencourant/deck.py`.

| Choice | Setting | Why |
|---|---|---|
| Wedge | 2 degrees, one element thick, cut faces at -1 and +1 degree | on `+x`, global `x` is radial and `y` is hoop, so the stress needs no rotation |
| Body | `/BRICK` with `Isolid=24` (HEPH), `Icpre=2`, `Ismstr=4` | `Icpre` 0 and 3 lock in plastic flow (below) |
| Axis column | `/BRICK` with its inner face collapsed to an edge, nodes `(a,b,c,a,d,e,f,d)` | `/PENTA6` writes its stress in the wrong frame (below) |
| Bulk viscosity | `qa=1.1`, `qb=1e-6` | a zero `qb` takes the default, 0.05, whose loss is counted as internal energy |
| Faces | `/BCS` in a `/SKEW/FIX` frame: each node slides in its face's plane | the wedge can only move as a body of revolution |
| Wall | `/RWALL/PLANE`, frictionless, 1 µm below the rod | with no gap the first frame has lost the start velocity (below) |
| Step | fixed by `/DTIX`, a power of two in ms | frames fall exactly on the clock (below) |

`convert` stores the front face as a 2D mesh in `(r, z)`. It refuses a run whose
two faces differ by more than 1e-4 of a field's peak in the frame, or that has a
shear stress out of the `(r, z)` plane above 0.2 MPa. The gap run reaches
1.2e-10 MPa. Energies and the wall force are multiplied by `2π / sin 2°`, 180.04,
and so are the whole rod's.

### Formulations the reader refuses

- **`/PENTA6`.** OpenCourant computes this element's stress in one frame and rotates it
  for output with another, about 44 degrees away. In the earlier study's 12x96 run
  at 150 m/s the axis prisms showed 151.6 MPa of shear out of the plane. Repairing
  the frame left 27.3 MPa, which was real: the prism is not symmetric about the
  wedge's middle plane, and the two faces drifted 5.28 µm apart. In a 6x48 trial
  the collapsed brick brought the drift to zero and the shear to 5e-11 MPa.
- **`Icpre` 0 and 3.** Zero takes the solver's default, and the starter resets 3 to
  0. At 12x96 and 150 m/s that default gave a face radius of 7.213 mm, 3.8 % below the
  reference. `Icpre=2` gave 7.485 mm on the same mesh.
- **The 2D mode, `N2D3D=1`.** In the earlier study its wall impulse was 4.05 times
  smaller than the rod's change of momentum, and `T01` reported 60 % added mass in
  a run that had none.

### The start gap

OpenCourant writes its first frame after the wall has acted. A rod that starts on the
wall therefore has its face nodes at rest in frame 0. A 4x32 rod with no gap fails
`initial_state_matches_input` with 1, and lacks 1/64 of its kinetic energy.

With the 1 µm gap `initial_state_matches_input` is 0. The gap run starts with
316.6725 J, which is `½ M v0²` to single precision. The gap changes the final
length by -0.0008 % and the face radius by +0.002 % against the evaluation run at
the same speed.

The writer refuses a gap that the rod would cross in one step. In 4x32 trials a gap
of up to 1.0 times `v0 · dt` still lost the start velocity, and 1.01 times kept it.
It also refuses a gap above 0.2 mm, the wall's search distance: at 0.201 mm the
rod went through the wall.

### The clock

Four settings put both output files on one exact clock:

1. **The step.** `/DTIX` holds it at a power of two in ms, and the output interval is
   a whole number of steps, so sums of the step have no rounding error.
2. **The end of the animation.** The third value of `/ANIM/DT` is the last output
   instant, `Tstop`. Without it a frame is added when the run stops.
3. **The end of the run.** `/RUN` stops at `Tstop + 4 dt`. Without the four steps
   `T01` lacks its last sample. The reader takes `Tstop` as the end only when the
   difference is exactly four steps, and `reached_end_time` is then 1.0. Any other
   deck is held to the time on `/RUN`.
4. **The interval.** `/TFILE` and `/ANIM/DT` have the same one.

**The step must stay below the stable one.** OpenCourant cuts a longer step by itself.
A 12x96 rod at 150 m/s with a step of 2^-20 ms was cut to about 7.9e-7 ms, its
frames were unevenly spaced, and `convert` refused it. The gap run has 2^-21 ms.
The deck writer states this limit and does not check it.

## The job's own record

A run is two programs, the starter and the engine. StructBench keeps one deck per
case, `<id>_0000.rad`, with the engine deck after the starter's `/END`. The launch
cuts `<id>_0001.rad` from it. The run writes the listings `<id>_0000.out` and
`<id>_0001.out`, the time history `<id>T01` and the frames `<id>A001`, `<id>A002`
and so on. The runner saves the standard output of both programs as `runner.log`.

| Item | File | The text or value the reader keys on |
|---|---|---|
| E2 version | none | not printed |
| E2 revision | listings, `runner.log` | `CommitID:`, the first 12 characters |
| E2 precision | listings, `runner.log` | `Double Precision` |
| E2 threads | engine listing | `NUMBER OF SPMD DOMAINS`, `NUMBER OF THREADS PER DOMAIN` |
| E3 normal end | engine listing, `runner.log` | `NORMAL TERMINATION` and then `TOTAL NUMBER OF CYCLES`, in each of the two that exists |
| E3 diagnostics | listings, `runner.log` | `ERROR(S)` and `WARNING(S)` totals, `ERROR ID`, `** ERROR` and `**ERROR` |
| E4 increment | `T01` | the step at every sample |
| E5 energies | `T01` | the 23 global variables of a sample |

- **`NORMAL TERMINATION` is not enough.** An engine that is stopped early prints it
  with `USER BREAK`. A run with `USER BREAK`, `ERROR TERMINATION` or any error is
  not a normal end, whatever its last line says.
- **The starter's end proves nothing about the engine.** The starter can finish
  normally and the engine never start, so only the engine's end counts.
- **One warning is expected.** Each run has warning 312, `INCOMPATIBLE KINEMATIC
  CONDITIONS`, for the face nodes that meet both the wall and a cut face.
- **No version is printed**, only the commit, so `solver_identity_complete` fails
  with one of four items missing. A dataset has to list it in `accepted_gaps`. The
  reader does not put the commit in the version's place.

## Licence text

OpenCourant is free software under the GNU Affero General Public License and prints no
licensee. The engine listing names the host. `archive` replaces host names, user
names and local paths in the listings, `runner.log` and `run.json`. The published
verification record holds no solver text.

## Units

The deck states its units on `/BEGIN`, and the reader refuses a deck whose units
are not the ones declared. The deck writer uses `g-mm-ms`, which gives N, MPa and
mJ.

## The input

- The reader takes one deck shape, the wedge above. A card it does not know, an
  include, a second part or another element type is named in `unparsable`, and
  `convert` refuses the deck. `/TH/NODE` is among the unknown cards.
- Parts and materials have integer ids in the deck, and the reader keeps them.
- A blank or zero property field asks OpenCourant for its default. The reader accepts
  the bulk viscosities above, or two zeros for the default pair. The hourglass
  fields have to be zero, and the starter listing shows what they resolve to: a
  numerical damping of 0.1 and a viscosity of 0.
- The material is elastic (`/MAT/ELAST`), or elastic with linear isotropic
  hardening (`/MAT/PLAS_JOHNS` with `n=1` and no rate or thermal term).
- Mass scaling (`/DT/NODA/CST`, `/AMS`) is refused.

## The energy output

| Global variable of `T01` | Neutral term |
|---|---|
| kinetic + rotational kinetic | kinetic |
| internal | internal |
| contact | contact |
| hourglass | zero-energy mode |
| external work | external work, not part of the sum |
| spring | discrete element, not part of the sum |
| variable 23, unnamed, plus external work | the solver's total |
| plastic work | stored as `global/plastic_dissipation`; already in internal |

**The identity closes.** Variable 23 is the solver's own sum of its stores less the
external work. The reader adds the work back and compares the result with
`kinetic + internal + contact + zero-energy mode`:

| Run | Largest miss over peak energy |
|---|---|
| The fixture | 4.4e-8 |
| The fixture's first version, with no gap | 6.15e-8 |
| The gap run | 6.9e-8 |

The conformance check's limit is 1e-5. Contact and hourglass are zero in these runs,
so their places in the sum are untested.

**The wall's energy is not printed.** The deck has a rigid wall, so the instrument
asks for a `rigid_surface` term, and `T01` has none. The reader leaves it out and
does not write zeros. Five rows are therefore absent, with `source_missing` for E5:
`energy_gain_max`, `energy_loss_max`, `energy_residual_final`,
`total_energy_change_final` and `zero_energy_mode_final_over_initial_total`.

What the wall takes appears to be in the external work. In the gap run that is
-0.53 % of the initial energy at the first sample after contact and -0.60 % at the
end. Half a row of elements, the mass the wall stops at once, is 1/192 or 0.52 %.
The match is an inference and not something the solver states. With the external
work taken out, the energy drifts by 0.0019 % at most. The conformance check fails
a run that drifts by more than 1 %.

**The hourglass energy is always zero.** HEPH adds its stabilisation work to the
internal energy, so a zero in that channel is no evidence that there is little of
it. An upper bound is the internal energy less the plastic work and the elastic
energy rebuilt from the stress. Over the evaluation's copper runs it is at most
0.075, 0.098 and 0.127 % of the initial energy at 100, 150 and 200 m/s. The bound
includes viscous loss.

## Field and history output

**Python reads the binary files, and there is no exporter.** OpenCourant has two
converters, and neither is safe to depend on:

- `anim_to_vtk` writes the `yz` stress in the place of `zx` and the reverse. The
  file itself is in the order `xx, yy, zz, xy, yz, zx`. Four elements driven to six
  different known stresses showed it. Read as printed, the evaluation's copper
  runs have 200, 243 and 306 MPa of shear out of the plane. The true values are
  below 2e-9 MPa.
- `th_to_csv` prints `CONVERSION COMPLETED` and exits 0 on a `T01` that was cut
  short.

Both readers refuse a file that is cut short, has bytes left over, or has a layout
other than the one that was checked. The frames must start with the number 21548,
and `T01` with 3040.

- **One clock.** `convert` requires a `T01` sample at each frame's exact time. The
  two files hold the same single precision number.
- **The first frame is the solver's own**, at time zero.
- **Precision.** Both files are in single precision, although the solver runs in
  double.
- **Nodal fields** are displacement, velocity and acceleration, as the solver holds
  them.
- **Element fields** are stress and effective plastic strain. A HEPH brick has one
  integration point, so nothing is averaged.
- **Wall force.** `FNZ` of `/TH/RWALL` is the impulse on the wall since the start
  and not a force. `convert` takes it at the stored frames and then differentiates
  it, so the trapezoid rule over the stored force gives the impulse back. The
  stored force is a mean between frames and does not bound the peak.

## What the instrument requires of an OpenCourant input

`input_requests_required_evidence` counts what is missing of these nineteen, or
eighteen for an elastic rod.

| Request | Why |
|---|---|
| `/DTIX`, with every interval a whole number of steps | frames fall exactly on the clock |
| `/TFILE` | without it there is no ledger |
| `/ANIM/DT` | without it there are no fields |
| `/ANIM/DT` from zero to the end of the run | the fields cover the run |
| the `/ANIM/DT` interval a whole multiple of the `/TFILE` interval | one clock |
| `/ANIM/VECT/DISP`, `VEL`, `ACC` (three requests) | the nodal fields |
| `/ANIM/BRICK/TENS/STRESS` | the stress |
| `/ANIM/ELEM/EPSP`, for a plastic material | the plastic strain |
| `/TH/PART`: `IE`, `KE`, `MASS` (three requests) | the part's energy and mass |
| `/TH/RWALL`: `FNX`, `FNY`, `FNZ`, `FTX`, `FTY`, `FTZ` (six requests) | the wall's impulse |

## After the run

`export` does nothing. Keep the case folder whole. `archive` copies the decks, both
listings, `T01`, `runner.log` and the case's records, and the frames of the cases
`[retention]` chooses.

`--prune-raw` keeps an experimental solver's files. With
`--allow-experimental-prune` it deletes a case's frames, but only if the canonical
file reads, holds that case, and has the hash in `convert_receipt.json`, and the
frames are exactly those the receipt names, with the same hashes. One missing frame
keeps the rest. `T01` and the listings are never deleted.

`--solver-exe` takes a native `starter`, with the engine of the same build beside
it, or `docker:<image>`. Name the image by its digest, because `latest` moves. Both
programs get one thread unless `--solver-args` sets `-nt`. Every run above used the
container. The native command line is tested, and no native solver has been run.

## What the runs measured

### The gap run

12x96 at 150 m/s, read off the case `convert` makes. It took 513 s of wall time on
a laptop, part of it beside another job.

| Quantity | Value | Against the reference |
|---|---|---|
| Final length | 30.41417 mm | -0.02 % |
| Face radius | 7.47893 mm | -0.28 % |
| `initial_state_matches_input` | 0 | |
| `reached_end_time` | 1.0 | |
| `input_requests_required_evidence` | 0 | |
| `yield_ratio_max` | 1.000002 | |
| `stored_globals_match_ledger` | 4.8e-8 | |
| Added mass | 7e-14 %, round-off | |

### Copper at three speeds

The evaluation runs, 12x96 to 0.4 ms with 401 frames. The limits are the
evaluation's own and not criteria of the platform.

| Quantity | Limit | 100 m/s | 150 m/s | 200 m/s |
|---|---|---|---|---|
| Final length | reference ± 1 % | 34.6277 mm (+0.008 %) | 30.4144 mm (-0.018 %) | 26.3002 mm (-0.113 %) |
| Face radius | reference ± 1.5 % | 6.4560 mm (-0.06 %) | 7.4788 mm (-0.28 %) | 8.6651 mm (-0.17 %) |
| Energy drift after contact | 1 % | 0.073 % | 0.068 % | 0.076 % |
| Impulse against momentum | 0.5 % | 2.5e-5 % | 3.6e-5 % | 2.5e-5 % |
| Wall penetration | 0.020 mm | 0 | 0 | 0 |
| Shear out of the plane | 0.2 MPa | 1.0e-10 | 1.2e-9 | 2.1e-10 |
| Plastic work over initial energy | rises with speed | 98.92 % | 99.04 % | 99.05 % |

The reference is 34.625, 30.42 and 26.33 mm for the length and 6.46, 7.50 and
8.68 mm for the radius. It is the one
[`calculix-conformance.md`](calculix-conformance.md) uses, from an independent
axisymmetric solver and not from an experiment.

### An elastic bar

The evaluation runs, 16x64 at 10 m/s from a 1 mm gap. The shipped deck writer
refuses a gap that wide.

| Quantity | Limit | ν = 0.3 | ν = 0 |
|---|---|---|---|
| Rebound speed over impact speed | 0.845 to 0.885; at least 0.975 at ν = 0 | 0.8623 | 0.9806 |
| Contact time | 0.038 to 0.048 ms | 0.0430 ms | 0.0410 ms |
| Checkerboard pattern in the stress, RMS | 0.20 | 0.088 | 0.0017 |
| Energy drift after contact | 1 % | 0.0033 % | 0.0057 % |
| Wall penetration | 0.010 mm | 0 | 0 |

`qb=1e-6` raises the checkerboard value at ν = 0.3 from 0.036 to 0.088. In
return the internal energy that is not plastic work falls from 0.53 to 0.21 % of
the initial energy in the copper run at 150 m/s.

## Before admission

ADR-0079 asks for one conformance run of the example definition, its verification
record, and this page with its open points closed or accepted. No run of an example
through the `structbench-datagen` stages has been made. The maintainer also needs
these results, none of which exists:

1. **Another machine and other thread counts.** Every run was on arm64. None was
   made on x86. Runs with one, two and four threads exist, but no case was repeated
   with only the thread count changed, so repeatability is untested.
2. **A mesh-convergence study.** The accepted formulation was compared with the
   reference on one mesh, 12x96. It needs at least three nested meshes against a
   published reference.
3. **A sweep through to the archive.** `generate`, `run`, `convert`, `verify` and
   `archive` have to run on one sweep of real solver output.

## Open points

1. **Is the reference right?** It is the question of open point 2 in
   `calculix-conformance.md`, and the same Abaqus runs would settle it.
2. **Does the shipped deck hold at 100 and 200 m/s?** Only 150 m/s was run with the
   gap and the fixed step.
3. **Which gaps matter for admission?** The five E5 rows above have no value, and
   the solver prints nothing that would fill them. The missing version is the
   other gap.
4. **Does the stored clock resolve the ringing?** No run at half the output interval
   was made, so the interpolation error of velocity, stress and wall force is
   unknown.
5. **Does it hold for another plastic material?** One was run, with linear hardening
   and no rate dependence.
6. **Does a native build give the same numbers?** See
   [After the run](#after-the-run). Single precision builds are untested too.
