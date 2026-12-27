# The CalculiX wedge deck and what it establishes

*How a CalculiX job supplies the run evidence E1–E10 of ADR-0066, so that the
reference-data verification instrument can measure it. It follows the template
of [`solver-requirements.md`](solver-requirements.md), which states the
requirement for any solver. Its siblings are
[`abaqus-conformance.md`](abaqus-conformance.md) and
[`lsdyna-conformance.md`](lsdyna-conformance.md).*

**Status: draft. CalculiX is experimental (ADR-0079).** Data generated with it is
not a benchmark's reference data until the maintainer has read one conformance
run and ratified this page. The page covers one kind of model: a solid of
revolution that strikes a flat rigid wall end on, run by CalculiX 2.24 in explicit
dynamics. The reader refuses any other deck.

It rests on the output of these runs of the shipped example
`calculix_copper_rod`, a rod 40 mm long and 10 mm across:

- three production runs, 8x64 elements, at 100, 150 and 200 m/s, and the same
  three at 4x32, all to 0.4 ms on 2026-12-28 with the conda-forge build for macOS
  on arm64, one thread each;
- one more 8x64 run at 150 m/s with half the output interval;
- a three-frame 4x32 run at a longer increment, whose files are the test fixture
  `tests/fixtures/calculix/tied_wedge/`.

A file named below is one of these runs' own. What they do not establish is under
[Open points](#open-points).

---

## The model

CalculiX has an axisymmetric element, `CAX4`, and it is not used: in an earlier
study the rod's axis went 1.5 mm through the wall and the run gained 6 % energy.
The deck writer (`solvers/calculix/deck.py`) runs a thin wedge instead.

| Choice | Setting | Why |
|---|---|---|
| Wedge | 2 degrees, one element thick, symmetric about `y = 0` | the smallest 3D model of a solid of revolution |
| Body | `C3D8I` | `C3D8` locks as the face spreads: at 12x96 and 150 m/s its face radius was 6.9 % low |
| Axis column | `C3D6` | the wedge has no width at the axis |
| Faces | each node slides in its face's plane, and `*EQUATION` ties it to its partner in the radial and axial directions | the wedge can only move as a body of revolution |
| Wall | a block of `C3D8` with every node fixed, reaching past the axis on all sides | contact at the axis needs a wall on both sides of it |
| Contact | surface to surface, frictionless, linear, stiffness `50 E` per mm | keeps the penetration under 0.01 mm at 8x64 |
| Increment | fixed (`DIRECT`), at most 0.25 of the time a sound wave takes to cross the wedge's shortest edge | near 0.5 CalculiX softens the contact by itself (below) |

`convert` stores the front face as a 2D mesh in `(r, z)`. It refuses a run whose
two faces differ by more than 1e-4 of a field's peak in the frame, or that has a
shear stress out of the `(r, z)` plane above 1 kPa. Energies and the wall force are
multiplied by `2π / sin 2°`, 180.04, and so are the whole rod's.

## The job's own record

A run writes `<id>.frd`, `<id>.dat`, `<id>.sta`, `<id>.cvg` and `<id>.12d`. The
log is the solver's standard output, which the runner saves as `runner.log`. In an
explicit run `.sta` and `.cvg` hold column headings and nothing else.

| Item | File | The text the reader keys on |
|---|---|---|
| E2 version | `runner.log` | `CalculiX Version 2.24` |
| E2 threads | `runner.log` | `Using up to 1 cpu(s) for the stress calculation` |
| E3 normal end | `runner.log`, `.frd` | `Job finished`, no `*ERROR`, and the `9999` end mark on the `.frd` |
| E3 diagnostics | `runner.log` | lines with `*ERROR` and with `*WARNING` |
| E4 increment | none | not recorded; the deck fixes it with `*DYNAMIC, EXPLICIT, DIRECT` |
| E5 energies | `runner.log` | one block for each output, from `actual total time` to `total energy` |

- **An `*ERROR` outranks `Job finished`.** A run with one is not a normal end,
  whatever its last line or exit code says.
- **The end mark is what shows a whole `.frd`.** A file cut off in the middle of a
  line has none, and the run is not a normal end. This is tested on a file cut by
  hand; no run above crashed.
- **Revision and precision are not printed**, so `solver_identity_complete` fails
  with two of four items missing. The example accepts that gap.

### Settings CalculiX changes by itself

With too long an increment CalculiX scales the mass, or the contact stiffness, and
says so only in its log. At about 0.48 of the crossing time the log has `Selective
Spring Scaling` (`tied_wedge/runner.log`). At 0.25 no run listed above has a line
about scaling. The conformance check fails a run whose log mentions either.

The deck cannot show this, so the input reader leaves `mass_scaling_enabled`
unknown.

## Licence text

CalculiX is free software and prints no licensee. The `.frd` header has fields for
a user, a host and a folder. This build leaves them blank, and another might not.
The published verification record holds no solver text, and `archive` removes local
paths from `runner.log` and `run.json`.

## Units

CalculiX has no units. The example declares `t-mm-s`, which gives N, MPa and mJ.
The contact stiffness is `50 E` per mm, so the deck writer needs lengths in mm.

## The input

- The reader takes one deck shape, the wedge above. A keyword it does not know,
  an include, a second step or another element type is named in `unparsable`, and
  `convert` refuses the deck.
- CalculiX names parts and materials. The reader mints integer ids in order of
  first appearance.
- CalculiX reads the first 20 characters of a number and drops the rest without a
  word. The deck writer keeps to that.
- `*INITIAL CONDITIONS, TYPE=PLASTIC STRAIN` states a tensor and not an equivalent
  plastic strain, so the reader refuses it.

## The energy output

| Printed in `runner.log` | Neutral term |
|---|---|
| `kinetic energy` | kinetic |
| `internal energy` | internal |
| `elastic contact energy` + `energy lost due to friction` | contact |
| `work performed by the damping forces`, sign changed | damping |
| `external work` | external work, not part of the sum |
| `total energy` | the solver's total |

`total = kinetic + internal + contact + damping` closes to 6e-7 of the
total on the three production runs. Damping, friction and external work are zero
in this model, so their places in the sum are untested.

CalculiX prints these energies only if some card asks for one. The deck asks for
`ELSE` and `ELKE`, whose totals in the `.dat` are a second account: the conformance
check compares them with the log. **Plastic dissipation is not printed**, and
nothing is stored in its place.

## Field and history output

- **One clock.** Every output card has the same `FREQUENCY`, and the increment
  divides the output interval exactly, so fields and energies share their
  instants. `*TIME POINTS` is refused. `convert` pairs the three files frame by
  frame and refuses times that differ by more than 2e-5.
- **No initial frame is written.** `convert` makes frame 0 from the deck's initial
  velocity, with zero displacement, acceleration, stress and plastic strain.
- **Precision.** The `.frd` has six significant digits and the `.dat` seven or
  eight. Times come from the log.
- **Nodal fields** (`U`, `V`, `A`) come from the `.frd`, as the solver holds them.
- **Element fields** (`S`, `PEEQ`) come from the `.dat` at the integration points,
  eight in a `C3D8I` and two in a `C3D6`. The stored value is their mean. The
  extrapolated nodal stresses of the `.frd` are not used.
- **Wall force.** `RF` summed over the wall's nodes.

**The clock does not resolve the ringing.** The model has no damping, and
elastic waves cross the rod's radius in about 1 µs. A run at half the output
interval shows what linear interpolation between stored frames misses
(8x64, 150 m/s, relative L2):

| Field | Error |
|---|---|
| `node/displacement` | 0.01 % |
| `solid/effective_plastic_strain` | 0.07 % |
| `global/kinetic_energy` | 0.4 % |
| `global/internal_energy` | 0.07 % |
| `global/total_energy` | 0.01 % |
| `node/velocity` | 5.7 % |
| `solid/stress` | 46 % |
| `global/reaction_force_2_wall` | 87 % |
| `global/contact_energy` | 99 % |
| `node/acceleration` | 108 % |

The preflight's limit is 5 %. The example declares the last five as reported and
not judged, so its frame step says nothing against them. A dataset whose task needs
stress or velocity histories needs a shorter output interval, or damping.

## What the instrument requires of a CalculiX input

`input_requests_required_evidence` counts what is missing of these eleven. All are
required of every explicit wedge.

| Request | Why |
|---|---|
| `DIRECT` on `*DYNAMIC` | a fixed increment, so that frames fall on the clock |
| no `TIME POINTS` | it would change the increment |
| `*NODE FILE`: `U`, `V`, `A` on every node of the wedge (three requests) | the nodal fields |
| `*EL PRINT`: `S`, `PEEQ` on every element of the wedge (two requests) | the element fields, not extrapolated |
| `ELSE`, `ELKE` or `ENER` on some card | without it the log has no energies |
| one `FREQUENCY` on every output card | one clock |
| `RF` totals on the wall's nodes, or `CF` on the contact pair | the wall force |
| `*EQUATION` ties between the two faces | the projection to 2D assumes them |

## After the run

Python reads the files directly, so there is no exporter and `export` does
nothing. Keep the case folder whole. `archive` copies the deck, `runner.log`,
`.sta`, `.cvg` and the case's records, and the `.frd` and `.dat` of the cases
`[retention]` chooses. It never deletes a CalculiX raw file, with
`--allow-experimental-prune` or without, because nothing yet vouches that the
canonical file replaces it.

`--solver-exe` takes a native `ccx`, or `docker:<image>` for an image whose `ccx`
is on its path. The runs above were native.

## What the runs measured

The three production runs, 8x64 at the full 0.4 ms, read off the `.h5` files
`convert` wrote. Each took about 46 minutes, four at a time on a laptop.

| Quantity | Limit | 100 m/s | 150 m/s | 200 m/s |
|---|---|---|---|---|
| `final_length` | reference ± 0.5 % | 34.619 mm (-0.02 %) | 30.393 mm (-0.09 %) | 26.279 mm (-0.20 %) |
| `face_radius` | reference ± 2 % | 6.411 mm (-0.75 %) | 7.399 mm (-1.34 %) | 8.526 mm (-1.77 %) |
| `energy_gain_max` | 0.1 % | 0.0025 % | 0.0043 % | 0.0068 % |
| `energy_loss_max` | 1 % | 0.36 % | 0.41 % | 0.43 % |
| `total_energy_change_final` | ± 0.1 % | +0.0024 % | +0.0042 % | +0.0067 % |
| Deepest wall penetration in a stored frame | 0.01 mm | 0.0019 mm | 0.0040 mm | 0.0057 mm |
| `yield_ratio_max` | 1.0001 | 1.000002 | 1.000004 | 1.000002 |
| `stored_globals_match_ledger` | 1e-5 | 5.4e-8 | 4.8e-8 | 5.4e-8 |

The reference is 34.625, 30.42 and 26.33 mm for the length and 6.46, 7.50 and
8.68 mm for the radius (open point 2). The limits were set before these runs. They
are this comparison's own and not criteria of the platform.

- `verify` fails one row, `solver_identity_complete`.
  `input_requests_required_evidence` is 0 and `initial_state_matches_input` is 0 on
  all three.
- The conformance check finds nothing wrong with any of them: no warning, no
  scaling, and the energies of the log and the `.dat` agree.
- `structbench.validation`'s Taylor measures give the same length and radius as the
  example's `qoi`.

**4x32 is too coarse.** At 200 m/s it is 1.2 % short in length and 4.7 % low in
radius, loses 1.1 % of its energy at first contact and goes 0.011 mm into the wall.
That is why production is level 2. The radius is still rising at 8x64: if the error
falls with the square of the element size, which was not measured here, it is
about 1 % below its converged value.

## Open points

1. **An earlier study rejected CalculiX.** Its verdict, on 2026-12-24, was "FAIL
   (Reject Candidate)": do not advance CalculiX to an experimental pull request on
   that evidence. It ran `CAX4` and untied `C3D8` models and no tied `C3D8I`
   wedge. Of its reasons, the output clock and the shear out of the plane no longer
   hold with the deck above. The missing plastic dissipation does. Its elastic-bar
   checks, among them the rebound speed and a checkerboard pattern in the stress,
   were not repeated with this deck. The verdict stands until the maintainer
   reopens it on record. The review that chose this deck asked for that before
   CalculiX is merged even as experimental.
2. **Is the reference right?** The reference numbers are from an independent
   axisymmetric solver written for this comparison, not from Abaqus and not from an
   experiment. Running `abaqus_conformance` at the same three speeds would settle
   it.
3. **Does the example pass its preflight?** It has not been run. It needs a 16x128
   run, about eight times the cost of an 8x64 one.
4. **Which gaps matter for admission?** The verification record has no value for the
   plastic-dissipation rows (CalculiX does not print it), the time-step rows (E4 is
   not read), the added-mass rows (the deck cannot show it) or the
   contact-energy rows (E6).
5. **Does it hold for another material?** One was run, with linear hardening and
   no rate dependence.
6. **Does a container give the same numbers?** The command line is tested and no
   run listed above used one.
7. **What is the peak wall force?** Contact opens and closes between frames, so the
   stored force samples it and does not bound it.
