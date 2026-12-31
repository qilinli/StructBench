# The standard Abaqus input block

*How an Abaqus job supplies the run evidence E1–E10 of ADR-0066, so that the
reference-data verification instrument can measure it. Every generated Abaqus
input in this repository carries this block. A contributed dataset is measured
against the same requirement; this file tells a contributor what to switch on.
The requirement itself, stated for any solver, is
[`solver-requirements.md`](solver-requirements.md).*

**Status: partial, and deliberately so.** Its sibling
[`lsdyna-conformance.md`](lsdyna-conformance.md) cites
a claim id from a sourced dossier for every setting. This one cannot yet: the
Abaqus Keywords Reference has not been read, and ADR-0068 clause 8 defers
every keyword-level question until a sourced dossier exists. The one
exception is the output-request requirement in
[What the instrument requires of an Abaqus input](#what-the-instrument-requires-of-an-abaqus-input),
which rests on observed solver output alone; discharging clause 8 for it on
that basis is proposed in ADR-0066's Abaqus rows note and is the maintainer's
to accept.

So the file is split. **What is established** was derived by reading a real
Abaqus/Standard 2025 job's own output — a successful run, the same job
re-run batch from its `.inp`, and a deliberately rejected job — and, since
2026-09-24, seven Abaqus/Explicit conformance jobs. Each statement names the
file it came from. **What is not established** is listed
as open, and no keyword is recommended on recall. Nothing here is a reference
level, and ADR-0066's rule stands: a run's evidence is read, never assumed.

---

## What is established

### The job's own record: which files exist is itself evidence

A job that completes writes `.sta`, `.msg` and `.dat`. **A job the
pre-processor rejects writes only `.dat`** — no `.sta`, no `.msg`. So the
reader takes three optional texts, and a collector must not treat a missing
status file as a missing run.

| Item | File | The text the reader keys on |
|---|---|---|
| E2 solver identity | `.sta`, `.msg`, `.dat` | `Abaqus/Standard 2025` / `Abaqus 2025`; the release year is the version token |
| E3 termination, normal | `.sta` | `THE ANALYSIS HAS COMPLETED SUCCESSFULLY` |
| E3 termination, rejected | `.dat` | `THE PROGRAM HAS DISCOVERED     n FATAL ERRORS` |
| E3 diagnostics | `.msg`, else `.dat` | `n ERROR MESSAGES` and `n WARNING MESSAGES` in the `.msg` ANALYSIS SUMMARY are the run's own totals and are authoritative; the `.dat` carries no such summary, and its `***ERROR:` markers are the fallback for a rejected job that has no `.msg` |
| E4 increments | `.sta` | the `STEP INC ATT …` table, one row per increment |

Two properties of that reading are worth stating because a collector must not
undo them:

- **The `.msg` ANALYSIS SUMMARY is where the counts are**, and it separates
  warnings raised during input processing from those raised during the
  analysis, so both are summed. Reading only the `.dat` — which carries no
  such summary at all — let a run with analysis errors report zero and pass a
  ratified must-be-zero requirement.
- **A rejected job has no `.msg`**, so its `.dat` fatal-error count, and
  failing that its `***ERROR:` markers, are the fallback. Zero markers *is*
  zero diagnostics — a reading, not an assumption.

An unrecognised termination banner is refused, not classified: the reader
records `termination_wording` and reports status `none`. A banner it has not
seen must never read as a clean run.

### Nothing of the licence line may be published

The `.msg` header carries a line naming the licensed seat. It is the direct
analogue of the LS-DYNA licence number, and the same rule applies: the
whitelisted record holds numbers, enum values and version tokens only, and no
raw solver text is ever published. This is under test.

### Units

Abaqus carries no units — a deck is dimensionally consistent by the author's
discipline alone. The dataset therefore **declares** its convention, in the
platform's mass-length-time form. `t-mm-s` — tonne, millimetre, second — is
the consistent set that yields N and MPa, and is what the observed job uses.

### The input must be readable, attributable, and stably named

- **No `*Include`.** The input reader refuses a deck that hides content:
  it records `include` and asserts nothing absent. Ship a resolved deck.
- **Declare the solver.** ADR-0068 clause 4: a case that stores a solver
  input must carry `Provenance.solver_name`, or the input is not parsed at
  all. An unattributable deck is not guessed at.
- **Part and material names are load-bearing.** Abaqus names them where
  LS-DYNA numbers them, so the platform mints integer ids by order of first
  appearance (`mint_ids`, ADR-0068). Renaming or reordering a part between
  cases of one sweep changes its id. Keep them stable across the sweep.

### A step's "time" is not always time

A `*Static` step's time period is a dimensionless load parameter, not a
duration. The reader deliberately leaves `end_time` unset for such a step
rather than record a number in a field documented as seconds. A dynamic step's
period is a duration and can be read as one.

### Abaqus/Explicit (conformance run, 2026-09-24)

Seven `*Dynamic, Explicit` jobs of an axisymmetric CAX4R impact case against an
analytical rigid wall, run with `double=both cpus=1`. Three completed. Four
stopped early on excessive distortion, which is a physical limit of those
cases, not a deck fault. The files cited are each job's own. "npz" means the
job's ODB exported through `odb_export.py`.

**The job's own record**

| Item | File | What it says |
|---|---|---|
| E2 identity | `.sta` header | `Abaqus/Explicit 2025` |
| E2 identity | `.dat` line 3 | `Abaqus 2025` |
| E2 precision | `.sta`, `NUMERICAL PRECISION USED` block | `Double precision package and explicit executables will be used in this analysis.` |
| E3, normal end | `.sta`, last line | `THE ANALYSIS HAS COMPLETED SUCCESSFULLY` (the Standard wording) |
| E3, analysis-phase failure | `.sta`, last line | `THE ANALYSIS HAS NOT BEEN COMPLETED` |
| E3, diagnostics | `.sta` | Explicit writes its `***ERROR` and `***WARNING` blocks here, for example `***ERROR: Excessive distortion of element number N` |
| E3, diagnostics | `.msg` | holds only `STEP 1 ORIGIN` markers; it has **no** ANALYSIS SUMMARY with message counts |
| E4, time step | `.sta` increment table | one row per printed increment, with columns `INCREMENT, TOTAL TIME, STEP TIME, CPU TIME, STABLE INCREMENT, CRITICAL ELEMENT, KINETIC ENERGY, TOTAL ENERGY`. A distortion failure shows the stable increment collapsing (to `1.00000E-14` in one run). A completed step's last row repeats the previous row's step time on the next increment and records the step truncated to land on the step end (`6.50521E-20` in a penalty-contact run, 2026-09-26), not a stable increment, so the reader drops it |

Two consequences for the readers:
- Under Explicit, diagnostics must be counted from the `.sta`. Reading only the
  `.msg` and `.dat` finds the `.dat` pre-processor warnings and misses every
  analysis-phase error.
- A failure during the analysis leaves **no** fatal-error count in the `.dat`.
  Its only record is the `.sta`.

**Output requests and what they produce**

- **Field output.** `*Output, field, time interval=Δ, time marks=YES` wrote
  frames at `kΔ` for `k = 0 … N`: frame times on the grid to float32 rounding,
  which is float32 rounding (npz `step/<step>/frame_times`). It **also wrote an
  extra end-of-step frame (N + 1)** at the same time as frame N (`.sta`: an
  `Output Field Frame Number N+1` line after `Restart Number 1`, at the
  step's end time). Its U, V, S, PEEQ and every history output repeat
  frame N's to float32 storage (in a few percent of runs a value or two
  differs by a few ulp, at most 1.8e-7 of frame N's largest magnitude). **Its A does
  not:** in every run of a 2026-09-24 sweep it differed from frame N's, by up
  to 64 % of frame N's largest magnitude, sign changes included. Why is not
  established. Consumers must expect that frame; the parser keeps frame N
  (`core/io/abaqus.py`).
- **Field data are float32 under `double=both`** (npz dtypes; manifest
  precision `DOUBLE_PRECISION`). The analysis runs in double precision; the
  stored fields do not.
- **Stress and state at the integration point.** `*Element Output` with `S` and
  `PEEQ` gave position `INTEGRATION_POINT`, one integration point per CAX4R
  element (npz `integration_points` are all 1). The stress components are
  `S11, S22, S33, S12`, where S33 is the hoop stress.
- **Energy (E5).** `*Output, history, time interval=Δ` followed by
  `*Energy Output` naming `ALLAE, ALLCD, ALLFD, ALLIE, ALLKE, ALLPD, ALLSE,
  ALLVD, ALLWK, ETOTAL` wrote all ten terms under the history region
  `Assembly Assembly-1`. They were sampled at the same instants as the field
  frames, including the duplicate end frame (npz `history/…`).
- **The energy identity (E5).** Measured on the exports, as residual over
  the initial kinetic energy, maximum over all samples:
  - `ETOTAL = ALLKE + ALLIE + ALLVD + ALLFD + ALLCD − ALLWK` does **not**
    close: 5e-4 to 1.2e-3 on six impact runs of a 2026-09-24 sweep that
    requested the ten terms above (their files are named in that study's
    notes). The residual grows during the first ~20 µs of contact and then
    stays constant.
  - A diagnostic rerun of one of them with `*Energy Output, variable=ALL`
    wrote four more terms (`ALLCW`, `ALLDMD`, `ALLMW`, `ALLPW`). Only `ALLPW`
    was non-zero (8.6e-4), and
    `ETOTAL = ALLKE + ALLIE + ALLVD + ALLFD + ALLCD − ALLWK − ALLPW`
    closes to **6.6e-8**: float32 storage. `ALLPW` is non-zero even with
    kinematic contact against an analytical rigid surface.
  - `ALLSE + ALLPD + ALLAE = ALLIE` to 3e-8 on the same runs, so these are
    parts of `ALLIE`, not addends. `ALLCD`, `ALLFD`, `ALLCW`, `ALLMW` and
    `ALLDMD` were zero throughout, so their place in the identity is not
    exercised.

  So a ledger needs `ALLPW` requested (see `abaqus_ledger` in
  `core/io/abaqus.py`, which maps contact = `ALLFD − ALLPW`). Without it the
  balance rows cannot be measured.
  Since 2026-09-25 the shared deck writer requests it (`deck.ENERGY_TERMS`).
- **Reaction (E7, partly).** `*Node Output` of `RF2` on the rigid body's
  reference node, in the history request, wrote region
  `Node <instance>.<label>`. That is the wall's reaction resultant.
- **Initial conditions reach frame 0 exactly** (npz frame 0 against the deck):
  - `*Initial Conditions, type=VELOCITY` data lines `<nset>, 2, <value>` gave V2
    equal to the value on every node, with V1 = 0 and zero stress.
  - `*Initial Conditions, type=HARDENING` data lines `<element>, <PEEQ>` gave
    frame-0 PEEQ equal to the stated values within float32 rounding (6e-9).

**Element code.** CAX4R is reduced-integration. The `.dat` warns that
`HOURGLASS` on `*Section Controls` "is relevant for … elements with reduced
integration", the npz stores one integration point per element, and ALLAE,
the artificial strain energy, is non-zero. So `under_integrated` is
established for CAX4R from the run's own output. It is not established for
any other code.

**Rigid contact.** A 2D `*Surface, type=SEGMENTS` from `START (x0, 0)` to
`LINE (x1, 0)` with `x1 > x0`, on `*Rigid Body, analytical surface=…`, kept
every node at `y ≥ −4e-15` over the whole run. So its contact side faced `+y`
(npz node coordinates plus U2). A node that carries both a `*Boundary` and
kinematic `*Contact Pair` constraint gets a `.sta` warning
(`WarnNodeBcIntersectKinCon`) saying that the boundary condition overrides
contact on that degree of freedom.

**Kinematic contact can create energy (2026-09-26).** A later sweep of the
same impact model ran on a mesh twice as fine. In a few of its runs,
kinematic `*Contact Pair` enforcement against the analytical surface created
energy within one output interval, with no warning or error in any file:
- `ETOTAL` rose by up to about a tenth of the initial kinetic energy;
- `ALLPD` rose past `ALLIE`, which contains it, by up to a third of the peak
  `ALLIE`, and the stored plastic strain jumped by more than one in a band of
  the contact face;
- the contact face lifted off the surface at about three times the impact
  speed.

The same inputs created none with `MECHANICAL CONSTRAINT=PENALTY`, and none
with kinematic contact on a mesh twice as fine again. They also created none
with kinematic contact and the stable increment halved
(`*Dynamic, Explicit, scale factor=0.5`). That held on 13 runs, including
every one where the account had failed. On healthy runs it moved the final
shape by under 0.03 % and stored stresses by 2–4 %. Penalty contact is no
general cure: its wall force differed by 19–30 % between a mesh and one twice
as fine, against 1–2 % for kinematic contact, because the penalty stiffness
follows the element size. Contact damping did not change that. Kinematic runs that
otherwise looked healthy still showed `ALLPD` above `ALLIE` by up to a few
parts in 1e3 of the peak. Penalty contact also removes the energy kinematic
contact takes out at impact, which is proportional to the element size. In
the runs checked, penalty penetration was 3–8 % of an element. The
verification row `plastic_dissipation_excess_max` (ADR-0066, energy-account
note) fails a run whose plastic dissipation exceeds its internal energy.
`deck.contact_pair` takes the constraint as `mechanical_constraint`.

### Combined hardening (one-element runs, 2026-11-15)

Established on Abaqus/Explicit 2025 with single elements under one cycle of
axial strain (the shipped example `abaqus_cyclic_element`, and the same deck
on `CPE4R` and `C3D8R`). The keyword documentation could not be read (no
local copy, the vendor's site needs a login), so every statement here rests
on what the solver accepted and on measured values, not on the manual.

- **The material.** `*PLASTIC, HARDENING=COMBINED, DATATYPE=PARAMETERS,
  NUMBER BACKSTRESSES=1` with the data line `σ0, C, γ`, followed by `*CYCLIC
  HARDENING, PARAMETERS` with `σ0, Q∞, b`, is accepted without a warning. The
  column meanings are measured: the yield surface's size is `σ0 + Q∞ (1 −
  exp(−b PEEQ))` to 1e-6 relative, and under monotonic axial stress the
  backstress is `(C/γ)(1 − exp(−γ PEEQ))` to five figures.
  `deck.material_combined_hardening` writes the two cards.
- **The backstress is `ALPHA`**, requested like `S`: one value per element at
  the integration point, components `ALPHA11, ALPHA22, ALPHA33, ALPHA12` for
  `CAX4R` and `CPE4R` (and `ALPHA13, ALPHA23` after them for `C3D8R`), the
  stress's own order on an element that has not turned; for one that has,
  see "How `ALPHA` turns" below. `odb_export.py` writes it unchanged.
- **`ALPHA` is not deviatoric.** Under axial stress it reads `(≈0, α, ≈0)`,
  not `(−α/3, 2α/3, −α/3)`: the solver's backstress follows the whole stress,
  and the yield condition that holds is on the deviator of `S − ALPHA`. The
  parser stores `ALPHA` as written (`response/element/solid/backstress`,
  six-component Voigt, Pa); a von Mises measure of `S − ALPHA` needs no
  projection.
- **The initial state.** `*INITIAL CONDITIONS, TYPE=HARDENING` with the data
  line `element, PEEQ, α11, α22, α33, α12` (`α13, α23` after them in 3-D) is
  accepted by Abaqus/Explicit for all three element types, without a warning,
  and frame 0 stores exactly the values given. The initial `PEEQ` enters the
  isotropic part. With an initial state the yield condition holds to 4.3e-5
  relative in the single-precision field output, 3.4e-7 without one.
  `deck.initial_hardening` takes the backstress as an optional argument.
- **Not established:** more than one backstress, the half-cycle and
  stabilized-cycle data types, a rate- or temperature-dependent table, and
  what an initial backstress outside the initial yield surface does. The deck
  reader reads none of this law yet: it names `*PLASTIC`, `*CYCLIC HARDENING`
  and the initial backstress as unread, and the material has no class
  (ADR-0070), so the constitutive rows of the data checks are not assessable
  on such a case.

**How `ALPHA` turns (one-element runs, 2026-12-13).** On the two-dimensional
elements Abaqus/Explicit 2025 does not turn the backstress as a tensor when
the element rotates. It turns the stored `(ALPHA11, ALPHA22, ALPHA33)` as if
they were the `(11, 22, 12)` components of a plane tensor, and leaves
`ALPHA12` as it is: for a turn by θ, with `c = cos θ`, `s = sin θ`,

    ALPHA11' = c² ALPHA11 + s² ALPHA22 − 2sc ALPHA33
    ALPHA22' = s² ALPHA11 + c² ALPHA22 + 2sc ALPHA33
    ALPHA33' = sc (ALPHA11 − ALPHA22) + (c² − s²) ALPHA33
    ALPHA12' = ALPHA12

The stress is turned as a tensor in the same runs. Measured on one element of
the shipped example's material with every node driven in every degree of
freedom, so the deformation is prescribed: a stretch of 5 % into the plastic
range with the element's axes fixed, 0.2 % back so that what follows is
elastic, a rigid turn by 90° in the plane in steps of a quarter degree, then
a further 3 % of stretch. Three stretches, so that each stored component is
tested away from zero: isochoric in the plane; with the third direction
strained as well (in `CPE4R`, where it cannot be, a volume change of 0.1 %
instead); and the second about axes 30° off the element's, which gives a
non-zero `ALPHA12`. `CAX4R` sits at a radius of 1000 element sizes. Double
precision, full output precision; the equivalent plastic strain does not
change over the turn in any job.

The largest gap over the turn, in MPa, between a stored component and what
its value at the turn's start predicts; the backstress is about 199 MPa in
von Mises measure when the turn starts. Each range covers the three
stretches.

| Solver, element | `ALPHA`, turned as a tensor | `ALPHA`, by the rule above | `S`, turned as a tensor |
|---|---|---|---|
| Explicit `CAX4R` | 111–180 | 0.009–0.017 | 0.001–0.004 |
| Explicit `CPE4R` | 115–199 | 0.010–0.018 | 0.001–0.002 |
| Explicit `CAX3`, `CPE3` (one stretch) | 111, 118 | 0.011, 0.014 | not read |
| Explicit `C3D8R` | 0.014–0.017 | 111–180 | 15 (see below) |
| Standard `CAX4R`, `CPE4R`, `C3D8R` | below 2e-11 | 111–199 | below 1e-7 |

- **What is and is not kept.** On the two-dimensional Explicit elements the
  von Mises measure of `ALPHA` is not kept through the turn (115–199 MPa in
  the isochoric run, 69–236 MPa in the `CPE4R` run with a volume change), and
  neither is its trace (from 0 to −115 MPa and back in the isochoric run; from
  0 to 111 MPa at the end of the turn with the third direction strained).
  After a turn by exactly 90° the first two components are exchanged, as they
  should be, and `ALPHA33` has changed sign. On `C3D8R` and in Standard both
  are kept.
- **It is the state, not only the output.** On reloading, the yield condition
  holds about `ALPHA` as stored in every job (to 1.3e-4 relative on the
  two-dimensional Explicit elements, 4e-7 elsewhere), and the response
  differs: after the 3 % of further stretch the `CAX4R` run with the third
  direction strained ends at an equivalent plastic strain of 0.075141 against
  0.075105 in Standard, with stress components up to 5.5 MPa apart; `CPE4R`
  at 0.087647 against 0.087609, up to 4.0 MPa apart.
- **What turns the backstress properly.** Abaqus/Standard, on all three
  elements. In Explicit, `C3D8R`. And in Explicit on `CAX4R` and `CPE4R`, an
  `*ORIENTATION` on the solid section: `S` and `ALPHA` are then held and
  written in a basis that turns with the material, in which neither changes
  over the turn (`ALPHA` to the last digit, `S` to 1e-6 MPa), and the run
  ends at Standard's equivalent plastic strain (0.075105) with Standard's
  components in the turned basis to 0.02 MPa. The price is that the output
  is no longer in the global basis: `odb_export.py` writes what the database
  holds, and nothing in the pipeline turns it back, so a dataset that takes
  this route needs that step first. `deck.solid_section` does not write an
  orientation.
- **What does not.** `*SECTION CONTROLS, SECOND ORDER ACCURACY=YES` leaves
  the backstress on `CAX4R` and `CPE4R` exactly as without it, and the
  triangles `CAX3` and `CPE3` turn it by the same rule as the quadrilaterals.
- **Second-order accuracy and the stress.** Explicit `C3D8R` at its default
  first-order kinematics drifts in `S` over the prescribed turn (15 MPa
  against a stress of 13–53 MPa in von Mises measure, the trace reaching
  39 MPa); with `SECOND ORDER ACCURACY=YES` the gap is below 3e-6 MPa. The
  option also takes the two-dimensional elements' gap in `S` from 1e-3–4e-3
  to below 2e-5 MPa. It does not change the 0.01–0.02 MPa that the backstress
  gains over the 90° under either rule, on any Explicit element.
- **Not established:** a turn out of the plane on `C3D8R`, the other
  two-dimensional Explicit elements (`CPS4R`, `CAX6M`, `CPE6M`), shells, more
  than one backstress, and whether the stress on the triangles is turned as
  on the quadrilaterals (their integration point is off the turn's centre in
  these runs, so `S` there was not read).

### A rigid body with a point mass (2026-11-16)

Established on Abaqus/Explicit 2025 with the shipped example
`abaqus_drop_mass`: a `CAX4R` cylinder between two analytical rigid surfaces,
a fixed base and a plate that falls onto it. As for combined hardening, the
keyword documentation could not be read; these are the solver's acceptance and
measured values.

- **The mass.** An analytical rigid body has no inertia of its own. `*ELEMENT,
  TYPE=MASS` on its reference node, with a `*MASS` card for the element's
  set, is accepted in a `CAX4R` model (`deck.point_mass`). The value is the
  mass of the whole revolution, as the energies are: with 4 kg at 5 m/s,
  `ALLKE` at frame 0 is 50 J to six figures.
- **In the export** the element is listed under the instance's
  `elements/MASS` with its one node, and the section list gains
  `Section-<elset>`. It carries no field output. The parser leaves it out of
  the case; `abaqus_run.abaqus_point_masses` reads the value from the case's
  stored input, in kilograms by node label. The input reader does not take it
  for the part's element type, wherever its block stands.
- **The reference node in the field output.** Placed in the node set of
  `*NODE OUTPUT`, a rigid body's reference node is stored with `U`, `V`, `A`
  (and `UR3`, `VR3`, `AR3`, single-component fields the parser ignores) and
  reaches the case as a node no element uses. The mass times its stored
  acceleration is the force on the body: its peak agreed with the peak of
  the base's `RF2` to 0.08 %.
- **Two analytical rigid surfaces** in one model each appear in the export as
  an instance without elements. The fixed one's reference node, requested in
  the history only, is the case's `reaction_force_2_reference_node`.
- **Single-surface contact.** A `*CONTACT PAIR` with one surface name on its
  data line is accepted with the default (kinematic) enforcement
  (`deck.self_contact_pair`), and `*FRICTION` under a `*SURFACE INTERACTION`
  is accepted (`deck.surface_interaction(..., friction=)`). In the example
  the wall never folds onto itself, so `ALLFD` stayed zero: the friction card
  is accepted, not exercised.
- **Energy and frames.** `ALLPW` peaked at 1.2e-6 mJ against 5e4 mJ of
  energy and `ALLFD` stayed zero; the preflight's conformance run closed the
  standard ledger identity to 8.5e-8 with no other term non-zero. This
  model's ODB had no duplicate end frame: 181 frames for 180 intervals.
- **Nested levels.** The example's mesh carries a small imperfection, so its
  quads are not rectangles; the levels nest by index, and `converge` reports
  the element fields' errors per level beside the node fields'. The plate's
  reference node stands exactly where the mesh's top axis node does: nodes
  are matched among those an element uses.
- **Not established:** the friction card in action (see above), a point mass
  on a meshed node, mass elements with rotary inertia, and `*MASS` cards with
  options.

### What the instrument requires of an Abaqus input

`input_requests_required_evidence` (ADR-0066) reads this block back off the
deck and counts the requests it omits; it must read zero. It applies to
Abaqus/Explicit decks only, the runs that established it; any other deck
reads `unsupported`. The requirement is exactly what the observations above
established, and nothing recalled:

| Request | Required when | Why |
|---|---|---|
| `ALLKE`, `ALLIE`, `ALLVD`, `ALLWK`, `ETOTAL` on `*Energy Output` | always | without all five no ledger is built (`abaqus_ledger`) |
| `ALLAE` | a meshed part is under-integrated (CAX4R), or its integration is unknown | the zero-energy-mode term, which the balance rows then require |
| `ALLFD` and `ALLPW` | contact is defined | contact = `ALLFD − ALLPW`; without `ALLPW` the identity does not close |
| `time marks=YES` on every `*Output, field` | always | frames at exactly `kΔ` |
| every `*Energy Output` under an `*Output, history` whose `time interval` equals that of every field request of its step | always | the ledger sampled at the stored frames |

`variable=ALL` on `*Energy Output` counts as naming the fourteen outputs the
diagnostic run wrote. A deck with no `*Energy Output` card names none and
misses them all. The deck writer's `standard_output` meets the requirement,
and so does the preflight's widened conformance request.

What the platform cannot confirm is not counted as missing. When it is the
only obstacle, the row reads `unsupported`, and the preflight's conformance
step reads `not_assessable`. That covers two cases:
- An energy output that is not named, beside an `*Output, history` with
  `variable=PRESELECT` or `ALL`. What those write is not established (open
  point 2).
- A clock no observation places: a request written with `number interval`,
  `frequency` or `time points`, or a history interval that divides the field
  one.

A deck that hides content (`*Include`), or asks for energy in a way the
reader does not resolve (a region, a preselected set), is not assessed.

Not required, and why:
- **Per-part and per-interface output (E6, E7).** How an Abaqus input asks
  for it is not established (open point 4). The rows that need it read
  `source_missing` and name the item.
- **The rigid body's reaction resultant.** Its request is established
  (above), but the input reader does not yet record that a model has a rigid
  body, so the requirement cannot be conditioned on it.

## After the run

Keep, per run folder: the resolved `.inp` and everything it references, the
`.sta`, `.msg` and `.dat`, the `.odb`, and — once it exists — the neutral
intermediate the extractor writes beside the `.odb` (ADR-0068 clause 6),
because an `.odb` alone cannot be opened by a recipient without an Abaqus
licence and so does not satisfy ADR-0040's sharing promise.

### The abaqus-npz/1 intermediate

`odb_export.py` writes `<case_id>.npz` (`np.savez_compressed`, no pickles)
beside the `.odb`. It runs under `abaqus python` and needs no StructBench
install. Its layout (module docstring of `odb_export.py`):

    manifest                                        0-d str: JSON (format, odb_sha256,
                                                    abaqus_release, precision,
                                                    materials, sections, fields, skipped)
    mesh/<instance>/node_labels                     (n,) int64
    mesh/<instance>/node_coords                     (n, 3) float64
    mesh/<instance>/elements/<type>/labels          (e,) int64
    mesh/<instance>/elements/<type>/connectivity    (e, k) int64 node labels
    step/<step>/frame_times                         (T,) float64, step time
    field/<step>/<name>/<instance>/data             (T, m, c) as stored
    field/<step>/<name>/<instance>/node_labels      (m,) int64, or element_labels
    field/<step>/<name>/<instance>/integration_points  (m,) int64, element fields
    history/<step>/<region>/<output>                (s, 2) float64 (time, value)

Established from the conformance exports:
- 2D instances store three coordinate columns, the third zero.
- An analytical rigid surface appears as its own instance (e.g. `WALL`) with
  no field blocks.
- A rigid body's reference node carries no field output unless it is in the
  requested node set.
- The file keeps the end-of-step frame: the last two records share a time,
  and all but the acceleration hold the same values to float32 storage.
- Units are the deck's own; ids are Abaqus labels, never minted by the
  exporter.

Then the pipeline's `verify` stage reads the three text files of every case
through `solver_for("abaqus").evidence_reader.read_run_evidence`
(`structbench.datagen.collect`). That port still calls
`structbench.core.io.abaqus_run.read_abaqus_run_evidence`. `verify` measures
the canonical cases against the dataset's `[declaration]`, judges the record,
and writes `run_evidence.json`, `measurements.json` and `report.md` into
`<sweep>/datacheck/`, the same whitelisted evidence record the LS-DYNA glue
writes by hand:

    structbench-datagen verify --sweep <runs>/<name> --dataset <dataset dir> [--split <split>]

## Open points

These are **not established**. None is a recommendation; each is a question a
sourced dossier and one conformance run must settle (ADR-0068 clause 8).

1. **Energy output (E5), partly settled.** The keyword, the term names and
   the identity with `ALLPW` are established (see above). Not established:
   where a non-zero `ALLCD`, `ALLCW`, `ALLMW` or `ALLDMD` enters it, and
   whether any term goes uncomputed unless asked for, the way LS-DYNA's
   `*CONTROL_ENERGY` terms do (`ETOTAL` closed with `ALLPW` although the
   production decks never asked for it).
2. **What `variable=PRESELECT` actually selects**, for both `*Output, field`
   and `*Output, history`. The Standard job used it for both. The Explicit jobs
   named their variables explicitly and did not use it. Whether it yields
   integration-point data or averages is exactly the distinction LS-DYNA's
   `NINTSLD` open point turns on, and it is still unread.
3. **Field output at the constitutive points (E8), partly settled.** `S` and
   `PEEQ` at the integration point are established for CAX4R, and `ALPHA` for
   combined hardening with one backstress (see "Combined hardening"). Which
   state variables other materials write is not.
4. **Per-part and per-interface output (E6).** No job has requested it. The
   E7 reaction resultant for a rigid body is established (see above); nodal
   reactions on a `*Boundary` are not.
5. ~~The time-integration record (E4) as a series~~ — settled for Explicit:
   the `.sta` increment table carries the stable increment (see above).
6. **Whether `abaqus python` consumes a licence token.** The interpreter runs
   without one: `abaqus python -c "import sys"` succeeds. Whether `odbAccess`
   checks one out is still unverified; the conformance export did not look.
   It decides whether a recipient needs a seat merely to read an archive.
7. **Element-code semantics, partly settled.** CAX4R is established as
   reduced-integration (see above). `CAX*` and `CPE*` codes are read as
   solid continua (axisymmetric and plane strain), with `under_integrated`
   left unset for every code but CAX4R. Any other family is refused by name.
8. ~~Whether a rejected job's `.dat` always carries the fatal-error count~~ —
   settled: it does not. An Explicit job that fails during the analysis leaves
   no count in the `.dat`; its record is the `.sta` (see above).
9. **What the end-of-step frame's acceleration is.** It differs from frame N's
   at the same instant (see above). Which one is the state at the step's end,
   and whether a field frame's A at a node in kinematic contact is taken
   before or after the contact correction, is not established. Nothing in
   verification reads A.
