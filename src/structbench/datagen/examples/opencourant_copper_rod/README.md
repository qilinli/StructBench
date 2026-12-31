# opencourant_copper_rod — the OpenCourant example dataset definition

One copper-like rod striking a frictionless rigid wall at 100 to 200 m/s: the
rod of the `abaqus_conformance` and `calculix_copper_rod` examples, run by
OpenCourant. What OpenCourant's files establish about such a run is in
`docs/datagen/opencourant-conformance.md`. The template
`structbench-datagen new <dir> --solver opencourant` copies this definition.

**OpenCourant is experimental (ADR-0079).** Every stage runs, but the data is not a
benchmark's reference data until the maintainer admits the solver.

OpenCourant runs the rod as a wedge two degrees wide and one element thick, with its
cut faces at -1 and +1 degree. Every element is a `/BRICK` with the HEPH
formulation: `Isolid=24`, `Icpre=2`, `qa=1.1`, `qb=1e-6`. On the axis the brick's
inner face is collapsed to an edge. `convert` stores the wedge's front face, so a
case is a 2D axisymmetric mesh with energies and wall force for the whole rod.
Production is level 2, 8 elements across the radius and 64 along the length.

## The clock

OpenCourant writes a frame at the first step at or after the time it is due. The
frames are evenly spaced only when the step and the output interval are exact binary
fractions, so `dataset.toml` gives both as powers of two in ms:

| Key | Value | |
|---|---|---|
| `frame_interval` | 2^-10 ms | 0.9765625 µs |
| `n_intervals` | 410 | the last frame is at 0.400390625 ms |
| `time_step` | 2^-20 ms | level 1; level 2 runs at 2^-21 ms and level 4 at 2^-22 ms |

`/DTIX` sets the step. OpenCourant cuts a step that is too long for the mesh, the
frames then come late, and `convert` refuses the run. If you change the material,
the rod or the speeds, run the fastest case at every level first. If `convert`
refuses it, halve `time_step`. Keep the refinements powers of two.

The rod starts 1 µm above the wall (`initial_gap`). With no gap the wall stops the
rod's face before OpenCourant writes the first frame.

## Running it

The definition's directory must be a git repository with a commit: every case's
provenance records the commit it was generated from. `<exe>` is
`docker:ghcr.io/opencourant/opencourant:latest`, which runs the starter and the
engine inside that image, or a native `starter` with the `engine` of its build
beside it. `latest` moves, so name the image by its digest for data you keep.

Start with the preflight:

    structbench-datagen check     <this dir>
    structbench-datagen preflight --dataset <this dir> --work-root <runs> --solver-exe <exe>

It is 11 runs and took 32 minutes on a laptop with `--workers 4`. It exits 1,
because the mesh study asks a person to review `face_radius`. At 150 m/s that is
7.477, 7.473 and 7.488 mm at levels 1, 2 and 4. The coarsest and the finest differ
by 0.16 % and all three lie within 0.203 %, against a tolerance of 2 %, but the
radius falls and then rises, so its error cannot be estimated.

`generate` refuses the `train` split until the preflight passes. Read
`<runs>/opencourant_copper_rod/preflight/report.md`. If you accept the review, give
your reason under `accepted_reviews` in `dataset.toml`, commit it, and judge the same
runs again. This runs no solver:

    structbench-datagen preflight --dataset <this dir> --work-root <runs> --rejudge

When that exits 0, run production:

    structbench-datagen generate  --dataset <this dir> --work-root <runs>
    structbench-datagen run       --sweep <runs>/opencourant_copper_rod --solver-exe <exe>
    structbench-datagen convert   --sweep <runs>/opencourant_copper_rod
    structbench-datagen verify    --sweep <runs>/opencourant_copper_rod --dataset <this dir>
    structbench-datagen converge  --sweep <runs>/opencourant_copper_rod --dataset <this dir> --root <runs>/opencourant_copper_rod/preflight --anchor pilot
    structbench-datagen card      --sweep <runs>/opencourant_copper_rod --dataset <this dir>
    structbench-datagen archive   --sweep <runs>/opencourant_copper_rod --dataset <this dir> --data-root <tree> --yes

To run the three pilots alone, without a preflight, add `--split pilot` to
`generate`.

`converge` needs `--root` and `--anchor`: production runs at level 2 only, and the
runs at the other levels are the preflight's pilots. Without `--yes`, `archive`
prints its plan and writes nothing. There is no `export` stage to run, because
Python reads OpenCourant's binary `T01` and `Annn` files directly.

`verify` exits 1 on one row, `solver_identity_complete`: OpenCourant prints its
commit, precision and thread count but no version. The definition accepts that gap.
Five energy rows have no value and do not fail: `energy_gain_max`,
`energy_loss_max`, `energy_residual_final`, `total_energy_change_final` and
`zero_energy_mode_final_over_initial_total`. They need the energy of the rigid wall
(the `rigid_surface` term of evidence item E5), and `T01` has none.

`archive --prune-raw --yes` keeps the `Annn` files of an experimental solver. With
`--allow-experimental-prune` it deletes those of a case that `[retention]` does not
keep, once their hashes match the conversion receipt. The stages are described in
`docs/DATA_GENERATION.md`.
